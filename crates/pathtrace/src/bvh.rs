//! Bounding volume hierarchy, built on the CPU and walked on the GPU.
//!
//! Construction is top-down with the surface area heuristic evaluated over centroid bins
//! (Wald, "On fast Construction of SAH-based Bounding Volume Hierarchies", IEEE Symposium on
//! Interactive Ray Tracing 2007; the cost model is MacDonald and Booth 1990). Nodes are stored
//! depth first: a node's left child follows it, and an interior node records its right child,
//! so the shader needs no pointers and a stack no deeper than the tree ([`MAX_DEPTH`] + 1
//! entries, within the shader's [`STACK_SIZE`]).
//!
//! [`Bvh::intersect`] is the CPU twin of the shader's traversal (front-to-back by box entry
//! distance, Möller–Trumbore triangles: "Fast, Minimum Storage Ray/Triangle Intersection",
//! JGT 2(1), 1997); tests compare it with a brute-force loop.

use crate::scene::Triangle;
use crate::{Error, Result, reserve};

/// Deepest node level; deeper subtrees become one leaf.
pub const MAX_DEPTH: usize = 48;
/// The shader's traversal stack size.
pub const STACK_SIZE: usize = 64;
/// Leaves split until they hold at most this many triangles (when the SAH agrees).
pub const LEAF_SIZE: usize = 4;
/// Most triangles a leaf keeps when splitting costs more than it saves.
const MAX_LEAF: usize = 16;
const BINS: usize = 16;
/// SAH cost of one box test relative to one triangle test.
const TRAVERSAL_COST: f32 = 1.0;
/// Triangles between cancellation polls during the build.
const POLL: usize = 1 << 14;

/// One flattened node. A leaf has `count > 0` triangles from `first` in [`Bvh::order`]; an
/// interior node has `count == 0`, its left child at `index + 1` and its right child at `first`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Bvh {
    pub nodes: Vec<Node>,
    /// Triangle indices in leaf order: leaf `first..first + count` names `order[first..]`.
    pub order: Vec<u32>,
    pub depth: usize,
}

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds {
    const EMPTY: Self = Bounds { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };
    fn grow(&mut self, lo: [f32; 3], hi: [f32; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(lo[i]);
            self.max[i] = self.max[i].max(hi[i]);
        }
    }
    fn area(&self) -> f32 {
        let d = [0, 1, 2].map(|i| (self.max[i] - self.min[i]).max(0.0));
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }
}

struct Builder<'a> {
    tris: &'a [Triangle],
    centroids: Vec<[f32; 3]>,
    nodes: Vec<Node>,
    order: Vec<u32>,
    depth: usize,
    work: usize,
    cancelled: &'a dyn Fn() -> bool,
}

/// Builds the hierarchy over `tris`. An empty scene has no nodes. `cancelled` is polled every
/// few thousand triangles of work.
pub fn build(tris: &[Triangle], cancelled: &dyn Fn() -> bool) -> Result<Bvh> {
    if tris.is_empty() {
        return Ok(Bvh::default());
    }
    if tris.len() > u32::MAX as usize / 2 {
        return Err(Error::Limit("too many triangles for the hierarchy".into()));
    }
    let mut centroids = reserve(tris.len())?;
    centroids.extend(tris.iter().map(Triangle::centroid));
    let mut order = reserve(tris.len())?;
    order.extend(0..tris.len() as u32);
    let mut b = Builder { tris, centroids, nodes: reserve(2 * tris.len())?, order, depth: 0, work: 0, cancelled };
    let n = tris.len();
    b.node(0, n, 0)?;
    Ok(Bvh { nodes: b.nodes, order: b.order, depth: b.depth })
}

impl Builder<'_> {
    fn poll(&mut self, n: usize) -> Result<()> {
        self.work += n;
        if self.work >= POLL {
            self.work = 0;
            if (self.cancelled)() {
                return Err(Error::Cancelled);
            }
        }
        Ok(())
    }

    fn node(&mut self, start: usize, end: usize, depth: usize) -> Result<()> {
        self.poll(end - start)?;
        self.depth = self.depth.max(depth);
        let (mut bounds, mut cb) = (Bounds::EMPTY, Bounds::EMPTY);
        for &t in self.order.get(start..end).unwrap_or_default() {
            let tri = self.tris.get(t as usize).ok_or_else(|| Error::Gpu("hierarchy index out of range".into()))?;
            bounds.grow(tri.min(), tri.max());
            let c = self.centroids.get(t as usize).copied().unwrap_or_default();
            cb.grow(c, c);
        }
        let index = self.nodes.len();
        self.nodes.push(Node { min: bounds.min, max: bounds.max, first: start as u32, count: (end - start) as u32 });
        let count = end - start;
        if count <= LEAF_SIZE || depth >= MAX_DEPTH {
            return Ok(());
        }
        let mid = match self.split(start, end, &bounds, &cb) {
            Some(mid) => mid,
            None if count <= MAX_LEAF => return Ok(()),
            // Coincident centroids or no useful split, and too many to keep: halve the list.
            None => start + count / 2,
        };
        self.node(start, mid, depth + 1)?;
        let right = self.nodes.len();
        self.node(mid, end, depth + 1)?;
        let node = self.nodes.get_mut(index).ok_or_else(|| Error::Gpu("hierarchy node out of range".into()))?;
        node.first = right as u32;
        node.count = 0;
        Ok(())
    }

    /// The binned SAH split of `start..end` (partitioning `order` in place), or `None` when no
    /// split beats a leaf or the centroids coincide.
    fn split(&mut self, start: usize, end: usize, bounds: &Bounds, cb: &Bounds) -> Option<usize> {
        let extent = [0, 1, 2].map(|i| cb.max[i] - cb.min[i]);
        let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
            0
        } else if extent[1] >= extent[2] {
            1
        } else {
            2
        };
        let (lo, size) = (cb.min[axis], extent[axis]);
        if !(size > 0.0) || !size.is_finite() {
            return None;
        }
        let scale = BINS as f32 / size;
        let bin = |c: [f32; 3]| (((c[axis] - lo) * scale) as usize).min(BINS - 1);
        let mut bins = [(Bounds::EMPTY, 0usize); BINS];
        for &t in self.order.get(start..end).unwrap_or_default() {
            let (Some(tri), Some(c)) = (self.tris.get(t as usize), self.centroids.get(t as usize)) else { continue };
            if let Some(b) = bins.get_mut(bin(*c)) {
                b.0.grow(tri.min(), tri.max());
                b.1 += 1;
            }
        }
        // Sweep: costs of splitting after bin i (left = 0..=i).
        let mut left_area = [0.0f32; BINS];
        let mut left_count = [0usize; BINS];
        let (mut acc, mut n) = (Bounds::EMPTY, 0);
        for i in 0..BINS {
            acc.grow(bins[i].0.min, bins[i].0.max);
            n += bins[i].1;
            left_area[i] = if n > 0 { acc.area() } else { 0.0 };
            left_count[i] = n;
        }
        let (mut acc, mut n) = (Bounds::EMPTY, 0);
        let mut best = (f32::INFINITY, 0usize);
        for i in (1..BINS).rev() {
            acc.grow(bins[i].0.min, bins[i].0.max);
            n += bins[i].1;
            let l = left_count[i - 1];
            if l == 0 || n == 0 {
                continue;
            }
            let cost = left_area[i - 1] * l as f32 + acc.area() * n as f32;
            if cost < best.0 {
                best = (cost, i);
            }
        }
        let parent = bounds.area();
        let count = end - start;
        if !best.0.is_finite() {
            return None;
        }
        let split_cost = TRAVERSAL_COST + if parent > 0.0 { best.0 / parent } else { count as f32 };
        if split_cost >= count as f32 && count <= MAX_LEAF {
            return None;
        }
        // Partition: triangles in bins below best.1 to the front.
        let slice = self.order.get_mut(start..end)?;
        let (centroids, mut i, mut j) = (&self.centroids, 0usize, slice.len());
        while i < j {
            let c = centroids.get(slice[i] as usize).copied().unwrap_or_default();
            if bin(c) < best.1 {
                i += 1;
            } else {
                j -= 1;
                slice.swap(i, j);
            }
        }
        (i > 0 && i < slice.len()).then_some(start + i)
    }
}

/// A closest hit: distance, triangle (index into the flattened list) and barycentrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub triangle: u32,
    pub u: f32,
    pub v: f32,
}

/// Direction components exactly zero become a tiny value of the same sign, so slab tests see
/// finite reciprocals (no `0 * inf` NaN). The shader does the same.
pub fn safe_inverse(d: [f32; 3]) -> [f32; 3] {
    d.map(|c| 1.0 / if c.abs() < 1e-30 { 1e-30f32.copysign(c) } else { c })
}

/// Möller–Trumbore ray/triangle test, as in the shader. `t` in (0, `t_max`).
pub fn intersect_triangle(o: [f32; 3], d: [f32; 3], tri: &Triangle, t_max: f32) -> Option<(f32, f32, f32)> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [v0, v1, v2] = tri.v;
    let (e1, e2) = (sub(v1, v0), sub(v2, v0));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, v0);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t > 0.0 && t < t_max).then_some((t, u, v))
}

fn box_entry(node: &Node, o: [f32; 3], inv: [f32; 3], t_max: f32) -> Option<f32> {
    let mut t0 = 0.0f32;
    let mut t1 = t_max;
    for i in 0..3 {
        let a = (node.min[i] - o[i]) * inv[i];
        let b = (node.max[i] - o[i]) * inv[i];
        t0 = t0.max(a.min(b));
        // Slightly conservative far distance against rounding (PBRT 3e, §3.9.2).
        t1 = t1.min(a.max(b) * 1.000_000_4);
    }
    (t0 <= t1).then_some(t0)
}

impl Bvh {
    /// The closest hit along `o + t d`, `t` in (0, `t_max`): the shader's traversal.
    pub fn intersect(&self, tris: &[Triangle], o: [f32; 3], d: [f32; 3], t_max: f32) -> Option<Hit> {
        let inv = safe_inverse(d);
        let mut best: Option<Hit> = None;
        let mut limit = t_max;
        let mut stack = [0u32; STACK_SIZE];
        let mut sp = 0usize;
        let mut node = 0u32;
        self.nodes.first().and_then(|n| box_entry(n, o, inv, limit))?;
        while let Some(n) = self.nodes.get(node as usize) {
            if n.count > 0 {
                for k in n.first..n.first.saturating_add(n.count) {
                    let Some(&t) = self.order.get(k as usize) else { continue };
                    let Some(tri) = tris.get(t as usize) else { continue };
                    if let Some((t_hit, u, v)) = intersect_triangle(o, d, tri, limit) {
                        limit = t_hit;
                        best = Some(Hit { t: t_hit, triangle: t, u, v });
                    }
                }
            } else {
                let (l, r) = (node + 1, n.first);
                let tl = self.nodes.get(l as usize).and_then(|c| box_entry(c, o, inv, limit));
                let tr = self.nodes.get(r as usize).and_then(|c| box_entry(c, o, inv, limit));
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        let (near, far) = if a <= b { (l, r) } else { (r, l) };
                        if sp < STACK_SIZE {
                            stack[sp] = far;
                            sp += 1;
                        }
                        node = near;
                        continue;
                    }
                    (Some(_), None) => {
                        node = l;
                        continue;
                    }
                    (None, Some(_)) => {
                        node = r;
                        continue;
                    }
                    (None, None) => {}
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            node = stack[sp];
        }
        best
    }
}

/// Every triangle, no hierarchy: the reference the tests compare traversal with.
pub fn brute_force(tris: &[Triangle], o: [f32; 3], d: [f32; 3], t_max: f32) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    let mut limit = t_max;
    for (i, tri) in tris.iter().enumerate() {
        if let Some((t, u, v)) = intersect_triangle(o, d, tri, limit) {
            limit = t;
            best = Some(Hit { t, triangle: i as u32, u, v });
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn random_triangles(n: usize, seed: u32) -> Vec<Triangle> {
        let mut r = Rng::new(seed, 0, 0);
        let mut f = move || r.next_f64() as f32;
        (0..n)
            .map(|_| {
                let c = [f() * 20.0 - 10.0, f() * 20.0 - 10.0, f() * 20.0 - 10.0];
                let s = 0.2 + f() * 2.0;
                let v = [0, 1, 2].map(|_| [c[0] + (f() - 0.5) * s, c[1] + (f() - 0.5) * s, c[2] + (f() - 0.5) * s]);
                Triangle { v, n: [[0.0, 0.0, 1.0]; 3], material: 0 }
            })
            .collect()
    }

    fn check_structure(bvh: &Bvh, tris: &[Triangle]) {
        let mut seen = vec![false; tris.len()];
        for (i, n) in bvh.nodes.iter().enumerate() {
            if n.count > 0 {
                for k in n.first..n.first + n.count {
                    let t = bvh.order[k as usize] as usize;
                    assert!(!seen[t], "triangle {t} in two leaves");
                    seen[t] = true;
                    for a in 0..3 {
                        assert!(tris[t].min()[a] >= n.min[a] && tris[t].max()[a] <= n.max[a], "leaf box contains its triangles");
                    }
                }
            } else {
                assert!(n.first as usize > i + 1 && (n.first as usize) < bvh.nodes.len(), "right child after the left subtree");
                for c in [i + 1, n.first as usize] {
                    for a in 0..3 {
                        assert!(bvh.nodes[c].min[a] >= n.min[a] && bvh.nodes[c].max[a] <= n.max[a], "child box inside its parent");
                    }
                }
            }
        }
        assert!(seen.iter().all(|s| *s), "every triangle is in a leaf");
        assert!(bvh.depth <= MAX_DEPTH && MAX_DEPTH < STACK_SIZE);
    }

    #[test]
    fn traversal_matches_brute_force_on_random_rays() {
        for (n, seed) in [(1, 1), (7, 2), (300, 3), (5000, 4)] {
            let tris = random_triangles(n, seed);
            let bvh = build(&tris, &|| false).unwrap();
            check_structure(&bvh, &tris);
            let mut r = Rng::new(seed, 1, 0);
            let mut f = move || r.next_f64() as f32;
            let mut hits = 0;
            for _ in 0..4000 {
                let o = [f() * 40.0 - 20.0, f() * 40.0 - 20.0, f() * 40.0 - 20.0];
                // Some rays aim at the cloud, some are random, some are axis-aligned.
                let target = [f() * 20.0 - 10.0, f() * 20.0 - 10.0, f() * 20.0 - 10.0];
                let mut d = [target[0] - o[0], target[1] - o[1], target[2] - o[2]];
                if f() < 0.2 {
                    let axis = (f() * 3.0) as usize % 3;
                    d = [0.0; 3];
                    d[axis] = if f() < 0.5 { -1.0 } else { 1.0 };
                }
                let a = bvh.intersect(&tris, o, d, f32::MAX);
                let b = brute_force(&tris, o, d, f32::MAX);
                match (a, b) {
                    (Some(a), Some(b)) => {
                        hits += 1;
                        assert_eq!(a.t, b.t, "same closest distance");
                    }
                    (None, None) => {}
                    (a, b) => panic!("hierarchy {a:?} vs brute force {b:?} (n = {n})"),
                }
            }
            assert!(n < 300 || hits > 100, "the fixture exercises hits ({hits})");
        }
    }

    #[test]
    fn coincident_centroids_and_degenerate_extents_still_terminate() {
        // 200 copies of one triangle: no SAH split exists; the list is halved instead.
        let one = Triangle { v: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], n: [[0.0, 0.0, 1.0]; 3], material: 0 };
        let tris = vec![one; 200];
        let bvh = build(&tris, &|| false).unwrap();
        check_structure(&bvh, &tris);
        let hit = bvh.intersect(&tris, [0.2, 0.2, 5.0], [0.0, 0.0, -1.0], f32::MAX).unwrap();
        assert!((hit.t - 5.0).abs() < 1e-6);
        assert!(build(&[], &|| false).unwrap().nodes.is_empty());
        assert_eq!(build(&random_triangles(100_000, 9), &|| true).err(), Some(Error::Cancelled));
    }
}
