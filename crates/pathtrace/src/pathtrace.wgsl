// SolidCraft progressive path tracer (original work; methods and sources are named in
// src/lib.rs, the module docs and ATTRIBUTION.md). Compute shaders and storage buffers only.
//
// trace_main: one sample for every pixel of a band of rows, added to `accum`
//   (rgb = radiance on covered samples, w = coverage).
// tonemap_main: averages `accum`, applies exposure and the filmic curve, composites over the
//   background or keeps coverage as alpha, and packs straight-alpha sRGB8 RGBA.
//
// `scene` packs three tables of vec4<u32> (floats are stored as their bits):
//   nodes      2 per node:   (min.xyz, first or right child), (max.xyz, leaf triangle count)
//   triangles  6 each:       (v0.xyz, material), (e1.xyz, 0), (e2.xyz, 0), (n0, 0), (n1, 0), (n2, 0)
//   materials  2 each:       (base.rgb, opacity), (metallic, roughness, ior, lambertian)
// `env` holds W*H texels (rgb, conditional CDF) then H rows (marginal CDF, row weight, 0, 0).

struct Params {
    eye: vec4<f32>,      // xyz: perspective eye or orthographic centre; w: 1 = orthographic
    fwd: vec4<f32>,      // xyz: view direction scaled by the focal distance
    right: vec4<f32>,    // xyz: right * half the view width
    up: vec4<f32>,       // xyz: up * half the view height
    env_x: vec4<f32>,    // rows of the world -> environment rotation
    env_y: vec4<f32>,
    env_z: vec4<f32>,
    size: vec4<u32>,     // width, height, first row of this dispatch, rows in it
    counts: vec4<u32>,   // triangle table offset, material table offset, triangles, nodes
    frame: vec4<u32>,    // sample index, seed, max bounces, environment width
    frame2: vec4<u32>,   // environment height, next-event estimation on, 0, 0
    scalars: vec4<f32>,  // environment total weight, intensity, ray offset, sample clamp (0 = off)
};

struct Tone {
    size: vec4<u32>,     // width, height, samples, transparent
    look: vec4<f32>,     // linear background rgb, exposure scale
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> scene: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> env: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> accum: array<vec4<f32>>;
// The denoiser's guides, summed like `accum`: per pixel, the first surface's albedo (xyz) and
// whether one was hit (w), then its shading normal (xyz).
@group(0) @binding(7) var<storage, read_write> guide: array<vec4<f32>>;

@group(0) @binding(4) var<uniform> T: Tone;
@group(0) @binding(5) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dst: array<u32>;

const PI: f32 = 3.14159265358979;
const INF: f32 = 3.0e38;
const NONE: u32 = 0xffffffffu;
const STACK_SIZE: u32 = 64u;

fn f3(v: vec4<u32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(v.xyz);
}

// Non-finite test on the bits, immune to fast-math folding of x != x.
fn bad(v: vec3<f32>) -> bool {
    let e = bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u);
    return any(e == vec3<u32>(0x7f800000u));
}

// ---- random numbers (PCG hash, Jarzynski & Olano 2020; PCG RXS-M-XS, O'Neill 2014) ----

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_next(s: ptr<function, u32>) -> f32 {
    *s = *s * 747796405u + 2891336453u;
    let x = *s;
    let word = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32(((word >> 22u) ^ word) >> 8u) * (1.0 / 16777216.0);
}

// ---- traversal ----

struct Hit {
    t: f32,
    tri: u32,
    u: f32,
    v: f32,
};

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    let tiny = vec3<f32>(1e-30);
    let signed = select(-tiny, tiny, d >= vec3<f32>(0.0));
    return 1.0 / select(d, signed, abs(d) < tiny);
}

fn box_entry(n: u32, o: vec3<f32>, inv: vec3<f32>, tmax: f32) -> f32 {
    let lo = (f3(scene[2u * n]) - o) * inv;
    let hi = (f3(scene[2u * n + 1u]) - o) * inv;
    let near = min(lo, hi);
    let far = max(lo, hi);
    let tn = max(max(near.x, near.y), max(near.z, 0.0));
    let tf = min(min(far.x, far.y), far.z) * 1.0000004;
    return select(INF, tn, tn <= min(tf, tmax));
}

fn intersect(o: vec3<f32>, d: vec3<f32>, tmax: f32) -> Hit {
    var hit = Hit(tmax, NONE, 0.0, 0.0);
    if (P.counts.z == 0u) {
        return hit;
    }
    let inv = safe_inv(d);
    if (box_entry(0u, o, inv, hit.t) >= INF) {
        return hit;
    }
    var stack: array<u32, 64>;
    var sp = 0u;
    var node = 0u;
    // Each node is entered at most once per ray; the guard only bounds a corrupt table.
    for (var guard = 0u; guard < 2u * P.counts.w + 2u; guard++) {
        let a = scene[2u * node];
        let b = scene[2u * node + 1u];
        if (b.w > 0u) {
            for (var k = 0u; k < b.w; k++) {
                let ti = a.w + k;
                let base = P.counts.x + 6u * ti;
                let v0 = f3(scene[base]);
                let e1 = f3(scene[base + 1u]);
                let e2 = f3(scene[base + 2u]);
                // Moller-Trumbore 1997.
                let p = cross(d, e2);
                let det = dot(e1, p);
                if (abs(det) < 1e-30) {
                    continue;
                }
                let id = 1.0 / det;
                let s = o - v0;
                let u = dot(s, p) * id;
                if (u < 0.0 || u > 1.0) {
                    continue;
                }
                let q = cross(s, e1);
                let v = dot(d, q) * id;
                if (v < 0.0 || u + v > 1.0) {
                    continue;
                }
                let t = dot(e2, q) * id;
                if (t > 0.0 && t < hit.t) {
                    hit = Hit(t, ti, u, v);
                }
            }
        } else {
            let l = node + 1u;
            let r = a.w;
            let tl = box_entry(l, o, inv, hit.t);
            let tr = box_entry(r, o, inv, hit.t);
            if (tl < INF && tr < INF) {
                var near = l;
                var far = r;
                if (tr < tl) {
                    near = r;
                    far = l;
                }
                if (sp < STACK_SIZE) {
                    stack[sp] = far;
                    sp += 1u;
                }
                node = near;
                continue;
            } else if (tl < INF) {
                node = l;
                continue;
            } else if (tr < INF) {
                node = r;
                continue;
            }
        }
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        node = stack[sp];
    }
    return hit;
}

// ---- materials and the BSDF (local frame, normal = +Z; mirrors src/bsdf.rs) ----

struct Mat {
    base: vec3<f32>,
    opacity: f32,
    metallic: f32,
    alpha: f32,
    f0: vec3<f32>,
    lambert: bool,
};

fn material(id: u32) -> Mat {
    let m0 = bitcast<vec4<f32>>(scene[P.counts.y + 2u * id]);
    let m1 = scene[P.counts.y + 2u * id + 1u];
    let metallic = bitcast<f32>(m1.x);
    let rough = bitcast<f32>(m1.y);
    let ior = bitcast<f32>(m1.z);
    let r = (ior - 1.0) / (ior + 1.0);
    let f0 = mix(vec3<f32>(r * r), m0.xyz, metallic);
    return Mat(m0.xyz, m0.w, metallic, rough * rough, f0, m1.w != 0u);
}

fn avg3(v: vec3<f32>) -> f32 {
    return (v.x + v.y + v.z) * (1.0 / 3.0);
}

fn fresnel(f0: vec3<f32>, c: f32) -> vec3<f32> {
    let k = pow(1.0 - clamp(c, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * k;
}

fn ggx_d(a: f32, nh: f32) -> f32 {
    let a2 = a * a;
    let denom = (1.0 - nh * nh) + nh * nh * a2;
    return a2 / (PI * denom * denom);
}

fn smith_g1(a: f32, c: f32) -> f32 {
    let a2 = a * a;
    return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c));
}

fn spec_prob(m: Mat, nv: f32) -> f32 {
    if (m.lambert) {
        return 0.0;
    }
    let f = fresnel(m.f0, nv);
    let spec = avg3(f);
    let diff = avg3((vec3<f32>(1.0) - f) * m.base) * (1.0 - m.metallic);
    if (diff <= 0.0) {
        return 1.0;
    }
    if (spec + diff <= 0.0) {
        return 0.5;
    }
    return clamp(spec / (spec + diff), 0.1, 0.9);
}

fn bsdf_eval(m: Mat, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    let nv = wo.z;
    let nl = wi.z;
    if (nv <= 0.0 || nl <= 0.0) {
        return vec3<f32>(0.0);
    }
    if (m.lambert) {
        return m.base / PI;
    }
    let hs = wo + wi;
    let hl = dot(hs, hs);
    if (hl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = hs * inverseSqrt(hl);
    let nh = clamp(h.z, 0.0, 1.0);
    let vh = clamp(dot(wo, h), 0.0, 1.0);
    let spec = ggx_d(m.alpha, nh) * smith_g1(m.alpha, nv) * smith_g1(m.alpha, nl) / (4.0 * nv * nl);
    let f = fresnel(m.f0, vh);
    let fv = fresnel(m.f0, nv);
    let fl = fresnel(m.f0, nl);
    let diffuse = m.base * ((1.0 - m.metallic) / PI);
    return f * spec + (vec3<f32>(1.0) - fv) * (vec3<f32>(1.0) - fl) * diffuse;
}

fn bsdf_pdf(m: Mat, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    let nv = wo.z;
    let nl = wi.z;
    if (nv <= 0.0 || nl <= 0.0) {
        return 0.0;
    }
    let ps = spec_prob(m, nv);
    if (ps <= 0.0) {
        return nl / PI;
    }
    let hs = wo + wi;
    let hl = dot(hs, hs);
    if (hl <= 0.0) {
        return 0.0;
    }
    let h = hs * inverseSqrt(hl);
    let spec = ggx_d(m.alpha, clamp(h.z, 0.0, 1.0)) * smith_g1(m.alpha, nv) / (4.0 * nv);
    return ps * spec + (1.0 - ps) * nl / PI;
}

// Heitz 2018, "Sampling the GGX Distribution of Visible Normals", listing 1 (isotropic).
fn sample_vndf(v: vec3<f32>, a: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize(vec3<f32>(a * v.x, a * v.y, v.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if (lensq > 0.0) {
        t1 = vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq);
    }
    let t2 = cross(vh, t1);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let p1 = r * cos(phi);
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * r * sin(phi);
    let nh = t1 * p1 + t2 * p2 + vh * sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    return normalize(vec3<f32>(a * nh.x, a * nh.y, max(nh.z, 0.0)));
}

struct BsdfSample {
    wi: vec3<f32>,
    weight: vec3<f32>,
    pdf: f32,
    ok: bool,
};

fn bsdf_sample(m: Mat, wo: vec3<f32>, u0: f32, u1: f32, u2: f32) -> BsdfSample {
    var out = BsdfSample(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0), 0.0, false);
    if (wo.z <= 0.0) {
        return out;
    }
    let ps = spec_prob(m, wo.z);
    var wi: vec3<f32>;
    if (u0 < ps) {
        let h = sample_vndf(wo, m.alpha, u1, u2);
        wi = h * (2.0 * dot(wo, h)) - wo;
    } else {
        // Malley: a uniform disk point lifted to the hemisphere.
        let r = sqrt(u1);
        let phi = 2.0 * PI * u2;
        wi = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
    }
    if (wi.z <= 0.0) {
        return out;
    }
    let pdf = bsdf_pdf(m, wo, wi);
    if (!(pdf > 0.0) || pdf > 1e30) {
        return out;
    }
    let weight = bsdf_eval(m, wo, wi) * (wi.z / pdf);
    if (bad(weight)) {
        return out;
    }
    out.wi = wi;
    out.weight = weight;
    out.pdf = pdf;
    out.ok = true;
    return out;
}

// Orthonormal basis around n (Duff et al., "Building an Orthonormal Basis, Revisited",
// JCGT 6(1), 2017). Columns: tangent, bitangent, normal.
fn onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn to_local(f: mat3x3<f32>, w: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(f[0], w), dot(f[1], w), dot(f[2], w));
}

// ---- environment (mirrors src/env.rs) ----

fn env_local(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(P.env_x.xyz, d), dot(P.env_y.xyz, d), dot(P.env_z.xyz, d));
}

fn env_world(d: vec3<f32>) -> vec3<f32> {
    return P.env_x.xyz * d.x + P.env_y.xyz * d.y + P.env_z.xyz * d.z;
}

// (x, y) of the texel a direction falls in.
fn env_texel(d: vec3<f32>) -> vec2<u32> {
    let w = P.frame.w;
    let h = P.frame2.x;
    let theta = acos(clamp(d.z, -1.0, 1.0));
    var u = atan2(d.y, d.x) / (2.0 * PI);
    if (u < 0.0) {
        u += 1.0;
    }
    let x = min(u32(max(u * f32(w), 0.0)), w - 1u);
    let y = min(u32(max(theta / PI * f32(h), 0.0)), h - 1u);
    return vec2<u32>(x, y);
}

fn env_radiance(d: vec3<f32>) -> vec3<f32> {
    let t = env_texel(d);
    return env[t.y * P.frame.w + t.x].xyz * P.scalars.y;
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn env_pdf(d: vec3<f32>) -> f32 {
    let total = P.scalars.x;
    if (!(total > 0.0)) {
        return 0.0;
    }
    let st = sqrt(max(1.0 - d.z * d.z, 0.0));
    if (st < 1e-6) {
        return 0.0;
    }
    let t = env_texel(d);
    let w = f32(P.frame.w);
    let h = f32(P.frame2.x);
    let row_sin = sin(PI * (f32(t.y) + 0.5) / h);
    let f = luminance(env[t.y * P.frame.w + t.x].xyz) * row_sin;
    return f / total * w * h / (2.0 * PI * PI * st);
}

// A direction (environment frame) and its solid-angle pdf in w; pdf 0 when nothing sampled.
fn env_sample(u1: f32, u2: f32) -> vec4<f32> {
    let w = P.frame.w;
    let h = P.frame2.x;
    let rows = w * h;
    var lo = 0u;
    var hi = h - 1u;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (env[rows + mid].x > u1) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    let y = lo;
    var c0 = 0.0;
    if (y > 0u) {
        c0 = env[rows + y - 1u].x;
    }
    let c1 = env[rows + y].x;
    var fy = 0.5;
    if (c1 > c0) {
        fy = clamp((u1 - c0) / (c1 - c0), 0.0, 1.0);
    }
    lo = 0u;
    hi = w - 1u;
    let row = y * w;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (env[row + mid].w > u2) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    let x = lo;
    var d0 = 0.0;
    if (x > 0u) {
        d0 = env[row + x - 1u].w;
    }
    let d1 = env[row + x].w;
    var fx = 0.5;
    if (d1 > d0) {
        fx = clamp((u2 - d0) / (d1 - d0), 0.0, 1.0);
    }
    let theta = (f32(y) + fy) / f32(h) * PI;
    let phi = (f32(x) + fx) / f32(w) * 2.0 * PI;
    let d = vec3<f32>(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
    return vec4<f32>(d, env_pdf(d));
}

// Power heuristic, beta = 2 (Veach and Guibas 1995).
fn power(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let s = a2 + b * b;
    return select(0.0, a2 / s, s > 0.0);
}

// Shadow ray to the environment through stochastic coverage.
fn visible(o_in: vec3<f32>, d: vec3<f32>, rng: ptr<function, u32>) -> bool {
    var o = o_in;
    for (var i = 0u; i < 8u; i++) {
        let hit = intersect(o, d, INF);
        if (hit.tri == NONE) {
            return true;
        }
        let base = P.counts.x + 6u * hit.tri;
        let m = material(scene[base].w);
        if (m.opacity >= 1.0 || rng_next(rng) < m.opacity) {
            return false;
        }
        var ng = normalize(cross(f3(scene[base + 1u]), f3(scene[base + 2u])));
        if (dot(ng, d) > 0.0) {
            ng = -ng;
        }
        o = o + d * hit.t - ng * P.scalars.z;
    }
    return false;
}

// ---- the path ----

@compute @workgroup_size(8, 8, 1)
fn trace_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= P.size.w) {
        return;
    }
    let x = gid.x;
    let y = P.size.z + gid.y;
    if (y >= h) {
        return;
    }
    let pixel = y * w + x;
    var rng = pcg_hash(pixel ^ pcg_hash(P.frame.x ^ pcg_hash(P.frame.y)));
    let jx = rng_next(&rng);
    let jy = rng_next(&rng);
    let nx = ((f32(x) + jx) / f32(w)) * 2.0 - 1.0;
    let ny = 1.0 - ((f32(y) + jy) / f32(h)) * 2.0;
    var o: vec3<f32>;
    var d: vec3<f32>;
    if (P.eye.w > 0.5) {
        o = P.eye.xyz + P.right.xyz * nx + P.up.xyz * ny;
        d = normalize(P.fwd.xyz);
    } else {
        o = P.eye.xyz;
        d = normalize(P.fwd.xyz + P.right.xyz * nx + P.up.xyz * ny);
    }
    let eps = P.scalars.z;
    let nee = P.frame2.y != 0u;
    var radiance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    var coverage = 0.0;
    var prev_pdf = 0.0;
    var first_albedo = vec4<f32>(0.0);
    var first_normal = vec3<f32>(0.0);
    var bounce = 0u;
    var passes = 0u;
    // At most max bounces + 1 surface vertices plus 16 coverage pass-throughs.
    for (var vertex = 0u; vertex < P.frame.z + 18u; vertex++) {
        let hit = intersect(o, d, INF);
        if (hit.tri == NONE) {
            if (bounce > 0u) {
                let de = env_local(d);
                var wgt = 1.0;
                if (nee && prev_pdf > 0.0) {
                    wgt = power(prev_pdf, env_pdf(de));
                }
                radiance += throughput * env_radiance(de) * wgt;
            }
            break;
        }
        let base = P.counts.x + 6u * hit.tri;
        let m = material(scene[base].w);
        let p = o + d * hit.t;
        var ng = normalize(cross(f3(scene[base + 1u]), f3(scene[base + 2u])));
        if (dot(ng, d) > 0.0) {
            ng = -ng;
        }
        if (m.opacity < 1.0 && rng_next(&rng) >= m.opacity) {
            passes += 1u;
            if (passes > 16u) {
                break;
            }
            o = p - ng * eps;
            continue;
        }
        if (bounce == 0u) {
            coverage = 1.0;
        }
        let n0 = f3(scene[base + 3u]);
        let n1 = f3(scene[base + 4u]);
        let n2 = f3(scene[base + 5u]);
        var ns = n0 * (1.0 - hit.u - hit.v) + n1 * hit.u + n2 * hit.v;
        let len2 = dot(ns, ns);
        if (len2 > 1e-12) {
            ns = ns * inverseSqrt(len2);
        } else {
            ns = ng;
        }
        if (dot(ns, ng) < 0.0) {
            ns = -ns;
        }
        let wo_w = -d;
        if (dot(ns, wo_w) <= 1e-4) {
            ns = ng;
        }
        if (bounce == 0u) {
            first_albedo = vec4<f32>(m.base, 1.0);
            first_normal = ns;
        }
        let frame = onb(ns);
        let wo = to_local(frame, wo_w);
        let origin = p + ng * eps;
        if (nee) {
            let s = env_sample(rng_next(&rng), rng_next(&rng));
            if (s.w > 0.0) {
                let wi_w = env_world(s.xyz);
                let wi = to_local(frame, wi_w);
                if (dot(wi_w, ng) > 0.0 && wi.z > 0.0) {
                    let f = bsdf_eval(m, wo, wi);
                    if (any(f > vec3<f32>(0.0)) && visible(origin, wi_w, &rng)) {
                        let wgt = power(s.w, bsdf_pdf(m, wo, wi));
                        radiance += throughput * f * (wi.z * wgt / s.w) * env_radiance(s.xyz);
                    }
                }
            }
        }
        if (bounce >= P.frame.z) {
            break;
        }
        let u0 = rng_next(&rng);
        let u1 = rng_next(&rng);
        let u2 = rng_next(&rng);
        let bs = bsdf_sample(m, wo, u0, u1, u2);
        if (!bs.ok) {
            break;
        }
        let wi_w = frame * bs.wi;
        if (dot(wi_w, ng) <= 0.0) {
            break;
        }
        throughput *= bs.weight;
        prev_pdf = bs.pdf;
        if (bounce >= 3u) {
            // Russian roulette (Arvo and Kirk 1990).
            let q = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (rng_next(&rng) >= q) {
                break;
            }
            throughput /= q;
        }
        o = origin;
        d = normalize(wi_w);
        bounce += 1u;
    }
    if (bad(radiance) || any(radiance < vec3<f32>(0.0))) {
        radiance = vec3<f32>(0.0);
    }
    let limit = P.scalars.w;
    if (limit > 0.0) {
        let l = luminance(radiance);
        if (l > limit) {
            radiance *= limit / l;
        }
    }
    let value = vec4<f32>(radiance, coverage);
    let g = vec4<f32>(first_normal, 0.0);
    if (P.frame.x == 0u) {
        accum[pixel] = value;
        guide[2u * pixel] = first_albedo;
        guide[2u * pixel + 1u] = g;
    } else {
        accum[pixel] = accum[pixel] + value;
        guide[2u * pixel] = guide[2u * pixel] + first_albedo;
        guide[2u * pixel + 1u] = guide[2u * pixel + 1u] + g;
    }
}

// ---- display ----

fn aces(x: vec3<f32>) -> vec3<f32> {
    // Narkowicz 2016, "ACES Filmic Tone Mapping Curve".
    // Saturated well before 1e4; the bound keeps v * v finite.
    let v = clamp(x, vec3<f32>(0.0), vec3<f32>(1e4));
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn encode_srgb(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(v, 1.0 / 2.4) - 0.055, v * 12.92, v <= 0.0031308);
}

fn byte(c: f32) -> u32 {
    return u32(clamp(floor(encode_srgb(c) * 255.0 + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(8, 8, 1)
fn tonemap_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= T.size.x || gid.y >= T.size.y) {
        return;
    }
    let i = gid.y * T.size.x + gid.x;
    let n = f32(max(T.size.z, 1u));
    let c = src[i];
    let cov = clamp(c.w / n, 0.0, 1.0);
    var mapped = vec3<f32>(0.0);
    if (cov > 0.0) {
        mapped = aces(c.xyz / n / cov * T.look.w);
    }
    if (bad(mapped)) {
        mapped = vec3<f32>(0.0);
    }
    var rgb = mapped;
    var a = 255u;
    if (T.size.w != 0u) {
        a = u32(clamp(floor(cov * 255.0 + 0.5), 0.0, 255.0));
    } else {
        rgb = mapped * cov + T.look.xyz * (1.0 - cov);
    }
    dst[i] = byte(rgb.x) | (byte(rgb.y) << 8u) | (byte(rgb.z) << 16u) | (a << 24u);
}
