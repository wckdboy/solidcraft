//! Deterministic per-pixel random numbers, the CPU twin of the shader's `rng_*` functions.
//!
//! A sample's stream is seeded by hashing (seed, sample index, pixel index) with the PCG hash
//! from Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 9(3), 2020, and advanced
//! with the 32-bit PCG LCG step and its RXS-M-XS output permutation (O'Neill, "PCG: A Family
//! of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation",
//! 2014). The same seed renders the same image: there is no time or thread dependence.

/// The PCG hash of one 32-bit word.
pub fn pcg_hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// One pixel sample's random stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng(u32);

impl Rng {
    /// The stream for `pixel` in sample `sample` of a render seeded with `seed`.
    pub fn new(seed: u32, sample: u32, pixel: u32) -> Self {
        Rng(pcg_hash(pixel ^ pcg_hash(sample ^ pcg_hash(seed))))
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let s = self.0;
        let word = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    }

    /// Uniform in [0, 1), 24 bits (exactly representable in f32, as the shader uses).
    pub fn next_f64(&mut self) -> f64 {
        f64::from(self.next_u32() >> 8) * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_deterministic_distinct_and_in_range() {
        let mut a = Rng::new(7, 3, 1234);
        let mut b = Rng::new(7, 3, 1234);
        let mut c = Rng::new(7, 4, 1234);
        let xs: Vec<f64> = (0..1000).map(|_| a.next_f64()).collect();
        let ys: Vec<f64> = (0..1000).map(|_| b.next_f64()).collect();
        let zs: Vec<f64> = (0..1000).map(|_| c.next_f64()).collect();
        assert_eq!(xs, ys);
        assert_ne!(xs, zs);
        assert!(xs.iter().all(|x| (0.0..1.0).contains(x)));
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        assert!((mean - 0.5).abs() < 0.05, "{mean}");
    }

    #[test]
    fn neighbouring_pixels_are_decorrelated() {
        // Mean of products of first draws over adjacent pixels ~ 1/4 for independent streams.
        let n = 20_000u32;
        let mut sum = 0.0;
        for p in 0..n {
            sum += Rng::new(0, 0, p).next_f64() * Rng::new(0, 0, p + 1).next_f64();
        }
        let m = sum / f64::from(n);
        assert!((m - 0.25).abs() < 0.01, "{m}");
    }
}
