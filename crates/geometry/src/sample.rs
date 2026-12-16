//! A deterministic sampler for robust estimation (D24: the seed comes from the item key, so a
//! result never depends on threads, timing, or a process-wide generator).
//!
//! SplitMix64 (Steele, Lea and Flood 2014, "Fast splittable pseudorandom number generators"):
//! a 64-bit state advanced by a constant and mixed by two multiply-xorshift rounds.

/// A deterministic generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sampler {
    state: u64,
}

impl Sampler {
    /// A generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `0..n` (`n > 0`), without modulo bias (rejection).
    pub fn below(&mut self, n: u64) -> u64 {
        if n <= 1 {
            return 0;
        }
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % n;
            }
        }
    }

    /// `k` distinct values of `0..n`, in draw order (`k ≤ n`; fewer when `n < k`).
    pub fn distinct(&mut self, k: usize, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::with_capacity(k);
        while out.len() < k.min(n) {
            let v = self.below(n as u64) as usize;
            if !out.contains(&v) {
                out.push(v);
            }
        }
        out
    }
}

/// Mixes values into one seed (for a seed from a key and an attempt counter).
pub fn mix_seed(parts: &[u64]) -> u64 {
    let mut s = Sampler::new(0x6A09_E667_F3BC_C909);
    let mut acc = 0u64;
    for p in parts {
        s.state ^= *p;
        acc ^= s.next_u64();
    }
    acc
}
