//! XORWOW subsequences used by curandState.

// x^(2^(67+i)) modulo the characteristic polynomial of the XORWOW transition.
// Applying one polynomial per set bit skips particle * 2^67 draws. The Weyl
// counter does not change because the stride is divisible by 2^32.
const fn jumps() -> [[u32; 5]; 64] {
    const POLY: [u32; 5] = [0x00060001, 0x08610030, 0x00062121, 0x0f3c0035, 0x00000f0e];
    let mut table = [[0; 5]; 64];
    let mut p = [2u32, 0, 0, 0, 0];
    let mut n = 0;
    while n < 130 {
        // Square over GF(2) by evaluating the polynomial at x^2.
        let mut r = [0u32; 5];
        let mut bit = 160;
        while bit > 0 {
            bit -= 1;
            let mut shift = 0;
            while shift < 2 {
                let overflow = r[4] >> 31;
                let mut j = 5;
                while j > 0 {
                    j -= 1;
                    r[j] <<= 1;
                    if j != 0 {
                        r[j] |= r[j - 1] >> 31;
                    }
                    if overflow != 0 {
                        r[j] ^= POLY[j];
                    }
                }
                shift += 1;
            }
            r[0] ^= (p[bit / 32] >> (bit % 32)) & 1;
        }
        p = r;
        n += 1;
        if n >= 67 {
            table[n - 67] = p;
        }
    }
    table
}

const JUMPS: [[u32; 5]; 64] = jumps();

fn advance(v: [u32; 5]) -> [u32; 5] {
    let t = v[0] ^ (v[0] >> 2);
    [v[1], v[2], v[3], v[4], v[4] ^ (v[4] << 4) ^ t ^ (t << 1)]
}

pub(super) struct Xorwow {
    words: [u32; 5],
    counter: u32,
}

impl Xorwow {
    pub(super) fn new(seed: u64, mut particle: u64) -> Self {
        let lo = (seed as u32 ^ 0xaad26b49).wrapping_mul(1099087573);
        let hi = ((seed >> 32) as u32 ^ 0xf7dcefdd).wrapping_mul(2591861531);
        let mut words = [
            lo.wrapping_add(123456789),
            lo ^ 362436069,
            hi.wrapping_add(521288629),
            hi ^ 88675123,
            lo.wrapping_add(5783321),
        ];
        let mut i = 0;
        while particle != 0 {
            if particle & 1 != 0 {
                let mut next = [0; 5];
                let mut bit = 0;
                while bit < 160 {
                    if JUMPS[i][bit / 32] & (1 << (bit % 32)) != 0 {
                        next[0] ^= words[0];
                        next[1] ^= words[1];
                        next[2] ^= words[2];
                        next[3] ^= words[3];
                        next[4] ^= words[4];
                    }
                    words = advance(words);
                    bit += 1;
                }
                words = next;
            }
            particle >>= 1;
            i += 1;
        }
        Self {
            words,
            counter: lo.wrapping_add(hi).wrapping_add(6615241),
        }
    }

    pub(super) fn next(&mut self) -> u32 {
        self.words = advance(self.words);
        self.counter = self.counter.wrapping_add(362437);
        self.words[4].wrapping_add(self.counter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curand_subsequences() {
        // Seed zero, offset zero, independently evaluated with cuRAND's jump matrices.
        for (particle, expected) in [
            (0, 0xbd7f03b6),
            (1, 0xebc63fb7),
            (257, 0xf82a3b7a),
            (65537, 0x3484765a),
            ((1 << 34) + 17, 0x896dd7f6),
        ] {
            assert_eq!(Xorwow::new(0, particle).next(), expected);
        }
    }
}
