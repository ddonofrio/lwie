//! Synthetic routes, the same as those of `generate.cpp`.
#![allow(dead_code)]

use lwie_qwen4_metal::routing::{Session, BLOCKS, EXPERTS, USED};

/// splitmix64, as in the generator of the fixture.
pub struct Draws(pub u64);

impl Draws {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

/// Three sessions of 440 tokens.
pub fn synthetic() -> Vec<Session> {
    let mut draws = Draws(49);
    (0..3)
        .map(|index| {
            let mut experts = Vec::new();
            for token in 0..440 {
                for block in 0..BLOCKS {
                    let start = experts.len();
                    while experts.len() < start + USED {
                        let u = draws.next() >> 48;
                        let expert = (((u * u * u) >> 40) as usize
                            + block * 37
                            + index * 20
                            + token / 64 * 3)
                            % EXPERTS;
                        if !experts[start..].contains(&(expert as u16)) {
                            experts.push(expert as u16);
                        }
                    }
                }
            }
            Session {
                name: index.to_string(),
                prompt: 120,
                tokens: vec![0; 440],
                experts,
                predictions: None,
            }
        })
        .collect()
}
