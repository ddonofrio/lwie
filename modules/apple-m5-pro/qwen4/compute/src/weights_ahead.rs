//! Weights that are read while a small kernel runs, so that the product after it finds
//! them in a cache near the GPU. It changes no result.

use crate::metal::{Command, Device, Pipeline, View};
use std::io;

/// The bytes that a pass reads ahead at each place, at most. Zero reads nothing there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ahead {
    /// Of the matrix of a mix's second half, beside the first.
    pub second: usize,
    /// Of the first product of a mixer, beside the second half of the mix before it.
    pub input: usize,
    /// Of the output product of a mixer, beside its recurrent step or attention.
    pub output: usize,
    /// Of the router, beside the second half of the mix before it.
    pub router: usize,
    /// Of each matrix of the shared expert, beside the route.
    pub shared: usize,
    /// Of each matrix of the next block's first mix, beside the route.
    pub next: usize,
    /// Of the first mix and the first product of the block after the n-gram stage, beside
    /// its gate and its sum.
    pub ngram: usize,
}

impl Ahead {
    pub const NONE: Self = Self { second: 0, input: 0, output: 0, router: 0, shared: 0, next: 0, ngram: 0 };
    pub const ALL: Self = {
        let all = usize::MAX;
        Self { second: all, input: all, output: all, router: all, shared: all, next: all, ngram: all }
    };
}

const WORD: usize = 16;
const GROUP_BYTES: usize = 32 << 10;
const THREADS: usize = 256;

pub struct Reader {
    pipeline: Pipeline,
    sums: View,
}

impl Reader {
    pub fn new(device: &Device) -> io::Result<Self> {
        let library = device.library(include_str!("weights_ahead.metal"), &[])?;
        Ok(Self { pipeline: library.pipeline("lwie_weights_ahead", THREADS)?, sums: device.buffer(THREADS * size_of::<u32>())?.whole() })
    }

    /// Reads the first `bytes` of a matrix, or all of it. It belongs behind the small
    /// kernel and before the wait of the product.
    pub fn encode(&self, command: &mut Command, matrix: &View, bytes: usize) {
        let words = matrix.length().min(bytes) / WORD;
        if words > 0 {
            command.dispatch(&self.pipeline, &[matrix, &self.sums], &[words as u32], (words * WORD).div_ceil(GROUP_BYTES));
        }
    }
}
