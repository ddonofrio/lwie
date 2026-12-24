//! The rows of the embedding, copied into the four streams.

use crate::metal::{Command, Device, Pipeline, View};
use crate::qwen4::{STREAM_WIDTH, WIDTH};
use std::io;

pub const SOURCE: &str = include_str!("embedding.metal");

/// Bytes of the streams of one row, in f32.
pub const ROW_BYTES: usize = STREAM_WIDTH as usize * size_of::<f32>();

#[derive(Debug)]
pub struct Embedding(Pipeline);

impl Embedding {
    pub fn new(device: &Device) -> io::Result<Self> {
        Self::compile(device, &[])
    }

    /// With the macros that the source lists.
    pub fn compile(device: &Device, macros: &[(&str, i64)]) -> io::Result<Self> {
        device.library(SOURCE, macros)?.pipeline("lwie_embedding", WIDTH as usize / 32).map(Self)
    }

    /// `matrix` is `token_embd.weight`. `tokens` holds `rows` IDs below the
    /// vocabulary as u32, and `streams` takes `ROW_BYTES` for each.
    pub fn encode(&self, command: &mut Command, matrix: &View, tokens: &View, streams: &View, rows: usize) {
        assert!(rows * size_of::<u32>() <= tokens.length() && rows * ROW_BYTES <= streams.length());
        command.dispatch::<u32>(&self.0, &[matrix, tokens, streams], &[], rows);
    }
}
