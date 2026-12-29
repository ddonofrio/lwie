//! Output-head projection and deterministic device-side greedy selection.

use crate::{
    metal::{project_q8, Encoder, Kernel, Q8Dispatch, Slice},
    qwen35::{VOCABULARY, WIDTH},
};
use std::io;

const TILE_WIDTH: usize = 512;
pub(crate) const TILES: usize = (VOCABULARY as usize + TILE_WIDTH - 1) / TILE_WIDTH;

pub struct OutputDispatch {
    projection: Q8Dispatch,
}

pub struct Workspace {
    pub normalized: Slice,
    pub logits: Slice,
    pub tiles: Slice,
    /// Four bytes. A value of u32::MAX means no valid score.
    pub token: Slice,
}

impl OutputDispatch {
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            projection: Q8Dispatch::new(VOCABULARY as usize, WIDTH as usize)?,
        })
    }

    /// The caller orders this after output normalization, then waits for
    /// completion before reading the four-byte token from shared memory.
    pub fn encode(
        &self,
        encoder: &mut impl Encoder,
        weights: Slice,
        work: &Workspace,
    ) -> io::Result<()> {
        project_q8(
            encoder,
            &self.projection,
            weights,
            work.normalized,
            work.logits,
        )?;
        encoder.buffer_barrier()?;
        Self::select(encoder, work)
    }

    pub(crate) fn select(encoder: &mut impl Encoder, work: &Workspace) -> io::Result<()> {
        Self::select_rows(encoder, 1, |_| Workspace { ..*work })
    }

    /// `select` for `count` rows with their own scores, tiles and token each.
    /// The tiles of all rows come first, so that one barrier serves them.
    pub(crate) fn select_rows(
        encoder: &mut impl Encoder,
        count: usize,
        row: impl Fn(usize) -> Workspace,
    ) -> io::Result<()> {
        for work in (0..count).map(&row) {
            encoder.dispatch(
                Kernel::ArgmaxTiles,
                TILES as u32,
                128,
                &[work.logits, work.tiles],
                Some((2, &(VOCABULARY as u32).to_le_bytes())),
            )?;
        }
        encoder.buffer_barrier()?;
        for work in (0..count).map(&row) {
            encoder.dispatch(
                Kernel::ArgmaxFinal,
                1,
                128,
                &[work.tiles, work.token],
                Some((2, &(TILES as u32).to_le_bytes())),
            )?;
        }
        Ok(())
    }
}

/// Ignore NaNs and break exact ties by choosing the smallest token ID.
pub fn reference_greedy(scores: &[f32]) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for (index, &score) in scores.iter().enumerate() {
        let id = u32::try_from(index).ok()?;
        if id == u32::MAX {
            return None;
        }
        if !score.is_nan() && best.map_or(true, |(_, previous)| score > previous) {
            best = Some((id, score));
        }
    }
    best.map(|(id, _)| id)
}
