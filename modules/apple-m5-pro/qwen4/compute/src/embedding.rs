//! The rows of the embedding, copied into the four streams.

use crate::metal::{Command, Device, Pipeline, View};
use crate::qwen4::{STREAM_WIDTH, WIDTH};
use crate::token_rows::{Embeddings, ROW};
use std::io;
use std::sync::{Arc, Mutex};

pub const SOURCE: &str = include_str!("embedding.metal");

/// Bytes of the streams of one row, in f32.
pub const ROW_BYTES: usize = STREAM_WIDTH as usize * size_of::<f32>();

/// Where the rows of `token_embd.weight` are.
#[derive(Debug, Clone)]
pub enum Table {
    /// The whole matrix, in the order of the file.
    Resident(View),
    /// The file, with the rows used last in memory. The engine and the draft share them.
    Streamed(Arc<Mutex<Embeddings>>),
}

impl Table {
    /// Bytes that a pass needs for the rows of each of its tokens.
    pub fn staged(&self) -> usize {
        match self {
            Self::Resident(_) => 0,
            Self::Streamed(_) => ROW,
        }
    }

    /// Prepares the pass of `tokens`: `words` gets the row of each token in the matrix
    /// that `matrix` gives, and `staged` the rows themselves if that is the matrix.
    ///
    /// # Safety
    /// No running command reads `words` or `staged`.
    pub unsafe fn place(
        &self,
        tokens: &[u32],
        words: &View,
        staged: Option<&View>,
    ) -> io::Result<()> {
        let Self::Streamed(rows) = self else {
            // SAFETY: the caller states it.
            unsafe { words.write(0, tokens) };
            return Ok(());
        };
        let room = staged
            .expect("a pass has room for its rows")
            .part(0, tokens.len() * ROW)?;
        // SAFETY: the caller states it, here and below.
        rows.lock()
            .expect("a read does not panic")
            .copy(tokens, unsafe { room.bytes_mut() })?;
        let own: Vec<u32> = (0..tokens.len() as u32).collect();
        unsafe { words.write(0, &own) };
        Ok(())
    }

    /// What `Embedding::encode` reads after `place`.
    pub fn matrix<'a>(&'a self, staged: Option<&'a View>) -> &'a View {
        match self {
            Self::Resident(matrix) => matrix,
            Self::Streamed(_) => staged.expect("a pass has room for its rows"),
        }
    }

    /// Brings the rows of the file into the system's file cache.
    pub fn warm(&self) -> io::Result<()> {
        match self {
            Self::Resident(_) => Ok(()),
            Self::Streamed(rows) => rows.lock().expect("a read does not panic").warm(),
        }
    }

    /// The row of one token, as the file stores it.
    pub fn row(&self, token: u32) -> io::Result<Vec<u8>> {
        match self {
            // SAFETY: nothing writes the weights.
            Self::Resident(matrix) => Ok(unsafe { matrix.read(token as usize * ROW, ROW) }),
            Self::Streamed(rows) => {
                let mut row = vec![0; ROW];
                rows.lock()
                    .expect("a read does not panic")
                    .copy(&[token], &mut row)?;
                Ok(row)
            }
        }
    }
}

#[derive(Debug)]
pub struct Embedding(Pipeline);

impl Embedding {
    pub fn new(device: &Device) -> io::Result<Self> {
        Self::compile(device, &[])
    }

    /// With the macros that the source lists.
    pub fn compile(device: &Device, macros: &[(&str, i64)]) -> io::Result<Self> {
        device
            .library(SOURCE, macros)?
            .pipeline("lwie_embedding", WIDTH as usize / 32)
            .map(Self)
    }

    /// `matrix` is `token_embd.weight` or some of its rows. `tokens` holds the places
    /// of `rows` rows in it as u32, and `streams` takes `ROW_BYTES` for each.
    pub fn encode(
        &self,
        command: &mut Command,
        matrix: &View,
        tokens: &View,
        streams: &View,
        rows: usize,
    ) {
        assert!(rows * size_of::<u32>() <= tokens.length() && rows * ROW_BYTES <= streams.length());
        command.dispatch::<u32>(&self.0, &[matrix, tokens, streams], &[], rows);
    }
}
