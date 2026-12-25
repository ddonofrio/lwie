//! The stage on the device: the gated n-gram rows and their convolution, added
//! into the streams.

use super::history::{History, Slots, REACH, TAPS};
use super::store::TOKEN_BYTES;
use crate::dense::Weights;
use crate::dense_product::{Sizes, MOST_ROWS};
use crate::metal::{Command, Device, Pipeline, View};
use crate::qwen4::{Ngram, NGRAM_HEADS, NGRAM_WIDTH, STREAMS, STREAM_WIDTH, WIDTH};
use std::io;

pub const SOURCE: &str = include_str!("ngram.metal");

const FLOAT: usize = size_of::<f32>();
const ROW: usize = WIDTH as usize;
const WIDE: usize = STREAM_WIDTH as usize;
/// The gate and the scale of each stream.
pub(crate) const FACTORS: usize = 2 * STREAMS as usize;
/// Matrix rows of one group of `lwie_ngram_product`.
const GROUP_ROWS: usize = 16;

/// The dense tensors of the stage, as the file stores them.
#[derive(Debug)]
pub struct Tensors {
    pub key: View,
    pub value: View,
    pub key_norm: View,
    pub query_norm: View,
    pub convolution: View,
    pub convolution_norm: View,
}

impl Tensors {
    pub fn new(weights: &Weights, ngram: &Ngram<'_>) -> io::Result<Self> {
        let view = |tensor| weights.view(tensor).cloned();
        Ok(Self {
            key: view(ngram.key)?,
            value: view(ngram.value)?,
            key_norm: view(ngram.key_norm)?,
            query_norm: view(ngram.query_norm)?,
            convolution: view(ngram.convolution)?,
            convolution_norm: view(ngram.convolution_norm)?,
        })
    }
}

/// The memory of the stage for one text, and the places of its rows.
#[derive(Debug)]
pub struct State {
    pub history: History,
    /// The packed rows of each token of the pass, from `RowStore::fetch`.
    pub packed: View,
    slots: View,
    embedded: View,
    keys: View,
    /// For each slot, the value row.
    values: View,
    /// For each slot, `FACTORS` numbers.
    factors: View,
    rows: usize,
}

impl State {
    /// For passes of at most `rows` rows.
    pub fn new(device: &Device, rows: usize) -> io::Result<Self> {
        let buffer = |bytes| device.buffer(bytes).map(|buffer| buffer.whole());
        let held = History::slots(rows);
        Ok(Self {
            history: History::new(rows),
            packed: buffer(rows * TOKEN_BYTES)?,
            slots: buffer(rows * size_of::<Slots>())?,
            embedded: buffer(rows * NGRAM_HEADS * NGRAM_WIDTH as usize * FLOAT)?,
            keys: buffer(rows * WIDE * FLOAT)?,
            // New buffers hold zeros, and no row ever takes slot 0. So a tap before
            // the start of the text reads zeros and a scale of zero.
            values: buffer(held * ROW * FLOAT)?,
            factors: buffer(held * FACTORS * FLOAT)?,
            rows,
        })
    }

    /// The value row and the factors of each of the last committed tokens, the oldest first.
    ///
    /// # Safety
    /// No committed command that uses this state is still running.
    pub(crate) unsafe fn committed(&self) -> [Vec<f32>; 2] {
        // SAFETY: the caller has the memory alone.
        [(&self.values, ROW), (&self.factors, FACTORS)].map(|(view, width)| unsafe {
            self.history.committed().iter().flat_map(|&slot| view.read(slot as usize * width, width)).collect()
        })
    }

    /// Goes on from the rows that `committed` of another state gave.
    ///
    /// # Safety
    /// No committed command that uses this state is still running.
    pub(crate) unsafe fn restart(&mut self, [values, factors]: &[Vec<f32>; 2]) {
        assert!(values.len() == REACH * ROW && factors.len() == REACH * FACTORS);
        self.history.restart();
        // SAFETY: the caller has the memory alone. Slot 0 keeps its zeros.
        unsafe {
            self.values.write(ROW, values);
            self.factors.write(FACTORS, factors);
        }
    }

    /// The memory for a chunk of a prompt, whose rows follow each other. The value
    /// rows and the factors of the `REACH` tokens before the chunk come before its own.
    pub(crate) fn chunk([packed, slots, embedded, keys, values, factors]: [&View; 6], rows: usize) -> Self {
        let [packed, slots, embedded, keys, values, factors] = [packed, slots, embedded, keys, values, factors].map(View::clone);
        Self { history: History::new(rows), packed, slots, embedded, keys, values, factors, rows }
    }

    /// Places the rows of a pass, as `History::place` does. The commands of the
    /// pass can already be encoded.
    ///
    /// # Safety
    /// No committed command that uses this state is still running.
    pub unsafe fn place(&mut self, parents: &[Option<usize>]) {
        let slots = self.history.place(parents);
        // SAFETY: the caller has the memory alone.
        unsafe { self.slots.write(0, slots.as_flattened()) }
    }
}

/// Threadgroups that add the stage into one row in the parted form.
const ADD_PARTS: usize = 4;

/// The steps in their order. Each one waits for the one before. `decode` and
/// `products` read no stream, so they can run beside the blocks before.
#[derive(Debug)]
pub struct Kernels {
    decode: Pipeline,
    /// Each with the most rows that it takes. The matrix is read once for each such
    /// part of a pass.
    products: Vec<(usize, Pipeline)>,
    gate: Pipeline,
    /// With one threadgroup for a row, and with `ADD_PARTS`.
    adds: [Pipeline; 2],
}

impl Kernels {
    pub fn new(device: &Device) -> io::Result<Self> {
        Self::with_sizes(device, Sizes::default())
    }

    /// The same with product kernels for these numbers of rows.
    pub fn with_sizes(device: &Device, sizes: Sizes) -> io::Result<Self> {
        Self::with(device, sizes.all())
    }

    /// With the same product kernel for passes of every size, which then have the same bits.
    pub fn alike(device: &Device) -> io::Result<Self> {
        Self::with(device, &[MOST_ROWS])
    }

    fn with(device: &Device, rows: &[usize]) -> io::Result<Self> {
        let library = device.library(SOURCE, &[])?;
        Ok(Self {
            decode: library.pipeline("lwie_ngram_decode", 64)?,
            products: rows.iter().map(|&rows| {
                Ok((rows, device.library(SOURCE, &[("ROWS", rows as i64)])?.pipeline("lwie_ngram_product", 128)?))
            }).collect::<io::Result<_>>()?,
            gate: library.pipeline("lwie_ngram_gate", 256)?,
            adds: [
                library.pipeline("lwie_ngram_add", 256)?,
                device.library(SOURCE, &[("PARTS", ADD_PARTS as i64)])?.pipeline("lwie_ngram_add", 256)?,
            ],
        })
    }

    /// Unpacks the table rows of each token.
    pub fn decode(&self, command: &mut Command, state: &State, rows: usize) {
        assert!(rows <= state.rows);
        command.dispatch::<u32>(&self.decode, &[&state.packed, &state.embedded], &[], rows);
    }

    /// The keys, and the values in the slots of their rows. With `small_first` the
    /// threadgroups of the smaller matrix start before the others.
    pub fn products(&self, command: &mut Command, tensors: &Tensors, state: &State, rows: usize, small_first: bool) {
        assert!(rows <= state.rows);
        for first in (0..rows).step_by(MOST_ROWS) {
            let count = MOST_ROWS.min(rows - first);
            let (_, product) = self.products.iter().find(|(size, _)| *size >= count).expect("the last one takes them all");
            let mut products = [(&tensors.key, &state.keys, WIDE, 0), (&tensors.value, &state.values, ROW, 1)];
            if small_first {
                products.reverse();
            }
            for (matrix, output, outputs, in_slots) in products {
                command.dispatch(
                    product, &[matrix, &state.embedded, &state.slots, output],
                    &[first as u32, count as u32, outputs as u32, in_slots], outputs / GROUP_ROWS,
                );
            }
        }
    }

    /// The gate of each stream. Reads the streams before the stage.
    pub fn gate(&self, command: &mut Command, tensors: &Tensors, state: &State, streams: &View, rows: usize) {
        self.check(state, streams, rows);
        command.dispatch::<u32>(&self.gate, &[
            &state.keys, streams, &tensors.key_norm, &tensors.query_norm, &state.values, &state.slots, &state.factors,
        ], &[], rows);
    }

    /// Adds the gated values and their convolution into the streams. With `parted`, more
    /// threadgroups share a row. The bits stay.
    pub fn add(&self, command: &mut Command, tensors: &Tensors, state: &State, streams: &View, rows: usize, parted: bool) {
        self.check(state, streams, rows);
        command.dispatch::<u32>(&self.adds[usize::from(parted)], &[
            &state.values, &state.factors, &state.slots, &tensors.convolution, &tensors.convolution_norm, streams,
        ], &[], rows * if parted { ADD_PARTS } else { 1 });
    }

    fn check(&self, state: &State, streams: &View, rows: usize) {
        assert!(rows <= state.rows && rows * WIDE * FLOAT <= streams.length());
    }
}

const _: () = assert!(TAPS == 4, "the kernels read four taps");
