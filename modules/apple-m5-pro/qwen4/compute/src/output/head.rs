//! The best tokens of each row, without reading the whole head where that is faster.
//!
//! `parts` has split the head into the four high bits of each code and the two low
//! ones. A product with the first part gives an estimate of every score, in which the
//! low bits count as their middle. What they add to it is at most the sum, over the
//! blocks of 256 inputs, of the norm of the remainder times the norm of the row.
//!
//! 1. The estimates of every token, and the norms of the rows.
//! 2. The tokens with the best estimates, which are the seeds.
//! 3. The exact scores of the seeds. The lowest is the cutoff: as many tokens as
//!    the selection keeps reach it.
//! 4. For each token whose estimate and bound together reach the cutoff, what its
//!    low bits add. The others keep their estimates, which are below the cutoff.
//! 5. The best tokens.
//!
//! The exact score of a token is its estimate plus the sum over its low bits, each
//! rounded to f32. So the selection has the bits of the same formula over every
//! token, which `Scored::All` computes. Then only the blocks of 32 without an admitted
//! number keep their estimates. A product with both parts at once, which larger passes
//! run, sums in another order and can differ in the last bits.
//!
//! `ROUNDING` in skip.metal keeps the bound above what the low bits add once both
//! are rounded. The estimate needs no margin: it is part of the exact score, and
//! rounding `estimate + x` never reverses the order of two values of `x`. In units
//! of 2^-24, relative to the products of the norms:
//!
//! - What the low bits add has at most 44 roundings on any path: one product, four
//!   sums of a run, three across it, its scale, four runs and 31 between lanes. The
//!   scale is exact, an FP16 number times eight bits.
//! - The norm of the inputs has at most 36 under the root, which halves them, and
//!   three after it. The stored norms are rounded up from an f64 root, whose own
//!   error is far smaller.
//! - The bound has six.
//!
//! That is under 100, or 6e-6, and the factor leaves 1e-4. `SMALLEST` covers inputs
//! so small that their squares become zero: 256 of them have a norm under 2e-18.

use super::parts::{Norms, HIGH_BYTES, MOST_INPUTS, NORMS};
use super::penalties::{Penalize, Stored};
use super::{Selection, BLOCK, MOST_KEPT};
use crate::decode::Format;
use crate::dense_product::{Bits, DenseProducts, Rows, Shape, MOST_ROWS};
use crate::metal::{ByteOrder, Command, Device, Pipeline, View, HARDWARE};
use std::io;

pub const SOURCE: &str = include_str!("skip.metal");

/// The most rows of a pass that skips tokens. More rows leave fewer tokens to skip,
/// and a product with the whole head is then faster.
pub const MOST_SKIPPING: usize = 8;

/// The most tokens that such a pass selects over all its rows, for the same reason. 160
/// won on the Mac mini and 256 did not. Nothing between them is measured.
pub const MOST_SOUGHT: usize = 240;

const WORD: usize = size_of::<u32>();
/// SIMD groups in a threadgroup of the kernel for the tokens that stay.
const SIMDS: usize = 4;

/// The tokens that get their exact score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scored {
    /// Those that can be among the best. The others can keep an estimate.
    #[default]
    Reachable,
    /// All, by the same formula and so with the same bits. It is slower.
    All,
}

/// The kernels for rows of f32 or of BF16.
#[derive(Debug)]
struct Kernels {
    /// The product with the high bits.
    estimates: DenseProducts,
    /// With both parts.
    whole: DenseProducts,
    norms: Pipeline,
    cutoff: Pipeline,
    exact: Pipeline,
}

impl Kernels {
    fn new(device: &Device, shape: Shape, alike: bool, rounded: bool) -> io::Result<Self> {
        let library = device.safe_library(
            SOURCE,
            &[("SIMDS", SIMDS as i64), ("ROUNDED", rounded.into())],
        )?;
        Ok(Self {
            estimates: DenseProducts::of_parts(device, shape, Bits::High, alike, rounded)?,
            whole: DenseProducts::of_parts(device, shape, Bits::Apart, alike, rounded)?,
            norms: library.pipeline("lwie_skip_norms", NORMS * BLOCK)?,
            cutoff: library.pipeline("lwie_skip_cutoff", 8 * BLOCK)?,
            exact: library.pipeline("lwie_skip_scores", SIMDS * BLOCK)?,
        })
    }
}

/// The head with its kernels and the memory of a pass. A caller sees no more than the
/// selection, so another way to find it can take its place.
#[derive(Debug)]
pub struct Head {
    shape: Shape,
    /// Both parts, and the second alone.
    matrix: View,
    low: View,
    token_norms: View,
    block_norms: View,
    exact: Kernels,
    rounded: Option<Kernels>,
    /// Whether the size of a pass chooses its formula.
    by_size: bool,
    selection: Selection,
    penalize: Penalize,
    scores: View,
    /// The weight of the vocabulary in each row.
    weights: View,
    row_norms: View,
    cutoffs: View,
    seeds: View,
    rows: usize,
}

impl Head {
    /// For passes of up to `rows` rows over `output.weight`, which `parts::prepare` has
    /// split. With `alike`, passes of every size run the same kernels and formula, in
    /// registers. That is slower, and checks for equal results need it.
    ///
    /// # Safety
    /// No command and no other thread uses the matrix during the call.
    pub unsafe fn new(
        device: &Device,
        matrix: &View,
        shape: Shape,
        rows: usize,
        alike: bool,
    ) -> io::Result<Self> {
        if shape.format != Format::Q6_K
            || shape.inputs > MOST_INPUTS
            || matrix.length() != shape.bytes()
            || !(1..=MOST_ROWS).contains(&rows)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("No head of {rows} rows of {shape:?}"),
            ));
        }
        // In another order the bounds would be wrong, and tokens would be lost unseen.
        if matches!(matrix.order(), Some(ByteOrder::File | ByteOrder::Tiles)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The head is not in two parts: is `parts::prepare` missing?",
            ));
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        // SAFETY: the caller leaves the matrix alone.
        let norms = Norms::new(unsafe { matrix.bytes_mut() }, shape.inputs, threads)?;
        let high = shape.outputs * (shape.inputs / 256) * HIGH_BYTES;
        let rounded = !alike && device.name() == HARDWARE;
        Ok(Self {
            matrix: matrix.clone(),
            low: matrix.part(high, shape.bytes() - high)?,
            token_norms: device.buffer_of(&norms.tokens)?.whole(),
            block_norms: device.buffer_of(&norms.blocks)?.whole(),
            exact: Kernels::new(device, shape, alike, false)?,
            rounded: rounded
                .then(|| Kernels::new(device, shape, false, true))
                .transpose()?,
            by_size: !alike,
            selection: Selection::new(device, shape.outputs, rows)?,
            penalize: Penalize::new(device)?,
            scores: device.buffer(rows * shape.outputs * WORD)?.whole(),
            weights: device.buffer(rows * WORD)?.whole(),
            row_norms: device.buffer(rows * NORMS * WORD)?.whole(),
            cutoffs: device.buffer(rows * WORD)?.whole(),
            seeds: device.buffer(Selection::bytes(MOST_KEPT, rows))?.whole(),
            shape,
            rows,
        })
    }

    /// Writes the best `keep` tokens of each of `rows` rows of the final mix into `best`.
    /// `rounded` says that the rows are stored in BF16, which only a device with the
    /// matrix units takes. The rest is as in `Selection::encode`. Has barriers inside,
    /// and none before or after.
    #[allow(clippy::too_many_arguments)] // The operands of one step.
    pub fn encode(
        &self,
        command: &mut Command,
        hidden: Rows<'_>,
        rounded: bool,
        admitted: Option<&View>,
        keep: usize,
        best: &View,
        rows: usize,
        scored: Scored,
    ) {
        if self.by_size && (rows > MOST_SKIPPING || rows * keep > MOST_SOUGHT) {
            self.encode_scores(command, hidden, rounded, rows);
            command.barrier();
            return self
                .selection
                .encode(command, self.stored(), admitted, keep, best, rows);
        }
        assert!(
            (1..=self.rows).contains(&rows) && (1..=MOST_KEPT).contains(&keep),
            "No selection of {keep} tokens in {rows} rows"
        );
        let blocks = self.shape.outputs.div_ceil(BLOCK);
        assert!(admitted.is_none_or(|words| rows * blocks * WORD <= words.length()));
        let (kernels, scores) = (self.kernels(rounded), self.stored());
        let constants = [
            self.shape.outputs,
            blocks,
            rows,
            self.shape.inputs,
            scores.stride,
            hidden.stride,
            keep,
            admitted.is_some().into(),
            (scored == Scored::Reachable).into(),
        ]
        .map(|value| value as u32);

        // The product checks the rows of the pass too.
        kernels
            .estimates
            .encode(command, self.shape, &self.matrix, hidden, scores, rows);
        command.dispatch(
            &kernels.norms,
            &[hidden.view, &self.row_norms],
            &constants,
            rows,
        );
        command.barrier();
        self.selection
            .encode(command, scores, admitted, keep, &self.seeds, rows);
        command.barrier();
        command.dispatch(
            &kernels.cutoff,
            &[
                &self.matrix,
                &self.low,
                hidden.view,
                &self.scores,
                &self.seeds,
                &self.cutoffs,
            ],
            &constants,
            rows,
        );
        command.barrier();
        command.dispatch(
            &kernels.exact,
            &[
                &self.matrix,
                &self.low,
                hidden.view,
                &self.scores,
                admitted.unwrap_or(&self.scores),
                self.selection.keys(),
                &self.token_norms,
                &self.block_norms,
                &self.row_norms,
                &self.cutoffs,
            ],
            &constants,
            blocks.div_ceil(SIMDS),
        );
        command.barrier();
        self.selection
            .encode_tokens(command, scores, admitted, keep, best, rows);
    }

    /// The same for a request that needs the score of every token: one with `penalties`,
    /// which can lift a token that `encode` would skip, or one that can draw tokens after
    /// the best `keep`. For that one, `temperature` asks for the weight of the vocabulary,
    /// which `whole` then reads.
    #[allow(clippy::too_many_arguments)] // The operands of one step.
    pub fn encode_all(
        &self,
        command: &mut Command,
        hidden: Rows<'_>,
        rounded: bool,
        penalties: Option<&Stored>,
        temperature: Option<f32>,
        keep: usize,
        best: &View,
        rows: usize,
    ) {
        self.encode_scores(command, hidden, rounded, rows);
        command.barrier();
        if let Some(stored) = penalties {
            self.penalize.encode(command, self.stored(), stored, rows);
            command.barrier();
        }
        self.selection
            .encode(command, self.stored(), None, keep, best, rows);
        if let Some(temperature) = temperature {
            // Beside the last kernel of the selection.
            self.selection.encode_whole(
                command,
                self.stored(),
                None,
                temperature,
                &self.weights,
                rows,
            );
        }
    }

    /// The weight of the vocabulary for a row of the last pass, relative to its best token.
    ///
    /// # Safety
    /// No command uses the head during the call.
    pub unsafe fn whole(&self, row: usize) -> f32 {
        // SAFETY: the caller leaves the weights alone.
        unsafe { self.weights.read(row, 1)[0] }
    }

    /// Only the scores, for a request that the device does not select for.
    pub fn encode_scores(
        &self,
        command: &mut Command,
        hidden: Rows<'_>,
        rounded: bool,
        rows: usize,
    ) {
        self.kernels(rounded).whole.encode(
            command,
            self.shape,
            &self.matrix,
            hidden,
            self.stored(),
            rows,
        );
    }

    fn kernels(&self, rounded: bool) -> &Kernels {
        if rounded {
            self.rounded
                .as_ref()
                .expect("the device takes rows of BF16")
        } else {
            &self.exact
        }
    }

    fn stored(&self) -> Rows<'_> {
        Rows {
            view: &self.scores,
            stride: self.shape.outputs,
        }
    }

    /// The scores of one row of the last pass. After `Scored::Reachable`, a token that
    /// cannot be among the best can have its estimate.
    ///
    /// # Safety
    /// No command uses the head during the call.
    pub unsafe fn scores(&self, row: usize) -> Vec<f32> {
        // SAFETY: the caller leaves the scores alone.
        unsafe {
            self.scores
                .read(row * self.shape.outputs, self.shape.outputs)
        }
    }
}
