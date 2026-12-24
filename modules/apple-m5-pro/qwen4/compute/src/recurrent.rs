//! The recurrent step of a block, for the rows of a pass.
//!
//! The rows of a pass form a tree, and only some are kept. A pass therefore leaves
//! the state alone and puts each row's raw inputs, keys, values and gates on a
//! tape. A later pass applies the kept rows to the state, in order, before it
//! reads the state for its own rows. `../../recurrent-step.md` explains the design.
//!
//! [`Tape`] decides which place of the tape a row takes, which kept rows are still
//! to apply and in which order the kernel visits a tree. One tape serves all the
//! blocks, because every block runs the same rows.

/// The most rows of a pass, and the most kept rows that wait for the state.
pub const ROWS: usize = 16;
/// The places of the tape: the rows of a pass beside the ones that wait.
pub const PLACES: usize = 2 * ROWS;
/// Tokens before a row that its taps read.
pub const BEFORE: usize = 3;
/// States that a tree of `ROWS` rows needs to come back to at one time.
pub const SAVED: usize = 2;

/// A tap before the first token, which reads zeros.
const NOTHING: u8 = u8::MAX;
/// Added to the index of a row of the same pass, to tell it from a place.
const OWN: u8 = PLACES as u8;

/// One row in the order in which the kernel walks the tree.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Visit {
    pub row: u8,
    /// The saved state to take first, counted from 1, or 0 to go on with the last one.
    pub restore: u8,
    /// Where to save the state that the row reads, counted from 1, or 0.
    pub save: u8,
    /// Whether to apply the row's own update, because other rows follow it.
    pub advance: u8,
}

/// What one pass does. The kernel reads these bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub rows: u8,
    /// Kept rows to apply first.
    pub waiting: u8,
    /// Whether the state with those rows goes back to memory.
    pub store: u8,
    /// Whether the state in memory is still the empty one, whatever the memory holds.
    pub empty: u8,
    /// The places of the kept rows, in the order of the text.
    pub waiting_places: [u8; ROWS],
    /// The place that each row takes.
    pub places: [u8; ROWS],
    /// For each row, where the raw inputs of the three tokens before it are, the
    /// oldest first: a place, `PLACES` plus a row of this pass, or 255 for none.
    pub before: [[u8; BEFORE]; ROWS],
    pub visits: [Visit; ROWS],
}

// The size of `Step` in recurrent.metal.
const _: () = assert!(size_of::<Step>() == 4 + 16 + 16 + 48 + 64);

impl Step {
    /// The states that the walk saves.
    pub fn saved(&self) -> usize {
        self.visits[..self.rows.into()].iter().map(|visit| visit.save.into()).max().unwrap_or(0)
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: every field is made of bytes, so the struct has no padding.
        unsafe { std::slice::from_raw_parts((&raw const *self).cast(), size_of::<Self>()) }
    }
}

/// The kept rows of one sequence that the state in memory does not have yet, and
/// the places of the last tokens.
#[derive(Debug, Clone)]
pub struct Tape {
    waiting: Vec<u8>,
    /// Places of the last three tokens, the oldest first.
    last: [u8; BEFORE],
    empty: bool,
    /// The rows of the pass that was planned last, until `keep`.
    pass: Vec<Row>,
    /// Kept rows that may wait before a pass stores the state.
    patience: usize,
}

#[derive(Debug, Clone, Copy)]
struct Row {
    parent: Option<usize>,
    place: u8,
}

impl Default for Tape {
    fn default() -> Self {
        Self::new(ROWS)
    }
}

impl Tape {
    /// A sequence without tokens. A pass stores the state when more than `patience`
    /// kept rows could wait after it. Zero stores in every pass that has some.
    pub fn new(patience: usize) -> Self {
        assert!(patience <= ROWS, "At most {ROWS} rows wait");
        Self { waiting: Vec::with_capacity(ROWS), last: [NOTHING; BEFORE], empty: true, pass: Vec::new(), patience }
    }

    /// Plans a pass. `parents` gives for each row the row before it in its own
    /// branch, or none after the last kept token. A parent has a lower index.
    pub fn pass(&mut self, parents: &[Option<usize>]) -> Step {
        assert!(self.pass.is_empty(), "The pass before has to say which rows it keeps");
        assert!((1..=ROWS).contains(&parents.len()), "A pass has 1 to {ROWS} rows");
        assert!(parents.iter().enumerate().all(|(row, parent)| parent.is_none_or(|parent| parent < row)));
        let mut free = (0..PLACES as u8).filter(|place| !self.waiting.contains(place) && !self.last.contains(place));
        self.pass = parents.iter().map(|&parent| Row {
            parent, place: free.next().expect("the waiting rows leave enough places"),
        }).collect();

        let mut depths = [0; ROWS];
        for (row, parent) in parents.iter().enumerate() {
            depths[row] = 1 + parent.map_or(0, |parent| depths[parent]);
        }
        let longest = depths.into_iter().max().unwrap_or(0);
        let mut step = self.step(self.waiting.len() + longest > self.patience);
        step.rows = parents.len() as u8;
        for (row, own) in self.pass.iter().enumerate() {
            step.places[row] = own.place;
            let mut before = self.last;
            let mut above = own.parent;
            let mut outside = self.last.iter().rev();
            for tap in before.iter_mut().rev() {
                *tap = match above {
                    Some(parent) => {
                        above = parents[parent];
                        OWN + parent as u8
                    }
                    None => *outside.next().expect("there are as many last tokens as taps"),
                };
            }
            step.before[row] = before;
        }
        walk(parents, &mut step.visits);
        step
    }

    /// Ends the last pass. `rows` are the kept ones: a path from the last kept
    /// token on, in order.
    pub fn keep(&mut self, rows: &[usize]) {
        let pass = std::mem::take(&mut self.pass);
        let mut parent = None;
        for &row in rows {
            assert_eq!(pass[row].parent, parent, "The kept rows are one path");
            parent = Some(row);
            self.waiting.push(pass[row].place);
            self.last.rotate_left(1);
            self.last[BEFORE - 1] = pass[row].place;
        }
    }

    /// Plans a pass without rows, which brings the state up to date. None if it is.
    pub fn settle(&mut self) -> Option<Step> {
        assert!(self.pass.is_empty(), "The pass before has to say which rows it keeps");
        (!self.waiting.is_empty()).then(|| self.step(true))
    }

    /// Where the raw inputs of the last three tokens are, the oldest first, 255 for
    /// none, and whether the state is still the empty one. The state is up to date.
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    pub(crate) fn last(&self) -> ([u8; BEFORE], bool) {
        assert!(self.pass.is_empty() && self.waiting.is_empty(), "Kept rows still wait for the state");
        (self.last, self.empty)
    }

    /// A prompt has brought the state up to date, and left the raw inputs of the
    /// last three tokens in the first places.
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    pub(crate) fn restart(&mut self) {
        self.last();
        (self.last, self.empty) = ([0, 1, 2], false);
    }

    /// The state and the raw inputs of the last three tokens, in the first places,
    /// are those of a copy.
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    pub(crate) fn resume(&mut self) {
        *self = Self { last: [0, 1, 2], empty: false, ..Self::new(self.patience) };
    }

    /// Forgets the text.
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    pub(crate) fn clear(&mut self) {
        *self = Self::new(self.patience);
    }

    /// The part of a pass that brings the state up to date.
    fn step(&mut self, store: bool) -> Step {
        let store = store && !self.waiting.is_empty();
        let mut waiting_places = [0; ROWS];
        waiting_places[..self.waiting.len()].copy_from_slice(&self.waiting);
        let step = Step {
            rows: 0,
            waiting: self.waiting.len() as u8,
            store: store.into(),
            empty: self.empty.into(),
            waiting_places,
            places: [0; ROWS],
            before: [[NOTHING; BEFORE]; ROWS],
            visits: [Visit::default(); ROWS],
        };
        if store {
            self.waiting.clear();
            self.empty = false;
        }
        step
    }
}

/// Orders the rows of a tree so that few states have to be saved.
///
/// The output of a row needs the state before it and the row's own update, but
/// not the state after it. So the children without children of their own go first
/// and leave the state alone. Of the others, the one with most rows below goes
/// last, because nothing has to come back after it.
fn walk(parents: &[Option<usize>], visits: &mut [Visit; ROWS]) {
    let mut sizes = [1_usize; ROWS];
    for (row, parent) in parents.iter().enumerate().rev() {
        if let Some(parent) = *parent {
            sizes[parent] += sizes[row];
        }
    }
    let children = |of: Option<usize>| {
        let mut rows: Vec<_> = (0..parents.len()).filter(|&row| parents[row] == of).collect();
        rows.sort_by_key(|&row| (sizes[row], row));
        rows
    };
    // Rows still to visit, the next one last, with the saved state to take first.
    let mut open: Vec<(usize, u8, u8, u8)> = Vec::new();
    let add = |open: &mut Vec<_>, parent, level: u8| {
        let rows = children(parent);
        let after = rows.iter().filter(|&&row| sizes[row] > 1).count();
        let mut entries = Vec::new();
        let mut branches = 0;
        for row in rows {
            let branch = sizes[row] > 1;
            let restore = if branch && branches > 0 { level + 1 } else { 0 };
            // The state is saved once, before the first branch that is not the last.
            let save = if branch && branches == 0 && after > 1 { level + 1 } else { 0 };
            branches += usize::from(branch);
            // Below the last branch the saved state is free again.
            let below = if branch && branches < after { level + 1 } else { level };
            entries.push((row, restore, save, below));
        }
        open.extend(entries.into_iter().rev());
    };
    add(&mut open, None, 0);
    let mut next = visits.iter_mut();
    while let Some((row, restore, save, below)) = open.pop() {
        let advance = sizes[row] > 1;
        *next.next().expect("there is a visit for each row") =
            Visit { row: row as u8, restore, save, advance: advance.into() };
        if advance {
            add(&mut open, Some(row), below);
        }
    }
}

pub const SOURCE: &str = include_str!("recurrent.metal");

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Memory, Recurrent, Weights};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use device::COPY;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Step, BEFORE, PLACES, ROWS, SAVED, SOURCE};
    use crate::metal::{Buffer, Command, Device, Pipeline, View};
    use crate::qwen4::{self, RECURRENT_HEAD, RECURRENT_QKV, RECURRENT_RANK, RECURRENT_VALUES};
    use crate::dense;
    use std::io;


    const VALUE: usize = size_of::<f32>();
    /// The queries, keys, values and output gates of a row.
    const PROJECTED: usize = (RECURRENT_QKV + RECURRENT_VALUES) as usize;
    const GATES: usize = 2 * RECURRENT_RANK as usize;
    /// Raw queries, keys and values, then keys and values as the state reads them, then both gates.
    const PLACE: usize = (RECURRENT_QKV + RECURRENT_QKV / 4 + RECURRENT_VALUES) as usize + GATES;
    /// The raw queries, keys and values of a place, in bytes.
    const RAW: usize = RECURRENT_QKV as usize * VALUE;
    const TAPE: usize = PLACES * PLACE * VALUE;
    const STATE: usize = (RECURRENT_VALUES * RECURRENT_HEAD) as usize * VALUE;
    /// Rows that the smaller of the two kernels takes.
    const FEW: usize = ROWS / 2;

    /// The state and the tape of each recurrent block for one sequence.
    #[derive(Debug)]
    pub struct Memory(Vec<Buffer>);

    /// Bytes that a copy of the state of one block takes: the state, and the raw
    /// inputs of the last three tokens.
    pub(crate) const COPY: usize = STATE + BEFORE * RAW;

    impl Memory {
        pub fn new(device: &Device, blocks: usize) -> io::Result<Self> {
            (0..blocks).map(|_| device.buffer(STATE + TAPE)).collect::<io::Result<_>>().map(Self)
        }

        pub fn bytes(&self) -> usize {
            self.0.iter().map(Buffer::length).sum()
        }

        /// The state of the recurrent block with this index among the recurrent
        /// ones: 32 heads, a row of 128 for each value.
        pub fn state(&self, index: usize) -> View {
            self.0[index].view(0, STATE).expect("the buffer starts with the state")
        }

        pub(crate) fn tape(&self, index: usize) -> View {
            self.0[index].view(STATE, TAPE).expect("the tape follows the state")
        }
    }

    /// The tensors of a block that the step reads itself.
    #[derive(Debug, Clone)]
    pub struct Weights {
        pub convolution: View,
        pub a: View,
        pub bias: View,
        pub norm: View,
    }

    impl Weights {
        pub fn new(weights: &dense::Weights, tensors: &qwen4::Recurrent<'_>) -> io::Result<Self> {
            let view = |tensor| weights.view(tensor).cloned();
            Ok(Self {
                convolution: view(tensors.convolution)?,
                a: view(tensors.a)?,
                bias: view(tensors.dt_bias)?,
                norm: view(tensors.norm)?,
            })
        }
    }

    /// Kernels for up to `FEW` and up to `ROWS` rows, each for chains and for trees
    /// that come back to a saved state.
    #[derive(Debug)]
    pub struct Recurrent([[Pipeline; 2]; 2]);

    impl Recurrent {
        /// The bytes of the rows of the products of `attn_qkv_gate` and `ssm_beta_alpha`,
        /// and of an output row, which `ssm_out` reads.
        pub const PROJECTED_BYTES: usize = PROJECTED * VALUE;
        pub const GATE_BYTES: usize = GATES * VALUE;
        pub const OUTPUT_BYTES: usize = RECURRENT_VALUES as usize * VALUE;
        /// What `COPIES` keeps for each row.
        pub const STATE_BYTES: usize = STATE;

        pub fn new(device: &Device) -> io::Result<Self> {
            Self::compile(device, 8, &[])
        }

        /// With `simd_groups` in each group, 4, 8 or 16, and the macros that the source lists.
        pub fn compile(device: &Device, simd_groups: usize, macros: &[(&str, i64)]) -> io::Result<Self> {
            let build = |rows: usize, saved: usize| {
                let mut all = vec![("ROWS", rows as i64), ("SAVED", saved as i64), ("SIMD_GROUPS", simd_groups as i64)];
                all.extend_from_slice(macros);
                device.safe_library(SOURCE, &all)?.pipeline("lwie_recurrent_step", 32 * simd_groups)
            };
            // Up to eight rows never need a second saved state.
            Ok(Self([[build(FEW, 0)?, build(FEW, 1)?], [build(ROWS, 0)?, build(ROWS, SAVED)?]]))
        }

        /// Runs `step` in the recurrent block `index` of `memory`. `projected` and
        /// `gates` hold one row for each row of the step, and so does `output`.
        #[allow(clippy::too_many_arguments)]
        pub fn encode(
            &self, command: &mut Command, step: &Step, memory: &Memory, index: usize, weights: &Weights,
            projected: &View, gates: &View, output: &View,
        ) {
            self.encode_with(command, step, memory, index, weights, [projected, gates, output], &[]);
        }

        /// With the buffer that `COPIES` adds: a state for each row.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_with(
            &self, command: &mut Command, step: &Step, memory: &Memory, index: usize, weights: &Weights,
            [projected, gates, output]: [&View; 3], more: &[&View],
        ) {
            let rows = usize::from(step.rows);
            assert!(
                rows * Self::PROJECTED_BYTES <= projected.length() && rows * Self::GATE_BYTES <= gates.length()
                    && rows * Self::OUTPUT_BYTES <= output.length()
            );
            let pipeline = &self.0[usize::from(rows > FEW)][usize::from(step.saved() > 0)];
            let (state, tape) = (memory.state(index), memory.tape(index));
            let mut views = vec![
                &state, &tape, projected, gates, &weights.convolution, &weights.a, &weights.bias, &weights.norm, output,
            ];
            views.extend_from_slice(more);
            command.dispatch(pipeline, &views, step.bytes(), RECURRENT_RANK as usize);
        }
    }
}
