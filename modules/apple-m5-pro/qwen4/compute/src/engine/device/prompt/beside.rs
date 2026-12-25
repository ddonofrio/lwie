//! Whether a kernel that does not multiply in the matrix units runs beside a product
//! of another chunk, or only after it. A measurement, which no prompt uses.
//! QWEN4-80 has the question and its answer.

use super::{
    invalid, of_rows, prompt, recurrent, Command, Device, Engine, Forms, Mix, Options, Part, Pass, Pipeline, RefCell, Session, Span, Stage,
    StateForm, Stored, Work, EXPERTS, FLOAT, PROJECTED, ROUNDED, ROW,
};
use crate::prompt::product::ROOM_ROWS;
use crate::prompt::recurrent::{GROUP, HEADS};
use std::io;
use std::time::Duration;

/// The most slices that a dispatch is cut into where two kernels take turns without a barrier.
/// The chain of the state then has a threadgroup of 256 threads for each core, half of
/// what a core runs at once, so that it cannot keep a product out.
pub const SLICES: usize = 8;

/// How a kernel and a product stand in a command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// The kernel alone, and the product alone.
    Kernel,
    Product,
    /// One after the other, with a barrier between them.
    Apart,
    /// Without a barrier, in either order.
    KernelFirst,
    ProductFirst,
    /// In two, four or `SLICES` slices that take turns, without a barrier.
    Halves,
    Quarters,
    Turns,
}

impl Order {
    pub const ALL: [Self; 8] =
        [Self::Kernel, Self::Product, Self::Apart, Self::KernelFirst, Self::ProductFirst, Self::Halves, Self::Quarters, Self::Turns];

    fn slices(self) -> usize {
        match self {
            Self::Halves => 2,
            Self::Quarters => 4,
            Self::Turns => SLICES,
            _ => 1,
        }
    }
}

/// The time of one kernel with one product, on average over a command.
#[derive(Debug, Clone, Copy)]
pub struct Beside {
    pub kernel: &'static str,
    pub product: &'static str,
    pub order: Order,
    pub round: usize,
    pub time: Duration,
}

/// Threadgroups of the chain for each core of the M5 Pro that are timed alone. A step
/// in these times shows how many a core runs at once.
const PARTS: [(&str, usize); 7] = [
    ("state chain, 16 groups", 16), ("state chain, 32 groups", 32), ("state chain, 48 groups", 48), ("state chain, 64 groups", 64),
    ("state chain, 80 groups", 80), ("state chain, 96 groups", 96), ("state chain, 112 groups", 112),
];

/// One of some equal slices of a dispatch.
#[derive(Clone, Copy)]
struct Slice {
    index: usize,
    of: usize,
}

const WHOLE: Slice = Slice { index: 0, of: 1 };

/// Encodes a slice of a dispatch, or all of it.
type Encode<'a> = dyn Fn(&mut Command, Slice) -> io::Result<()> + 'a;

/// The chain of the state cut into slices: each kernel starts at a later threadgroup.
fn sliced_scan(device: &Device) -> io::Result<Vec<Pipeline>> {
    const PART: &str = "const uint part = group * CROWD + simd, first_head";
    assert_eq!(prompt::RECURRENT_SUMS_SOURCE.matches(PART).count(), 1);
    let own = prompt::RECURRENT_SUMS_SOURCE.replace(PART, "const uint part = (group + FIRST_GROUP) * CROWD + simd, first_head");
    let source = [recurrent::SOURCE, prompt::RECURRENT_SOURCE, &own].join("\n");
    (0..SLICES).map(|slice| {
        let first = (slice * HEADS * 2 / SLICES) as i64;
        let macros = [("ROWS", 8), ("SIMD_GROUPS", 16), ("PAIRED", 0), ("FIRST_GROUP", first)];
        device.safe_library(&source, &macros)?.pipeline("lwie_prompt_sums_scan", GROUP)
    }).collect()
}

impl Engine {
    /// Times the kernels of the first block outside the matrix units with products of
    /// another chunk. `tokens` has the rows of both chunks. Each command runs its
    /// kernels `repeats` times, and the orders take turns in `rounds` rounds, each the
    /// other way around than the one before. `borrow` takes the memory from the store, as
    /// `Options::borrow` does. The session is of no more use then.
    pub fn time_beside(&mut self, session: &mut Session, tokens: &[u32], repeats: usize, rounds: usize, borrow: bool) -> io::Result<Vec<Beside>> {
        let width = tokens.len() / 2;
        // An expert runs over the rows of its chunk only, as the order in question needs.
        let options = Options { width, group: 1, rooms: 2, borrow, forms: Forms::BEST - Forms::GROUPED, ..Options::default() };
        // Each slice of a product then has whole sets of rows.
        if session.tokens != 0 || session.broken || width == 0 || width * 2 != tokens.len() || !width.is_multiple_of(SLICES * ROOM_ROWS) {
            return Err(invalid(format!("This takes a new session and two chunks of a multiple of {} tokens", SLICES * ROOM_ROWS)));
        }
        self.prepare_prompt(&options)?;
        self.make_room(session, tokens.len() as u64)?;
        self.settle(session)?;
        session.broken = true;
        let slots = self.store.slots();
        let needed = if borrow { 2 * self.needed(&options, width, 1, tokens.len(), tokens.len()) } else { 0 };
        // SAFETY: no command of this engine is running.
        let borrowed = unsafe { self.borrow(needed) };
        let found = borrowed.and_then(|()| self.time_both(session, tokens, &options, repeats, rounds));
        // SAFETY: `time_both` waits for its commands.
        let grown = unsafe { self.store.grow(slots) };
        let found = found?;
        grown?;
        Ok(found)
    }

    fn time_both(&mut self, session: &Session, tokens: &[u32], options: &Options, repeats: usize, rounds: usize) -> io::Result<Vec<Beside>> {
        let rows = options.width;
        let device = &self.device;
        let works = [Work::new(device, options, rows, 1)?, Work::new(device, options, rows, 1)?];
        let own = &self.kernels.blocks[0];
        let Mix::Recurrent { index, projection, gates, weights, .. } = &own.mixer else {
            return Err(invalid("The first block of the model has no recurrent state".into()));
        };
        let kernels = &self.reader.as_ref().expect("prepare_prompt makes it").kernels;
        if kernels.recurrent.form() != StateForm::Sums {
            return Err(invalid("Only the chain of `state_sums` can be cut".into()));
        }
        let scans = sliced_scan(device)?;
        // The first block takes no extent.
        let nothing = device.buffer(8)?.whole();
        let mut store = Some(&mut self.store);
        let mut passes = Vec::new();
        for (number, work) in works.iter().enumerate() {
            let taken = store.take().expect("the pass before gave it back");
            let pass = Pass {
                own: &self.kernels, kernels, store: RefCell::new(taken), device, settings: &self.settings, session,
                claimed: RefCell::default(), converted: RefCell::default(), waited: RefCell::default(), split: RefCell::default(),
                options, work, addresses: nothing.clone(), extents: Vec::new(), end: tokens.len(), kept: None, tail: None,
            };
            let span = Span { rows: number * rows..(number + 1) * rows, position: number * rows };
            let host = &work.host[0][0];
            // SAFETY: no command reads the new memory yet.
            unsafe { host.tokens.write(0, &tokens[span.rows.clone()]) };
            // The whole block leaves the operands that its experts read. Then those of the
            // chain come again, because the stages after it write over them.
            let mut command = device.command()?;
            pass.mixer(&mut command, 0, &span, &work.chunks[0], host, true)?;
            command.barrier();
            pass.product(&mut command, projection.into(), &work.scratch.mixed, &work.scratch.projected, rows);
            pass.product(&mut command, gates.into(), &work.scratch.mixed, &work.scratch.state_gates, rows);
            command.barrier();
            pass.recurrent(&mut command, *index, weights, &span)?;
            command.commit().wait()?;
            if number == 0 {
                store = Some(pass.store.into_inner());
            } else {
                passes.push(pass);
            }
        }
        // The later chunk runs the kernels, and the earlier one the products.
        let pass = passes.pop().expect("the second one stays");
        let [first, second] = &works;
        let rows_of = |slice: Slice| slice.index * rows / slice.of..(slice.index + 1) * rows / slice.of;

        let (state, scratch) = (session.memory.state(*index), &second.scratch);
        let constants = [rows as u32, 0, 0, 1, 2];
        let views = [&state, &scratch.state_pairs, &scratch.state_values, &scratch.state_factors];
        let chain = |command: &mut Command, slice: Slice| {
            // A kernel for each start of a slice, and the one of a prompt for the whole.
            let kernel = if slice.of == 1 { kernels.recurrent.scan() } else { &scans[slice.index * SLICES / slice.of] };
            command.dispatch(kernel, &views, &constants, HEADS * 2 / slice.of);
            Ok(())
        };
        let chunk = &second.chunks[0];
        let norm = |command: &mut Command, slice: Slice| {
            let waiting = [(&chunk.output, &chunk.weights), (&scratch.added, &scratch.weights)];
            pass.norm(command, Some(&own.expert_mix.norm), chunk, scratch, &waiting, true, &rows_of(slice))
        };
        let multiply = |command: &mut Command, slice: Slice| {
            let rows = rows_of(slice);
            let input = of_rows(&first.scratch.mixed, &rows, ROW * ROUNDED)?;
            let output = of_rows(&first.scratch.projected, &rows, PROJECTED * FLOAT)?;
            kernels.products.encode(command, projection.into(), &input, &output, Stored::Float, rows.len());
            Ok(())
        };
        let store = pass.store.borrow();
        let slots: [_; EXPERTS as usize] = std::array::from_fn(|expert| store.slot_of(expert as u32));
        let (part, places) = (Part::new(true, &slots, &[]), store.chunks());
        let operands = pass.expert_operands(&first.chunks[0], &first.scratch.outputs, rows);
        let mut command = device.command()?;
        kernels.experts.encode_stage(&mut command, Stage::Tiles, &part, &places, None, &operands)?;
        command.commit().wait()?;
        // The device finds its threadgroups, so it is not cut: all of it stands after the
        // first slice of the kernel, which leaves room on each core.
        let experts = |command: &mut Command, slice: Slice| match slice.index {
            0 => kernels.experts.encode_stage(command, Stage::Inputs, &part, &places, None, &operands),
            _ => Ok(()),
        };

        let pairs: [(&str, &Encode<'_>, &str, &Encode<'_>); 4] = [
            ("state chain", &chain, "input projection", &multiply), ("norm of a mix", &norm, "input projection", &multiply),
            ("state chain", &chain, "routed experts", &experts), ("norm of a mix", &norm, "routed experts", &experts),
        ];
        let mut found = Vec::new();
        // The first round warms the device up.
        for round in 0..=rounds {
            for (kernel, groups) in PARTS {
                let mut command = device.command()?;
                for repeat in 0..repeats {
                    if repeat > 0 {
                        command.barrier();
                    }
                    command.dispatch(kernels.recurrent.scan(), &views, &constants, groups);
                }
                let time = command.commit().wait()?.length() / repeats as u32;
                if round > 0 {
                    found.push(Beside { kernel, product: "none", order: Order::Kernel, round, time });
                }
            }
            let mut arms: Vec<_> = pairs.iter().flat_map(|pair| Order::ALL.map(|order| (pair, order))).collect();
            if round % 2 == 1 {
                arms.reverse();
            }
            for (&(kernel, small, product, large), order) in arms {
                let mut command = device.command()?;
                for repeat in 0..repeats {
                    if repeat > 0 {
                        command.barrier();
                    }
                    match order {
                        Order::Kernel => small(&mut command, WHOLE)?,
                        Order::Product => large(&mut command, WHOLE)?,
                        Order::Apart => {
                            small(&mut command, WHOLE)?;
                            command.barrier();
                            large(&mut command, WHOLE)?;
                        }
                        Order::ProductFirst => {
                            large(&mut command, WHOLE)?;
                            small(&mut command, WHOLE)?;
                        }
                        Order::KernelFirst | Order::Halves | Order::Quarters | Order::Turns => {
                            for index in 0..order.slices() {
                                let slice = Slice { index, of: order.slices() };
                                small(&mut command, slice)?;
                                large(&mut command, slice)?;
                            }
                        }
                    }
                }
                let time = command.commit().wait()?.length() / repeats as u32;
                if round > 0 {
                    found.push(Beside { kernel, product, order, round, time });
                }
            }
        }
        Ok(found)
    }
}
