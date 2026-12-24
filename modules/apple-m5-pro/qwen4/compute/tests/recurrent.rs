//! The recurrent step for the rows of a tree: the plan of each pass, a scalar
//! emulation of the kernel, and on Apple silicon the kernel itself.

#[path = "fixtures/reference.rs"]
mod fixtures;

use fixtures::{config, Tiny, ATTENTION_BLOCK, BLOCKS};
use lwie_qwen4_metal::recurrent::{Step, Tape, BEFORE, PLACES, ROWS, SAVED};

type Parents = Vec<Option<usize>>;

/// splitmix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, end: usize) -> usize {
        (self.next() % end as u64) as usize
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0
    }

    fn tree(&mut self, rows: usize) -> Parents {
        // From one chain to rows that all follow the last token.
        let reach = 1 + self.below(rows);
        (0..rows).map(|row| {
            let back = 1 + self.below(reach);
            row.checked_sub(back)
        }).collect()
    }

    /// A path from the last kept token to any row of the tree, or no row.
    fn path(&mut self, parents: &Parents) -> Vec<usize> {
        let mut path = Vec::new();
        let mut row = self.below(parents.len() + 1).checked_sub(1);
        while let Some(at) = row {
            path.insert(0, at);
            row = parents[at];
        }
        path
    }
}

fn chain(rows: usize) -> Parents {
    (0..rows).map(|row| row.checked_sub(1)).collect()
}

/// The smallest tree that saves one state, and the smallest that saves two.
fn saves_one() -> Parents {
    vec![None, Some(0), None, Some(2)]
}

fn saves_two() -> Parents {
    // Two branches of five rows: a row that two branches of two rows follow.
    let branch = |first: usize| [None, Some(first), Some(first + 1), Some(first), Some(first + 3)];
    [branch(0), branch(5)].concat()
}

/// One pass for each of the four kernels: up to eight rows or more, with and
/// without saved states.
fn one_for_each_kernel() -> [Parents; 4] {
    [chain(8), saves_one(), chain(ROWS), saves_two()]
}

#[test]
fn a_walk_saves_no_more_states_than_its_kernel_holds() {
    let saved = |parents: &Parents| Tape::default().pass(parents).saved();
    assert_eq!(one_for_each_kernel().map(|parents| saved(&parents)), [0, 1, 0, SAVED]);
    // Every tree of up to eight rows: each row follows an earlier one or none.
    let mut trees = vec![Parents::new()];
    for row in 0..ROWS / 2 {
        trees = trees.iter().flat_map(|tree| {
            (0..=row).map(move |parent| [tree.clone(), vec![parent.checked_sub(1)]].concat())
        }).collect();
        assert!(trees.iter().all(|tree| saved(tree) <= 1));
    }
    assert_eq!(trees.len(), 40_320);
}

/// The plan without numbers: a state is the list of the tokens applied to it.
#[test]
fn every_row_reads_its_own_ancestors() {
    let mut random = Random(1);
    let mut most_saved = 0;
    for round in 0..3000 {
        let mut tape = Tape::new(random.below(ROWS + 1));
        let (mut places, mut stored) = ([None; PLACES], vec![99]);
        let (mut text, mut token) = (Vec::new(), 100);
        for _ in 0..12 {
            let rows = 1 + random.below(ROWS);
            let parents = if round % 4 == 0 { chain(rows) } else { random.tree(rows) };
            let step = tape.pass(&parents);
            let state = apply(&step, &places, &mut stored);
            assert_eq!(state, text, "the state with the waiting rows is the text");
            assert_eq!(usize::from(step.rows), rows);
            most_saved = most_saved.max(step.saved());
            assert!(step.saved() <= if rows > ROWS / 2 { SAVED } else { 1 });

            let expected: Vec<Vec<i32>> = (0..rows).map(|row| {
                let mut line = vec![token + row as i32];
                let mut above = parents[row];
                while let Some(parent) = above {
                    line.insert(0, token + parent as i32);
                    above = parents[parent];
                }
                [text.clone(), line].concat()
            }).collect();
            // The taps of a row read the three tokens before it.
            for (row, line) in expected.iter().enumerate() {
                let found = step.before[row].map(|from| match usize::from(from) {
                    255 => None,
                    from if from >= PLACES => Some(token + (from - PLACES) as i32),
                    place => places[place],
                });
                let before = &line[..line.len() - 1];
                let wanted = std::array::from_fn::<_, BEFORE, _>(|tap| {
                    (before.len() + tap).checked_sub(BEFORE).map(|at| before[at])
                });
                assert_eq!(found, wanted);
            }
            let (mut state, mut saved, mut seen) = (state, [const { Vec::new() }; SAVED], [false; ROWS]);
            for visit in &step.visits[..rows] {
                let row = usize::from(visit.row);
                if visit.restore > 0 {
                    state = saved[usize::from(visit.restore) - 1].clone();
                }
                assert!(!std::mem::replace(&mut seen[row], true));
                let updated = [state.clone(), vec![token + row as i32]].concat();
                assert_eq!(updated, expected[row]);
                if visit.save > 0 {
                    saved[usize::from(visit.save) - 1] = state.clone();
                }
                if visit.advance > 0 {
                    state = updated;
                }
            }
            for row in 0..rows {
                places[usize::from(step.places[row])] = Some(token + row as i32);
            }
            let kept = random.path(&parents);
            text.extend(kept.iter().map(|&row| token + row as i32));
            tape.keep(&kept);
            token += rows as i32;
        }
        if let Some(step) = tape.settle() {
            assert_eq!((step.rows, step.store), (0, 1));
            apply(&step, &places, &mut stored);
        }
        assert!(text.is_empty() || stored == text);
        assert!(tape.settle().is_none());
    }
    assert_eq!(most_saved, SAVED);
}

fn apply(step: &Step, places: &[Option<i32>; PLACES], stored: &mut Vec<i32>) -> Vec<i32> {
    let mut state = if step.empty > 0 { Vec::new() } else { stored.clone() };
    let waiting = &step.waiting_places[..step.waiting.into()];
    state.extend(waiting.iter().map(|&place| places[usize::from(place)].expect("the place holds a row")));
    if step.store > 0 {
        stored.clone_from(&state);
    }
    state
}

#[test]
fn patience_decides_when_the_state_is_stored() {
    let stores = |patience| {
        let mut tape = Tape::new(patience);
        (0..12).map(|_| {
            let step = tape.pass(&chain(2));
            tape.keep(&[0, 1]);
            step.store
        }).collect::<Vec<_>>()
    };
    assert_eq!(stores(0), [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(stores(6), [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]);
}

#[test]
#[should_panic(expected = "one path")]
fn a_row_is_not_kept_without_its_parent() {
    let mut tape = Tape::default();
    tape.pass(&chain(3));
    tape.keep(&[0, 2]);
}

/// The sizes and weights of one block.
struct Block {
    size: usize,
    key_heads: usize,
    value_heads: usize,
    convolution: Vec<f32>,
    a: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
}

/// The rows that the two products give, for a list of tokens.
#[derive(Clone, Default)]
struct Inputs {
    projected: Vec<f32>,
    gates: Vec<f32>,
}

impl Block {
    fn keys(&self) -> usize {
        self.key_heads * self.size
    }

    fn values(&self) -> usize {
        self.value_heads * self.size
    }

    fn projected(&self) -> usize {
        2 * self.keys() + 2 * self.values()
    }

    fn select(&self, inputs: &Inputs, tokens: &[usize]) -> Inputs {
        let pick = |rows: &[f32], width: usize| {
            tokens.iter().flat_map(|&token| &rows[token * width..][..width]).copied().collect()
        };
        Inputs { projected: pick(&inputs.projected, self.projected()), gates: pick(&inputs.gates, 2 * self.value_heads) }
    }
}

/// A row as the state reads it.
#[derive(Clone, Default)]
struct Taped {
    raw: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    betas: Vec<f32>,
    decays: Vec<f32>,
}

/// The kernel in scalar code: the same steps, with sums in index order.
struct Emulation<'a> {
    block: &'a Block,
    state: Vec<f32>,
    tape: Vec<Taped>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |sum, (a, b)| a.mul_add(*b, sum))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn advance(state: &mut [f32], key: &[f32], decay: f32, delta: f32) {
    state.iter_mut().zip(key).for_each(|(state, key)| *state = state.mul_add(decay, delta * key));
}

/// Runs passes over the rows of a step.
trait Machine {
    fn run(&mut self, step: &Step, inputs: &Inputs) -> Vec<f32>;
    fn state(&self) -> Vec<f32>;
}

impl<'a> Emulation<'a> {
    fn new(block: &'a Block) -> Self {
        Self { block, state: vec![f32::NAN; block.values() * block.size], tape: vec![Taped::default(); PLACES] }
    }
}

impl Machine for Emulation<'_> {
    fn run(&mut self, step: &Step, inputs: &Inputs) -> Vec<f32> {
        let block = self.block;
        let (size, keys, raw) = (block.size, block.keys(), 2 * block.keys() + block.values());
        let own = |row: usize| &inputs.projected[row * block.projected()..][..block.projected()];
        let mut queries = Vec::new();
        let rows: Vec<_> = (0..usize::from(step.rows)).map(|row| {
            let mut mixed = vec![0.0; raw];
            for tap in 0..=BEFORE {
                let source = match step.before[row].get(tap).map(|&from| usize::from(from)) {
                    None => own(row),
                    Some(255) => continue,
                    Some(from) if from >= PLACES => own(from - PLACES),
                    Some(place) => &self.tape[place].raw,
                };
                for (channel, value) in mixed.iter_mut().enumerate() {
                    *value += block.convolution[channel * (BEFORE + 1) + tap] * source[channel];
                }
            }
            mixed.iter_mut().for_each(|value| *value *= sigmoid(*value));
            for head in mixed[..2 * keys].chunks_exact_mut(size) {
                let scale = 1.0 / (dot(head, head) + 1e-6).sqrt();
                head.iter_mut().for_each(|value| *value *= scale);
            }
            queries.push(mixed[..keys].to_vec());
            let gates = &inputs.gates[row * 2 * block.value_heads..][..2 * block.value_heads];
            let (beta, alpha) = gates.split_at(block.value_heads);
            Taped {
                raw: own(row)[..raw].to_vec(),
                keys: mixed[keys..2 * keys].to_vec(),
                values: mixed[2 * keys..].to_vec(),
                betas: beta.iter().map(|&value| sigmoid(value)).collect(),
                decays: alpha.iter().zip(&block.bias).zip(&block.a).map(|((alpha, bias), a)| {
                    let x = alpha + bias;
                    ((x.max(0.0) + (-x.abs()).exp().ln_1p()) * a).exp()
                }).collect(),
            }
        }).collect();

        let mut output = vec![0.0; rows.len() * block.values()];
        for line in 0..block.values() {
            let head = line / size;
            let at = head % block.key_heads * size;
            let stored = &mut self.state[line * size..][..size];
            let mut state = if step.empty > 0 { vec![0.0; size] } else { stored.to_vec() };
            for &place in &step.waiting_places[..step.waiting.into()] {
                let row = &self.tape[usize::from(place)];
                let (key, decay) = (&row.keys[at..][..size], row.decays[head]);
                let delta = (-decay).mul_add(dot(&state, key), row.values[line]) * row.betas[head];
                advance(&mut state, key, decay, delta);
            }
            if step.store > 0 {
                stored.copy_from_slice(&state);
            }
            let mut saved = vec![Vec::new(); SAVED];
            for visit in &step.visits[..rows.len()] {
                if visit.restore > 0 {
                    state.clone_from(&saved[usize::from(visit.restore) - 1]);
                }
                let index = usize::from(visit.row);
                let row = &rows[index];
                let (key, query) = (&row.keys[at..][..size], &queries[index][at..][..size]);
                let decay = row.decays[head];
                let delta = (-decay).mul_add(dot(&state, key), row.values[line]) * row.betas[head];
                output[index * block.values() + line] =
                    decay.mul_add(dot(&state, query), delta * dot(query, key)) / (size as f32).sqrt();
                if visit.save > 0 {
                    saved[usize::from(visit.save) - 1].clone_from(&state);
                }
                if visit.advance > 0 {
                    advance(&mut state, key, decay, delta);
                }
            }
        }
        for (index, line) in output.chunks_exact_mut(size).enumerate() {
            let (row, head) = (index / block.value_heads, index % block.value_heads);
            let gate = &own(row)[raw + head * size..][..size];
            let scale = 1.0 / (dot(line, line) / size as f32 + 1e-6).sqrt();
            for ((value, weight), gate) in line.iter_mut().zip(&block.norm).zip(gate) {
                *value *= scale * weight * sigmoid(*gate);
            }
        }
        for (row, &place) in rows.into_iter().zip(&step.places) {
            self.tape[usize::from(place)] = row;
        }
        output
    }

    fn state(&self) -> Vec<f32> {
        self.state.clone()
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// One row for each token, storing the state each time. Gives the outputs and the
/// state at the end.
fn plain(block: &Block, machine: &mut dyn Machine, inputs: &Inputs, tokens: &[usize]) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut tape = Tape::new(0);
    let outputs = tokens.iter().map(|&token| {
        let output = machine.run(&tape.pass(&[None]), &block.select(inputs, &[token]));
        tape.keep(&[0]);
        output
    }).collect();
    if let Some(step) = tape.settle() {
        machine.run(&step, &Inputs::default());
    }
    (outputs, machine.state())
}

/// Runs trees and chains over random tokens and compares every row, and the state
/// at the end, with plain steps over that row's own text. Every bit is equal.
fn trees_equal_plain_steps<'a>(
    block: &Block, inputs: &Inputs, mut machine: impl FnMut() -> Box<dyn Machine + 'a>, rounds: usize,
) {
    let tokens = inputs.gates.len() / (2 * block.value_heads);
    let mut random = Random(7);
    for round in 0..rounds {
        let mut tape = Tape::new([0, 5, ROWS][round % 3]);
        let mut passes = machine();
        let mut text: Vec<usize> = Vec::new();
        for pass in 0..4 {
            let rows = [ROWS, 8, 1, 5, 11, 2][(round + pass) % 6];
            // The first rounds go through every kernel with each patience.
            let parents = match one_for_each_kernel().into_iter().nth((round + pass) % 4) {
                Some(parents) if round < 3 => parents,
                _ => random.tree(rows),
            };
            let rows = parents.len();
            let own: Vec<_> = (0..rows).map(|_| random.below(tokens)).collect();
            let found = passes.run(&tape.pass(&parents), &block.select(inputs, &own));
            for row in 0..rows {
                let mut line = vec![own[row]];
                let mut above = parents[row];
                while let Some(parent) = above {
                    line.insert(0, own[parent]);
                    above = parents[parent];
                }
                let line = [text.clone(), line].concat();
                let (outputs, _) = plain(block, &mut *machine(), inputs, &line);
                let found = &found[row * block.values()..][..block.values()];
                assert!(bits(found) == bits(&outputs[line.len() - 1]), "round {round}, pass {pass}, row {row}");
            }
            let kept = random.path(&parents);
            text.extend(kept.iter().map(|&row| own[row]));
            tape.keep(&kept);
        }
        if let Some(step) = tape.settle() {
            passes.run(&step, &Inputs::default());
        }
        if !text.is_empty() {
            let (_, state) = plain(block, &mut *machine(), inputs, &text);
            assert!(bits(&passes.state()) == bits(&state), "the state after round {round}");
            // Another last token leaves another state, so the comparison can fail.
            let gates = |token: usize| block.select(inputs, &[token]).gates;
            let last = *text.last().unwrap();
            *text.last_mut().unwrap() = (0..tokens).find(|&token| gates(token) != gates(last)).unwrap();
            let (_, other) = plain(block, &mut *machine(), inputs, &text);
            assert!(bits(&state) != bits(&other));
        }
    }
}

#[track_caller]
fn close(found: &[f32], expected: &[f32]) {
    let difference = lwie_qwen4_metal::check::difference(expected, found);
    assert!(difference.largest < 1e-5, "{difference:?}");
}

/// A recurrent block of the tiny model, with what its products give for llama.cpp's rows.
fn tiny_block(tiny: &Tiny, index: usize) -> (Block, Inputs, Vec<f32>) {
    let c = config();
    let input = include_bytes!("fixtures/reference/mixer_in.f32").as_chunks::<4>().0;
    let input: Vec<_> = input.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect();
    let input = &input[index * input.len() / BLOCKS..][..input.len() / BLOCKS];
    let result = tiny.reference().recurrent(index, input).unwrap().unwrap();
    let values = |name: &str| tiny.values(&format!("blk.{index}.{name}"));
    let block = Block {
        size: c.recurrent_head,
        key_heads: c.recurrent_key_heads,
        value_heads: c.recurrent_value_heads,
        convolution: values("ssm_conv1d.weight"),
        a: values("ssm_a"),
        bias: values("ssm_dt.bias"),
        norm: values("ssm_norm.weight"),
    };
    (block, Inputs { projected: result.projected, gates: result.beta_alpha }, result.gated)
}

#[test]
fn emulated_steps_equal_the_reference() {
    let tiny = Tiny::new();
    assert!(tiny.reference().recurrent(ATTENTION_BLOCK, &[0.0; 16]).unwrap().is_none());
    for index in (0..BLOCKS).filter(|&index| index != ATTENTION_BLOCK) {
        let (block, inputs, expected) = tiny_block(&tiny, index);
        let tokens: Vec<_> = (0..expected.len() / block.values()).collect();
        let (outputs, _) = plain(&block, &mut Emulation::new(&block), &inputs, &tokens);
        close(&outputs.concat(), &expected);
    }
}

#[test]
fn emulated_trees_equal_plain_steps() {
    let tiny = Tiny::new();
    let (block, inputs, _) = tiny_block(&tiny, 0);
    trees_equal_plain_steps(&block, &inputs, || Box::new(Emulation::new(&block)), 60);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::*;
    use lwie_qwen4_metal::metal::{Buffer, Device};
    use lwie_qwen4_metal::recurrent::{Memory, Recurrent, Weights};

    /// Random weights and rows of the sizes of the model.
    fn synthetic(tokens: usize) -> (Block, Inputs) {
        let mut random = Random(3);
        let mut draw = |count: usize, base: f32, scale: f32| -> Vec<f32> {
            (0..count).map(|_| base + scale * random.value()).collect()
        };
        let block = Block {
            size: 128,
            key_heads: 16,
            value_heads: 32,
            convolution: draw(4 * 8192, 0.2, 0.5),
            a: draw(32, -0.5, 0.4),
            bias: draw(32, -2.0, 1.0),
            norm: draw(128, 1.0, 0.25),
        };
        let inputs = Inputs { projected: draw(tokens * block.projected(), 0.0, 2.0), gates: draw(tokens * 64, 0.0, 2.0) };
        (block, inputs)
    }

    struct Kernel<'a> {
        device: &'a Device,
        kernel: &'a Recurrent,
        weights: &'a Weights,
        memory: Memory,
        copies: Option<&'a Buffer>,
    }

    impl Machine for Kernel<'_> {
        fn run(&mut self, step: &Step, inputs: &Inputs) -> Vec<f32> {
            let rows = usize::from(step.rows);
            // A pass without rows still binds the three buffers.
            let of = |values: &[f32]| self.device.buffer_of(if values.is_empty() { &[0.0_f32] } else { values }).unwrap();
            let (projected, gates) = (of(&inputs.projected), of(&inputs.gates));
            let output = self.device.buffer(rows.max(1) * Recurrent::OUTPUT_BYTES).unwrap();
            let copies: Vec<_> = self.copies.iter().map(|copies| copies.whole()).collect();
            let mut command = self.device.command().unwrap();
            self.kernel.encode_with(
                &mut command, step, &self.memory, 0, self.weights,
                [&projected.whole(), &gates.whole(), &output.whole()], &copies.iter().collect::<Vec<_>>(),
            );
            command.commit().wait().unwrap();
            // SAFETY: the only command that uses the output has ended.
            unsafe { output.whole().read(0, rows * 4096) }
        }

        fn state(&self) -> Vec<f32> {
            // SAFETY: `run` waits for each command.
            unsafe { self.memory.state(0).read(0, 4096 * 128) }
        }
    }

    fn weights(device: &Device, block: &Block) -> Weights {
        let view = |values: &[f32]| device.buffer_of(values).unwrap().whole();
        Weights {
            convolution: view(&block.convolution), a: view(&block.a), bias: view(&block.bias), norm: view(&block.norm),
        }
    }

    #[test]
    fn the_kernel_equals_the_emulation_and_its_own_plain_steps() {
        let device = Device::open().unwrap();
        let (block, inputs) = synthetic(24);
        let weights = weights(&device, &block);
        let tokens: Vec<_> = (0..24).collect();
        let (expected, expected_state) = plain(&block, &mut Emulation::new(&block), &inputs, &tokens);
        let copies = device.buffer(ROWS * Recurrent::STATE_BYTES).unwrap();
        let mut first: Option<Vec<Vec<f32>>> = None;
        for (simd_groups, copied) in [(8, false), (4, false), (16, false), (8, true)] {
            let macros: &[_] = if copied { &[("COPIES", 1)] } else { &[] };
            let kernel = Recurrent::compile(&device, simd_groups, macros).unwrap();
            let machine = || {
                let memory = Memory::new(&device, 1).unwrap();
                let copies = copied.then_some(&copies);
                Box::new(Kernel { device: &device, kernel: &kernel, weights: &weights, memory, copies }) as Box<dyn Machine + '_>
            };
            let (outputs, state) = plain(&block, &mut *machine(), &inputs, &tokens);
            close(&outputs.concat(), &expected.concat());
            close(&state, &expected_state);
            // Every form of the kernel gives the same bits.
            assert!(first.get_or_insert_with(|| outputs.clone()) == &outputs, "{simd_groups} SIMD groups, copies {copied}");
            trees_equal_plain_steps(&block, &inputs, machine, 5);
        }
    }

    /// The forms that spread a state row over a SIMD group, and those that read the
    /// state before the pass, within the limit of the emulation.
    #[test]
    fn other_forms_equal_the_emulation() {
        let device = Device::open().unwrap();
        let (block, inputs) = synthetic(24);
        let weights = weights(&device, &block);
        for macros in [&[("WIDE", 1)][..], &[("READ", 1)], &[("READ", 1), ("WIDE", 1)]] {
            let kernel = Recurrent::compile(&device, 8, macros).unwrap();
            let machine = || {
                let memory = Memory::new(&device, 1).unwrap();
                Box::new(Kernel { device: &device, kernel: &kernel, weights: &weights, memory, copies: None }) as Box<dyn Machine>
            };
            let mut passes = machine();
            let (mut tape, mut emulation, mut random) = (Tape::new(5), Emulation::new(&block), Random(5));
            for pass in 0..12 {
                let parents = match one_for_each_kernel().into_iter().nth(pass) {
                    Some(parents) => parents,
                    None => random.tree([ROWS, 7, 12, 3][pass % 4]),
                };
                let own: Vec<_> = parents.iter().map(|_| random.below(24)).collect();
                let (step, inputs) = (tape.pass(&parents), block.select(&inputs, &own));
                close(&passes.run(&step, &inputs), &emulation.run(&step, &inputs));
                tape.keep(&random.path(&parents));
            }
            if macros == [("WIDE", 1)] {
                trees_equal_plain_steps(&block, &inputs, machine, 3);
            }
        }
    }
}
