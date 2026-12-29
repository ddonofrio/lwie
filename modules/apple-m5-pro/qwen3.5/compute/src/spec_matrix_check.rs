//! The matrix products of joint passes on the real model: how near they are,
//! what they take beside the exact kernels, and what they change in a pass.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf cargo test --release --lib -- --ignored --nocapture matrix_
//! ```
use super::{
    spec_q8_check::{
        stats, Group, Item, Rig, GROUPS, MAX_N, REF_AT, X_AT, X_STRIDE, Y_AT, Y_STRIDE,
    },
    *,
};
use crate::{
    metal::{Encoder, Slice, SpecLayout, SpecWidth},
    native_encoder::raw,
    spec_matrix::{instance, Hold, Shape, EIGHT, ROUND_ENTRY, SOURCE},
};
use std::{
    collections::HashMap,
    env,
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::BufReader,
    time::Instant,
};

/// Position 0 of the columns stored in BF16, after what `Rig` lays out.
/// They take the place of the last reference columns, which no check reads.
const STORED_AT: usize = REF_AT + (MAX_N - 8) * Y_STRIDE * 4;

fn number(name: &str, default: usize) -> usize {
    env::var(name).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("{name} is a number"))
    })
}

/// Prints the interval of the timed work when it ends, in nanoseconds of
/// `CLOCK_MONOTONIC`, which `benchmarks/tools/steady.py` judges.
struct Timed(u64);

fn monotonic() -> u64 {
    const CLOCK_MONOTONIC: u32 = 6;
    extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    unsafe { clock_gettime_nsec_np(CLOCK_MONOTONIC) }
}

impl Timed {
    fn start() -> Self {
        Self(monotonic())
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        println!("MATRIX_INTERVAL {} {}", self.0, monotonic());
    }
}

fn hold(name: &str) -> Hold {
    match name {
        "bf16" => Hold::Bf16,
        "fp16" => Hold::Fp16,
        "stored" => Hold::Stored,
        "simd" => Hold::Simd,
        _ => panic!("bf16, fp16, stored or simd, not {name}"),
    }
}

/// `POSITIONS:HOLD:PARTS:LANES`, for example `8:bf16:8:1`.
fn shape(text: &str) -> Shape {
    let parts: Vec<&str> = text.split(':').collect();
    let [positions, form, split, lanes] = parts[..] else {
        panic!("POSITIONS:HOLD:PARTS:LANES, not {text}")
    };
    Shape::new(
        positions.parse().unwrap(),
        hold(form),
        split.parse().unwrap(),
        lanes.parse().unwrap(),
    )
}

const FORMS: [Hold; 4] = [Hold::Bf16, Hold::Fp16, Hold::Stored, Hold::Simd];

const SWEEP: &str = "8:bf16:4:1,8:bf16:8:1,8:bf16:16:1,8:fp16:8:1,8:stored:4:1,8:stored:8:1,8:stored:16:1,\
    8:fp16:16:1,8:simd:4:1,8:simd:8:1,16:simd:4:1,\
    4:bf16:8:1,4:stored:8:1,16:bf16:4:1,16:bf16:8:1,16:fp16:8:1,16:stored:8:1,16:bf16:4:2,16:stored:4:2,16:stored:4:3";

fn sweep() -> Vec<Shape> {
    env::var("LWIE_MATRIX_SWEEP")
        .unwrap_or_else(|_| SWEEP.into())
        .split(',')
        .map(shape)
        .collect()
}

/// Every shape of the sweep, compiled for each layout it fits. Each form
/// has its own library.
struct Kernels {
    _libraries: Vec<OwnedMetal>,
    round: OwnedMetal,
    states: HashMap<(usize, Shape), OwnedMetal>,
}

impl Kernels {
    fn compile(rig: &Rig, sweep: &[Shape]) -> Self {
        let device = rig.model.device.0;
        let (library, mut round) =
            unsafe { raw::library(device, SOURCE, &[(ROUND_ENTRY.to_string(), 128)]).unwrap() };
        let round = round.remove(0).expect("the rounding kernel compiles");
        let mut found = Self {
            _libraries: vec![library],
            round,
            states: HashMap::new(),
        };
        for hold in FORMS {
            let (source, names, keys) =
                Self::source(sweep.iter().copied().filter(|s| s.hold == hold));
            if names.is_empty() {
                continue;
            }
            match unsafe { raw::library(device, &source, &names) } {
                Ok((library, states)) => {
                    found._libraries.push(library);
                    found.states.extend(
                        keys.into_iter()
                            .zip(states)
                            .filter_map(|(key, state)| Some((key, state?))),
                    );
                }
                Err(error) => panic!("{hold:?}: {error}"),
            }
        }
        found
    }

    /// The source of some shapes, and the name, threads, layout and shape of each kernel.
    #[allow(clippy::type_complexity)] // Two lists that go to two calls.
    fn source(
        shapes: impl Iterator<Item = Shape>,
    ) -> (String, Vec<(String, u32)>, Vec<(usize, Shape)>) {
        let (mut source, mut names, mut keys) = (String::from(SOURCE), Vec::new(), Vec::new());
        for (i, shape) in shapes.enumerate() {
            for layout in SpecLayout::ALL.into_iter().filter(|&l| shape.fits(l)) {
                let name = format!("m_{}_{i}", layout.index());
                source.push_str(&instance(&name, layout, shape));
                names.push((name, shape.threads()));
                keys.push((layout.index(), shape));
            }
        }
        (source, names, keys)
    }

    fn params(words: [u32; 4]) -> [u8; 16] {
        let mut bytes = [0; 16];
        for (out, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Store the columns of X in BF16, as a pass has to before each group of
    /// products that shares them.
    fn round(
        &self,
        rig: &Rig,
        e: &mut MetalEncoder,
        columns: u32,
        positions: u32,
    ) -> io::Result<()> {
        // The units read whole tiles of 8 or 16 positions.
        let positions = positions.next_multiple_of(if positions <= 8 { 8 } else { 16 });
        let params = Self::params([positions, columns / 32, X_STRIDE as u32, X_STRIDE as u32]);
        e.dispatch_raw(
            &self.round,
            (positions * columns / 4).div_ceil(128),
            128,
            &[rig.at(X_AT), rig.at(STORED_AT)],
            &params,
        )?;
        e.buffer_barrier()
    }

    /// False when the shape has no kernel for this layout.
    fn product(
        &self,
        rig: &Rig,
        e: &mut MetalEncoder,
        item: &Item,
        shape: Shape,
    ) -> io::Result<bool> {
        let Some(state) = self.states.get(&(item.layout.index(), shape)) else {
            return Ok(false);
        };
        let x = if shape.hold == Hold::Stored {
            STORED_AT
        } else {
            X_AT
        };
        let mut buffers: Vec<Slice> = item.weights.clone();
        buffers.extend([rig.at(x), rig.at(Y_AT)]);
        let params = Self::params([
            item.rows,
            item.columns / 32,
            X_STRIDE as u32,
            Y_STRIDE as u32,
        ]);
        e.dispatch_raw(
            state,
            shape.groups(item.rows).expect("whole tiles"),
            shape.threads(),
            &buffers,
            &params,
        )?;
        Ok(true)
    }
}

/// Root mean square of the differences, and the largest, over the root mean
/// square of the reference column. The worst column counts.
fn distance(rig: &mut Rig, rows: usize, positions: usize) -> (f64, f64) {
    let column = |rig: &mut Rig, at: usize| -> Vec<f64> {
        rig.bytes(at, rows * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f64::from(f32::from_le_bytes(*v)))
            .collect()
    };
    (0..positions).fold((0.0, 0.0), |worst, n| {
        let reference = column(rig, REF_AT + n * Y_STRIDE * 4);
        let found = column(rig, Y_AT + n * Y_STRIDE * 4);
        let size = (reference.iter().map(|v| v * v).sum::<f64>() / rows as f64).sqrt();
        let square = reference
            .iter()
            .zip(&found)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / rows as f64;
        let most = reference
            .iter()
            .zip(&found)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        // A comparison with NaN is false, so a NaN has to become the worst value.
        let bound = |v: f64| {
            if v.is_finite() {
                v / size
            } else {
                f64::INFINITY
            }
        };
        (
            f64::max(worst.0, bound(square.sqrt())),
            f64::max(worst.1, bound(most)),
        )
    })
}

/// The Metal compiler takes the engine's library and every shape of the sweep.
/// Needs a Mac whose Metal has the tensor headers and no model.
#[test]
fn matrix_products_compile_in_every_shape() {
    let device = OwnedMetal(unsafe { lwie_metal_device() });
    if device.0.is_null() {
        println!("No Metal device: nothing compiled");
        return;
    }
    let engine = [(None, crate::spec_matrix::library())];
    let forms = FORMS.map(|hold| {
        (
            Some(hold),
            Kernels::source(sweep().into_iter().filter(|s| s.hold == hold)).0,
        )
    });
    for (hold, source) in engine.into_iter().chain(forms) {
        if let Err(error) = unsafe { raw::library(device.0, &source, &[]) } {
            let message = error.to_string();
            assert!(message.contains("metal_tensor"), "{hold:?}: {message}");
            println!("Not compiled here, {hold:?}: {message}");
        }
    }
}

/// Every shape on every matrix. BF16 keeps 8 bits of a position and FP16 11, as
/// the weights do in every form, so the limits are 5e-3 and 1e-3 of the size of
/// a column, and twice that for gate times up, whose two factors round.
#[test]
#[ignore = "loads OmniCoder and runs every projection on the GPU; requires exclusive machine access"]
fn matrix_products_stay_near_the_single_position_kernel() {
    let mut rig = Rig::load();
    let items = std::mem::take(&mut rig.items);
    let sweep = sweep();
    let kernels = Kernels::compile(&rig, &sweep);
    // Without a kernel nothing would be checked.
    for layout in SpecLayout::ALL {
        for shape in sweep.iter().filter(|s| s.fits(layout)) {
            assert!(
                kernels.states.contains_key(&(layout.index(), *shape)),
                "{layout:?} {shape:?} has no kernel"
            );
        }
    }
    let mut worst: HashMap<(usize, Shape), (f64, f64)> = HashMap::new();
    let mut failures = Vec::new();
    for item in &items {
        // The rounded columns lie over the last references, so these come first.
        rig.references(item, MAX_N - 8);
        for &shape in sweep.iter().filter(|s| s.fits(item.layout)) {
            let positions = shape.total() as usize;
            let compared = positions.min(MAX_N - 8);
            rig.poison_output(item, positions);
            if shape.hold == Hold::Stored {
                rig.time(|e| kernels.round(&rig, e, item.columns, shape.total()));
            }
            let mut ran = false;
            rig.time(|e| {
                ran = kernels.product(&rig, e, item, shape)?;
                Ok(())
            });
            if !ran {
                continue;
            } // A refused form.
            let found = distance(&mut rig, item.rows as usize, compared);
            let planes = if item.layout == SpecLayout::GateUp {
                2.0
            } else {
                1.0
            };
            let limit = planes
                * if matches!(shape.hold, Hold::Bf16 | Hold::Stored) {
                    5e-3
                } else {
                    1e-3
                };
            if found.0 > limit {
                failures.push(format!(
                    "{:?} {}x{} {shape:?}: {found:?}",
                    item.layout, item.rows, item.columns
                ));
            }
            let entry = worst.entry((item.layout.index(), shape)).or_default();
            *entry = (entry.0.max(found.0), entry.1.max(found.1));
        }
    }
    for layout in SpecLayout::ALL {
        for shape in &sweep {
            if let Some((square, most)) = worst.get(&(layout.index(), *shape)) {
                println!(
                    "MATRIX_NEAR layout={layout:?} shape={shape:?} rms={square:.2e} max={most:.2e}"
                );
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Arm {
    Exact(usize),
    Matrix(Shape),
}

/// GPU time of all the products of a pass, and of each group of them. The
/// exact kernels at 1, 4, 8 and 16 positions are the control; a stored shape
/// also pays the rounding before each group of products that shares its input.
/// `LWIE_MATRIX_ROUNDS` (default 7) counts rounds after two that warm up.
#[test]
#[ignore = "loads OmniCoder and times every projection in place; requires exclusive machine access"]
fn matrix_products_measured_in_place() {
    let mut rig = Rig::load();
    let items = std::mem::take(&mut rig.items);
    let sweep = sweep();
    let kernels = Kernels::compile(&rig, &sweep);
    let rounds = number("LWIE_MATRIX_ROUNDS", 7);
    let width = |n| {
        SpecWidth::ALL
            .into_iter()
            .find(|w| w.positions() == n)
            .unwrap()
    };
    let mut arms = vec![Arm::Exact(1), Arm::Exact(4), Arm::Exact(8), Arm::Exact(16)];
    // A second arm of eight gives the noise.
    arms.push(Arm::Exact(8));
    arms.extend(sweep.iter().map(|&s| Arm::Matrix(s)));
    let encode =
        |rig: &Rig, e: &mut MetalEncoder, arm: Arm, group: Option<Group>| -> io::Result<()> {
            let mut fresh = true;
            for item in items.iter().filter(|i| group.is_none_or(|g| i.group == g)) {
                match arm {
                    Arm::Exact(1) => rig.base(e, item)?,
                    Arm::Exact(n) => rig.table(e, item, width(n))?,
                    Arm::Matrix(shape) => {
                        if fresh && shape.hold == Hold::Stored {
                            kernels.round(rig, e, item.columns, shape.total())?;
                        }
                        assert!(
                            kernels.product(rig, e, item, shape)?,
                            "time shapes that fit every layout"
                        );
                        if item.barrier {
                            e.buffer_barrier()?;
                        }
                    }
                }
                fresh = item.barrier;
            }
            Ok(())
        };
    arms.retain(|arm| match *arm {
        Arm::Matrix(shape) => {
            let whole = SpecLayout::ALL
                .iter()
                .all(|l| kernels.states.contains_key(&(l.index(), shape)));
            if !whole {
                println!("MATRIX_SKIP {shape:?} does not fit every layout");
            }
            whole
        }
        Arm::Exact(_) => true,
    });
    let scopes: Vec<Option<Group>> = [None].into_iter().chain(GROUPS.map(Some)).collect();
    let mut times: HashMap<(usize, Option<Group>), Vec<f64>> = HashMap::new();
    let timed = Timed::start();
    for round in 0..rounds + 2 {
        let mut order: Vec<usize> = (0..arms.len()).collect();
        order.rotate_left(round / 2 * 5 % arms.len());
        if round % 2 == 1 {
            order.reverse();
        }
        for i in order {
            for &scope in &scopes {
                let seconds = rig.time(|e| encode(&rig, e, arms[i], scope));
                if round >= 2 {
                    times.entry((i, scope)).or_default().push(seconds * 1e3);
                }
            }
        }
    }
    drop(timed);
    for (i, arm) in arms.iter().enumerate() {
        for &scope in &scopes {
            let (median, min, max) = stats(times.get_mut(&(i, scope)).unwrap());
            println!("MATRIX_TIME arm={arm:?} scope={scope:?} median_ms={median:.3} min_ms={min:.3} max_ms={max:.3}");
        }
    }
}

/// Eight sequences over the two texts of the fixtures, Python for the even ones
/// and Spanish prose for the odd, `context` positions each, and the IDs that
/// follow in each text.
fn eight(context: usize, following: usize) -> (NativeModel, Vec<Vec<u32>>) {
    let path = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
    let file = File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model =
        NativeModel::load_sequences(BufReader::new(file), len, context + following + 1, 8).unwrap();
    model.enable_speculation().unwrap();
    model
        .set_matrix_products(true)
        .expect("the matrix products compile and their operands are in place");
    model.set_fp16_prefill(true).unwrap();
    let mut reader = BufReader::new(File::open(&path).unwrap());
    let words =
        crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, len).unwrap())
            .unwrap();
    let texts = [
        include_str!("../tests/fixtures/python_decode_3000.py"),
        include_str!("../tests/fixtures/quijote_3000.txt"),
    ]
    .map(|text| crate::text::encode(&words, text).unwrap());
    let ids: Vec<Vec<u32>> = (0..8)
        .map(|s| {
            let text = &texts[s % 2];
            // Each sequence starts at another place, and a long one repeats its text.
            text.iter()
                .cycle()
                .skip(s / 2 * text.len() / 4)
                .take(context + following)
                .copied()
                .collect()
        })
        .collect();
    for (s, ids) in ids.iter().enumerate() {
        model.select(s).unwrap();
        model.reset().unwrap();
        model.greedy(&ids[..context]).unwrap();
    }
    (model, ids)
}

/// The model's first choice after each ID of eight texts, by the way the
/// texts share the passes: alone in plain steps, four and eight at a time with
/// the exact products, and eight with the matrix products in the engine's form
/// (one, two and four IDs of each text in a pass) and in those that
/// `LWIE_MATRIX_HOLDS` names. Prints the share of each that
/// agrees with the plain steps, so the exact products give the noise that the
/// number of requests brings by itself. Asks 98% of the engine's form.
#[test]
#[ignore = "loads OmniCoder and runs thousands of positions; requires exclusive machine access"]
fn matrix_products_keep_the_first_choices_of_plain_steps() {
    let (context, steps) = (
        number("LWIE_MATRIX_CONTEXT", 512),
        number("LWIE_MATRIX_STEPS", 256),
    );
    let (mut model, ids) = eight(context, steps);
    let holds = env::var("LWIE_MATRIX_HOLDS").unwrap_or_else(|_| "bf16,fp16,simd".into());
    let mut arms = vec![
        ("plain", 1),
        ("exact", 4),
        ("exact", 8),
        ("matrix", 8),
        ("wide", 8),
        ("widest", 8),
    ];
    arms.extend(
        holds
            .split(',')
            .filter(|name| !name.is_empty())
            .map(|name| (name, 8)),
    );
    let (mut plain, mut engine) = (Vec::new(), 1.0_f64);
    for (name, group) in arms {
        match name {
            "plain" | "exact" => model.set_matrix_products(false).unwrap(),
            "matrix" | "wide" | "widest" => model.set_matrix_products(true).unwrap(),
            _ => {
                if let Err(error) = model.set_matrix_hold(hold(name)) {
                    println!("MATRIX_REFUSED {name}: {error}");
                    continue;
                }
            }
        }
        let mut run = vec![vec![0; steps]; 8];
        for (s, ids) in ids.iter().enumerate() {
            model.select(s).unwrap();
            model.reset().unwrap();
            model.greedy(&ids[..context]).unwrap();
        }
        for first in (0..8).step_by(group) {
            // Two IDs of each text in a pass of sixteen columns, and four in one of thirty-two.
            if let "wide" | "widest" = name {
                let rows = if name == "wide" { 2 } else { 4 };
                for step in (0..steps).step_by(rows) {
                    let lanes: Vec<(usize, &[u32])> = ids
                        .iter()
                        .enumerate()
                        .map(|(s, ids)| (s, &ids[context + step..context + steps.min(step + rows)]))
                        .collect();
                    let mut tokens = model
                        .run_lanes(&lanes, crate::speculate::Pass::Tokens)
                        .unwrap()
                        .into_iter();
                    for (s, ids) in lanes {
                        for i in 0..ids.len() {
                            run[s][step + i] = tokens.next().unwrap();
                        }
                    }
                }
                continue;
            }
            for step in 0..steps {
                if group == 1 {
                    model.select(first).unwrap();
                    run[first][step] = model.greedy(&[ids[first][context + step]]).unwrap();
                    continue;
                }
                let lanes: Vec<(usize, u32)> = (first..first + group)
                    .map(|s| (s, ids[s][context + step]))
                    .collect();
                for (&(s, _), token) in lanes.iter().zip(model.step_sequences(&lanes).unwrap()) {
                    run[s][step] = token;
                }
            }
        }
        if plain.is_empty() {
            plain = run.clone();
        }
        let each: Vec<usize> = plain
            .iter()
            .zip(&run)
            .map(|(a, b)| a.iter().zip(b).filter(|(a, b)| a == b).count())
            .collect();
        let share = each.iter().sum::<usize>() as f64 / (steps * 8) as f64;
        println!("MATRIX_CHOICES arm={name} requests={group} context={context} positions={} same={share:.4} by_sequence={each:?}",
            steps * 8);
        if matches!(name, "matrix" | "wide" | "widest") {
            engine = engine.min(share);
        }
    }
    assert!(engine >= 0.98, "{engine}");
}

/// The time of whole joint steps from the same contexts, one arm after another and
/// then back. `LWIE_MATRIX_ARMS` names them as `REQUESTSxROWS:FORM`: that many
/// sequences with that many tokens each, whose rate is that of drafts that are all
/// right and cost nothing. The forms are `exact`, `registers` (rounded in registers),
/// `stored` (rounded once in memory) and `joint`, the engine's: `stored` in a concurrent
/// encoder. `LWIE_MATRIX_ROUNDS` (default 4)
/// rounds have two visits of `LWIE_MATRIX_STEPS` (default 12) steps for each arm.
#[test]
#[ignore = "loads OmniCoder and generates on the GPU; requires exclusive machine access"]
fn matrix_products_measured_in_whole_steps() {
    let context = number("LWIE_MATRIX_CONTEXT", 1000);
    let (rounds, steps) = (
        number("LWIE_MATRIX_ROUNDS", 4),
        number("LWIE_MATRIX_STEPS", 12),
    );
    let names = env::var("LWIE_MATRIX_ARMS")
        .unwrap_or_else(|_| "8x1:exact,8x1:registers,8x1:stored,8x1:joint".into());
    let arms: Vec<(&str, usize, usize, &str)> = names
        .split(',')
        .map(|name| {
            let (shape, form) = name.split_once(':').expect("REQUESTSxROWS:FORM");
            let (lanes, rows) = shape.split_once('x').expect("REQUESTSxROWS");
            (name, lanes.parse().unwrap(), rows.parse().unwrap(), form)
        })
        .collect();
    let following = arms.iter().map(|arm| arm.2).sum::<usize>() * 2 * steps * (rounds + 1);
    let (mut model, ids) = eight(context, following);
    let mut times = vec![Vec::new(); arms.len()];
    let mut at = [context; 8];
    let timed = Timed::start();
    for round in 0..=rounds {
        for arm in (0..arms.len()).chain((0..arms.len()).rev()) {
            let (name, lanes, rows, form) = arms[arm];
            model.set_matrix_products(form != "exact").unwrap();
            let scratch = &mut model.speculation.as_mut().unwrap().scratch;
            (scratch.stores_positions, scratch.one_by_one) = match form {
                "exact" | "registers" => (false, true),
                "stored" => (true, true),
                "joint" => (true, false),
                _ => panic!("unknown form in {name}"),
            };
            let started = Instant::now();
            for _ in 0..steps {
                let step: Vec<(usize, &[u32])> = (0..lanes)
                    .map(|s| (s, &ids[s][at[s]..at[s] + rows]))
                    .collect();
                model
                    .run_lanes(&step, crate::speculate::Pass::Tokens)
                    .unwrap();
                for at in &mut at[..lanes] {
                    *at += rows;
                }
            }
            // The first round warms up.
            if round > 0 {
                times[arm].push(started.elapsed().as_secs_f64() * 1e3 / steps as f64);
            }
        }
    }
    drop(timed);
    for (&(name, lanes, rows, _), times) in arms.iter().zip(&mut times) {
        let (median, min, max) = stats(times);
        println!("MATRIX_STEP arm={name} context={context} median_ms={median:.3} min_ms={min:.3} max_ms={max:.3} tokens_s={:.1}",
            (lanes * rows) as f64 * 1e3 / median);
    }
}

/// A concurrent encoder gives a joint step the scores of a serial one, bit for bit.
#[test]
#[ignore = "loads OmniCoder and generates on the GPU; requires exclusive machine access"]
fn a_concurrent_joint_pass_keeps_the_bits_of_a_serial_one() {
    let (context, steps) = (number("LWIE_MATRIX_CONTEXT", 900), 6);
    let (mut model, ids) = eight(context, steps * 4);
    for (lanes, rows, matrix) in [
        (8, 1, true),
        (8, 1, false),
        (8, 4, true),
        (4, 1, false),
        (4, 2, true),
        (4, 2, false),
        (3, 1, false),
        (2, 4, false),
    ] {
        model.set_matrix_products(matrix).unwrap();
        let mut runs = Vec::new();
        // The concurrent run twice: a missing barrier need not show the first time.
        for one_by_one in [true, false, false] {
            model.speculation.as_mut().unwrap().scratch.one_by_one = one_by_one;
            for (s, ids) in ids[..lanes].iter().enumerate() {
                model.select(s).unwrap();
                model.reset().unwrap();
                // Sequences at different lengths take different readers of their caches.
                model.greedy(&ids[..context - s * 100]).unwrap();
            }
            let mut scores: Vec<u64> = Vec::new();
            for step in 0..steps {
                let step: Vec<(usize, &[u32])> = ids[..lanes]
                    .iter()
                    .enumerate()
                    .map(|(s, ids)| {
                        let at = context - s * 100 + step * rows;
                        (s, &ids[at..at + rows])
                    })
                    .collect();
                model
                    .run_lanes(&step, crate::speculate::Pass::Full)
                    .unwrap();
                for i in 0..lanes * rows {
                    let logits = model.speculation.as_ref().unwrap().scratch.logits(i);
                    let mut hash = DefaultHasher::new();
                    model
                        .speculation_bytes(logits, VOCABULARY as usize * 4)
                        .unwrap()
                        .hash(&mut hash);
                    scores.push(hash.finish());
                }
            }
            runs.push(scores);
        }
        assert!(
            runs[0] == runs[1] && runs[0] == runs[2],
            "{lanes} requests of {rows}"
        );
        println!("CONCURRENT_BITS requests={lanes} rows={rows} matrix={matrix} same");
    }
}

/// The largest value at the input of each kind of product over the two texts,
/// in joint passes with the exact products. FP16 holds 65,504, and the kernels
/// cut what is larger, so the margin has to stay wide.
#[test]
#[ignore = "loads OmniCoder and runs thousands of positions; requires exclusive machine access"]
fn matrix_inputs_stay_far_below_the_largest_fp16() {
    // Each sequence starts a quarter of its text later, so these steps cover both.
    let steps = number("LWIE_MATRIX_STEPS", 800);
    let (mut model, ids) = eight(1, steps);
    model.set_matrix_products(false).unwrap();
    unsafe {
        model.pipelines.enable_spec_peak(model.device.0).unwrap();
    }
    model.speculation.as_mut().unwrap().scratch.record_peaks = true;
    for step in 1..=steps {
        let lanes: Vec<(usize, u32)> = ids
            .iter()
            .enumerate()
            .map(|(s, ids)| (s, ids[step]))
            .collect();
        model.step_sequences(&lanes).unwrap();
    }
    let area = model.speculation.as_ref().unwrap().scratch.peak_area();
    let peaks: Vec<f32> = model
        .speculation_bytes(area, 16)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    for (layout, peak) in SpecLayout::ALL.into_iter().zip(&peaks) {
        println!(
            "MATRIX_PEAK layout={layout:?} positions={} largest={peak:.1} margin={:.1}",
            steps * 8,
            65_504.0 / peak
        );
    }
    assert!(
        peaks
            .iter()
            .all(|&peak| peak > 0.0 && peak < 65_504.0 / 8.0),
        "{peaks:?}"
    );
}

/// A position past the largest FP16 gives the products of 65,504, bit for bit.
#[test]
#[ignore = "loads OmniCoder and runs its projections on the GPU; requires exclusive machine access"]
fn a_position_past_the_largest_fp16_counts_as_that_value() {
    let mut rig = Rig::load();
    let items = std::mem::take(&mut rig.items);
    let kernels = Kernels::compile(
        &rig,
        &[
            Shape::new(8, Hold::Fp16, 8, 1),
            Shape::new(8, Hold::Fp16, 16, 1),
        ],
    );
    for layout in SpecLayout::ALL {
        let item = items.iter().find(|item| item.layout == layout).unwrap();
        let shape = EIGHT[layout.index()].1;
        let mut run = |value: f32| {
            // One value of the third position, and its opposite in the sixth.
            for (position, value) in [(2, value), (5, -value)] {
                rig.bytes(X_AT + (position * X_STRIDE + 37) * 4, 4)
                    .copy_from_slice(&value.to_le_bytes());
            }
            rig.poison_output(item, 8);
            rig.time(|e| {
                assert!(kernels.product(&rig, e, item, shape)?);
                Ok(())
            });
            (0..8)
                .flat_map(|n| {
                    rig.bytes(Y_AT + n * Y_STRIDE * 4, item.rows as usize * 4)
                        .to_vec()
                })
                .collect::<Vec<u8>>()
        };
        let (largest, past) = (run(65_504.0), run(1e6));
        assert!(
            largest
                .as_chunks::<4>()
                .0
                .iter()
                .all(|v| f32::from_le_bytes(*v).is_finite()),
            "{layout:?}"
        );
        assert!(largest == past, "{layout:?}");
    }
}
