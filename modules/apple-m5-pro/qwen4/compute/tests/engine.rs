//! The plain step on a small made model.

#[path = "fixtures/expected.rs"]
mod expected;
#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::reference::KeyValues;
use small::{Small, BLOCKS, VOCABULARY};

/// Some tokens come twice, so that some n-grams and experts do too.
const TEXT: [u32; 14] = [11, 4095, 11, 4095, 7, 90, 7, 11, 4095, 0, 0, 0, 5, 2048];
/// The blocks whose rows are captured, in place of those that the draft reads.
const CAPTURES: [usize; 2] = [0, 2];
/// The block whose misses lose the pass.
const LOST_AT: usize = 2;

/// The tokens that need an expert that no token before them used, from the
/// experts of a block.
fn new_experts(experts: &[u32]) -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    let used = experts.chunks(experts.len() / TEXT.len());
    used.enumerate().filter_map(|(token, used)| (used.iter().filter(|&&one| seen.insert(one)).count() > 0).then_some(token)).collect()
}

/// The model is of use only if its rows neither vanish nor grow, and if its
/// tokens and its experts differ.
#[test]
fn the_small_model_has_rows_of_a_usual_size() {
    let small = Small::new(&TEXT);
    let reference = small.reference();
    assert_eq!((reference.blocks(), reference.vocabulary()), (BLOCKS, VOCABULARY as usize));
    let run = reference.run(&TEXT, KeyValues::Int8, &CAPTURES).unwrap();
    for row in run.captures.iter().chain([&run.hidden]) {
        let size = (row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32).sqrt();
        assert!((0.01..100.0).contains(&size), "{size}");
    }
    let mut experts = run.experts.concat();
    experts.sort_unstable();
    experts.dedup();
    assert!(experts.len() > 16, "{experts:?}");
    // A lost pass is then tried also with several rows on the tape.
    let late = new_experts(&run.experts[LOST_AT]);
    assert!(late.last().is_some_and(|&token| token >= 3), "{late:?}");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::*;
    use expected::{Expected, Found};
    use small::{CAPTURES, SLOTS};
    use lwie_qwen4_metal::dense::Layout;
    use lwie_qwen4_metal::engine::{state_bytes, Engine, Form, Held, Part, Replay, Session, Settings};
    use lwie_qwen4_metal::expert_step::{Chaining, Conversion, Mechanism, Options};
    use lwie_qwen4_metal::expert_store::{STAGED, STAGE_BYTES};
    use lwie_qwen4_metal::metal::{Device, HARDWARE};
    use lwie_qwen4_metal::memory::{extent_bytes, Parts, EXPERT_BYTES};
    use lwie_qwen4_metal::output::best_of;

    const WIDTH: usize = 2048;
    /// The most tokens of the text that may have a swap of two experts. The Linux emulation has 2.
    const SWAPS: usize = 3;

    fn engine(device: &Device, small: &Small, experts: Options) -> Engine {
        small::engine(device, small, Settings { experts, ..Settings::default() })
    }

    /// What a step gives, for each token of a text.
    #[derive(Default, PartialEq)]
    struct Rows {
        captures: Vec<Vec<f32>>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
        state: Vec<f32>,
    }

    struct Read {
        rows: Rows,
        /// The steps that lost their pass and ran again.
        repeated: Vec<usize>,
        /// For each block, the experts of each token. Empty if the blocks share a
        /// scratch, which keeps the last one only.
        experts: Vec<Vec<u32>>,
    }

    fn read(engine: &mut Engine, text: &[u32]) -> Rows {
        let Read { rows, repeated, .. } = read_noting(engine, text);
        assert_eq!(repeated, Vec::<usize>::new());
        rows
    }

    fn read_noting(engine: &mut Engine, text: &[u32]) -> Read {
        let mut experts = vec![Vec::new(); if engine.experts().scratches() >= BLOCKS { BLOCKS } else { 0 }];
        let mut repeated = Vec::new();
        let mut session = engine.session().unwrap();
        let mut rows = Rows { captures: vec![Vec::new(); CAPTURES.len()], ..Rows::default() };
        for (position, &token) in text.iter().enumerate() {
            let stepped = engine.step(&mut session, token).unwrap();
            if stepped.repeated {
                repeated.push(position);
            }
            let scores = engine.scores();
            assert_eq!(stepped.best, best_of(&scores, None, 20), "position {position}");
            for (block, all) in rows.captures.iter_mut().enumerate() {
                let first = (Session::place(position as u32) * CAPTURES.len() + block) * WIDTH;
                // SAFETY: the step has ended.
                all.extend(unsafe { session.captures().read::<f32>(first, WIDTH) });
            }
            for (block, all) in experts.iter_mut().enumerate() {
                // SAFETY: the step has ended, and each block has a scratch of its own.
                all.extend(unsafe { engine.experts().routes(block, 1) }.0);
            }
            rows.hidden.extend(engine.hidden());
            rows.scores.extend(scores);
        }
        assert_eq!(session.tokens() as usize, text.len());
        engine.settle(&mut session).unwrap();
        rows.state = (0..3).flat_map(|index| session.state(index)).collect();
        Read { rows, repeated, experts }
    }

    /// One test, because the model takes a while to write.
    #[test]
    fn plain_steps_give_the_rows_of_the_reference_in_every_form() {
        let small = Small::new(&TEXT);
        let expected = Expected::new(small.reference(), &TEXT, &CAPTURES);
        let agrees = |read: &Read| {
            let Rows { captures, hidden, scores, .. } = &read.rows;
            expected.agrees(Found { experts: &read.experts, captures, hidden, scores }, SWAPS)
        };
        let device = Device::open().unwrap();
        the_plan_has_room_for_the_buffers(&device, &small);
        let mut engine = engine(&device, &small, Options { scratches: BLOCKS, ..Options::default() });
        let missing = read_noting(&mut engine, &TEXT);
        assert!(agrees(&missing));
        let reads = engine.counters().read;
        assert!(reads > 0);
        let resident = read_noting(&mut engine, &TEXT);
        assert!(resident.rows == missing.rows, "experts in memory give other bits than missing ones");
        assert_eq!(engine.counters().read, reads);
        // The tape sums the state's rows in another order, so the last bits differ.
        for patience in [0, 16] {
            engine.form = Form { patience, ..Form::default() };
            assert!(agrees(&read_noting(&mut engine, &TEXT)), "the state waits for {patience} rows");
        }
        engine.form = Form::default();
        // Another token before a row changes it.
        let mut other = TEXT;
        other[0] = 12;
        assert!(!agrees(&read_noting(&mut engine, &other)));
        drop(engine);

        // With the default options the blocks share a scratch.
        let mut engine = self::engine(&device, &small, Options::default());
        println!("{:?}, {:?}", engine.experts().mechanism(), engine.experts().reason());
        assert!(read(&mut engine, &TEXT) == missing.rows, "blocks that share a scratch differ");
        for (name, form) in [
            ("shared scratch", Form::default()),
            ("one command", Form { early: false, ..Form::default() }),
            ("parts apart", Form { apart: true, ..Form::default() }),
            ("host step", Form { host_step: true, ..Form::default() }),
        ] {
            engine.form = form;
            assert!(read(&mut engine, &TEXT) == resident.rows, "{name} differs");
        }

        a_step_has_few_dispatches(&mut engine);
        parts_name_each_command(&mut engine);
        an_unknown_token_leaves_the_session_as_it_was(&mut engine);
        // Only a kernel that waits can lose a pass.
        let spins = engine.experts().mechanism() == Mechanism::Spin;
        drop(engine);
        early_dispatches_give_the_same_rows(&device, &small, &agrees);
        if spins {
            a_lost_pass_runs_again(&device, &small, &missing);
        }
        a_replay_leaves_the_steps_as_they_are(&device, &small, &resident.rows.hidden);
    }

    /// The dispatches that start beside those that they read from. A device can run
    /// the later one first, and a step then gives up and runs again.
    fn early_dispatches_give_the_same_rows(device: &Device, small: &Small, agrees: &dyn Fn(&Read) -> bool) {
        for (chaining, conversion) in [
            (Chaining::Never, Conversion::First), (Chaining::Resident, Conversion::Later), (Chaining::Always, Conversion::First),
        ] {
            // Only these round a row the same way whether its experts were in the store or not.
            let same_bits = matches!(conversion, Conversion::First);
            let experts = Options { chaining, conversion, scratches: BLOCKS, ..Options::default() };
            let mut engine = small::engine(device, small, Settings { experts, overlap: true, ..Settings::default() });
            for patience in [0, 2, Form::default().patience] {
                let plain = Form { patience, ..Form::default() };
                engine.form = plain;
                let expected = read_noting(&mut engine, &TEXT);
                assert!(agrees(&expected) && expected.repeated.is_empty());
                for (name, form, same) in [
                    ("early state", Form { early_state: true, ..plain }, true),
                    ("state settled beside", Form { settle_beside: true, ..plain }, true),
                    ("early inputs", Form { early_inputs: true, ..plain }, true),
                    ("early output", Form { early_output: true, ..plain }, true),
                    ("early route", Form { early_route: true, ..plain }, true),
                    ("shared expert beside", Form { shared_beside: true, ..plain }, chaining != Chaining::Never),
                    ("n-gram gate and sum in one", Form { joined_gate: true, ..plain }, true),
                    ("every barrier held", Form { early_state: true, early_inputs: true, early_output: true, early_route: true, held: Held::Yes, ..plain }, true),
                    ("counts unread", Form { early_state: true, early_inputs: true, early_output: true, early_route: true, held: Held::Unread, ..plain }, true),
                    ("every form that keeps the bits", Form { early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..plain }, true),
                    ("early mixes", Form { early_mix: true, ..plain }, false),
                    ("all", Form { early_mix: true, early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..plain }, false),
                    ("all, in parts", Form { early_mix: true, early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, apart: true, ..plain }, false),
                ] {
                    engine.form = form;
                    let found = read_noting(&mut engine, &TEXT);
                    println!("{chaining:?}, patience {patience}, {name}: {} steps ran again", found.repeated.len());
                    assert!(agrees(&found), "{name} is wrong");
                    assert!(!same || !same_bits || found.rows == expected.rows, "{name} differs");
                }
            }
        }
    }

    /// Block `LOST_AT` looks only once for each expert that it misses. The blocks after it
    /// and the recurrent state must not keep what the lost pass left, also when
    /// rows of earlier tokens wait on the tape.
    fn a_lost_pass_runs_again(device: &Device, small: &Small, first: &Read) {
        let mut engine = engine(device, small, Options { loses_at: Some(LOST_AT), ..Options::default() });
        let Read { rows, repeated, .. } = read_noting(&mut engine, &TEXT);
        assert_eq!(repeated, new_experts(&first.experts[LOST_AT]));
        assert!(rows == first.rows, "a pass that ran again differs");
    }

    /// Run first, while the device holds nothing else.
    fn the_plan_has_room_for_the_buffers(device: &Device, small: &Small) {
        let mut engine = engine(device, small, Options::default());
        let mut session = engine.session().unwrap();
        engine.step(&mut session, TEXT[0]).unwrap();
        let weights = Layout::new(&small.trunk()).total();
        let store = SLOTS as u64 * EXPERT_BYTES + (STAGED * STAGE_BYTES) as u64;
        // The head of this model has fewer scores, so it takes less than its part.
        let planned = state_bytes(3) + Parts::planned(0).head * u64::from(VOCABULARY) / 248_320;
        let held = device.buffers() - weights - store - extent_bytes();
        println!("The buffers hold {held} bytes, and the plan {planned}");
        // Metal rounds them up to pages and also counts the kernels. The plan has these
        // bytes in the part of the process.
        println!("Metal allocates {} bytes more", device.allocated() - device.buffers());
        // Without the matrix units the attention needs 1,056,768 bytes less.
        assert!(held <= planned && held * 10 >= planned * 9, "{held} bytes are not within 10% below {planned}");
    }

    /// 12 dispatches for a recurrent block, 15 for one with attention, and 12 around them.
    /// One or two of a block's are empty, because the route chooses the form of its passes.
    fn a_step_has_few_dispatches(engine: &mut Engine) {
        engine.form = Form::default();
        let mut session = engine.session().unwrap();
        let stepped = engine.step(&mut session, TEXT[0]).unwrap();
        if engine.experts().mechanism() == Mechanism::Spin {
            assert_eq!(stepped.times.len(), 2);
            assert_eq!(stepped.times.iter().map(|times| times.dispatches).sum::<usize>(), 3 * 12 + 15 + 12);
        }
    }

    fn parts_name_each_command(engine: &mut Engine) {
        engine.form = Form { apart: true, ..Form::default() };
        let mut session = engine.session().unwrap();
        let stepped = engine.step(&mut session, TEXT[0]).unwrap();
        let count = |part| stepped.parts.iter().filter(|&&own| own == part).count();
        assert_eq!((count(Part::Mixes), count(Part::Experts), count(Part::Recurrent)), (18, 4, 3));
        if engine.experts().mechanism() == Mechanism::Spin {
            assert_eq!(stepped.times.len(), stepped.parts.len());
        }
    }

    /// Its own outputs are of no use, so this only holds it to its dispatches.
    fn a_replay_leaves_the_steps_as_they_are(device: &Device, small: &Small, hidden: &[f32]) {
        let options = Options { scratches: 2 * BLOCKS, ..Options::default() };
        let mut engine = engine(device, small, options);
        read(&mut engine, &TEXT);
        let (mut session, mut spare) = (engine.session().unwrap(), engine.session().unwrap());
        let whole = Replay { waits: true, without: None, listed: false, passes: true, rest: true };
        // Another device never computes both products of an expert in one dispatch.
        let passes = if device.name() == HARDWARE { 3 * BLOCKS } else { 2 * BLOCKS };
        let rest = 3 * 12 + 15 + 12 - 3 * BLOCKS;
        for (position, &token) in TEXT.iter().enumerate() {
            let stepped = engine.step(&mut session, token).unwrap();
            assert!(engine.hidden() == hidden[position * WIDTH..][..WIDTH], "position {position} differs after a replay");
            if stepped.reads > 0 {
                continue;
            }
            let mut count = |replay| {
                let times = engine.replay(&session, &mut spare, replay).unwrap();
                (times.dispatches, times.barriers > 0)
            };
            assert_eq!(count(whole), (rest + passes, true));
            assert_eq!(count(Replay { listed: true, ..whole }), (rest + passes, true));
            assert_eq!(count(Replay { waits: false, ..whole }), (rest + passes, false));
            assert_eq!(count(Replay { passes: false, ..whole }), (rest, true));
            assert_eq!(count(Replay { rest: false, ..whole }), (passes, true));
        }
        // A pass of several rows has no dispatch that keeps the index row.
        engine.verify(&mut session, &TEXT[..4], &[None, Some(0), Some(1), Some(2)]).unwrap();
        let times = engine.replay(&session, &mut spare, whole).unwrap();
        assert_eq!((times.dispatches, times.barriers > 0), (rest + passes - 1, true));
    }

    fn an_unknown_token_leaves_the_session_as_it_was(engine: &mut Engine) {
        let mut session = engine.session().unwrap();
        assert!(engine.step(&mut session, VOCABULARY).is_err());
        assert_eq!(session.tokens(), 0);
        engine.step(&mut session, TEXT[0]).unwrap();
    }
}
