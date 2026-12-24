//! The plain step on a small made model.

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::reference::{KeyValues, Run};
use small::{Small, BLOCKS, VOCABULARY};

/// Some tokens come twice, so that some n-grams and experts do too.
const TEXT: [u32; 14] = [11, 4095, 11, 4095, 7, 90, 7, 11, 4095, 0, 0, 0, 5, 2048];
/// The blocks whose rows are captured, in place of those that the draft reads.
const CAPTURES: [usize; 2] = [0, 2];
/// The block whose misses lose the pass.
const LOST_AT: usize = 2;

/// The tokens that need an expert of `block` that no token before them used.
fn new_experts(run: &Run, block: usize) -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    let used = run.experts[block].chunks(run.experts[block].len() / TEXT.len());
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
    let late = new_experts(&run, LOST_AT);
    assert!(late.last().is_some_and(|&token| token >= 3), "{late:?}");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::*;
    use lwie_qwen4_metal::check::difference;
    use lwie_qwen4_metal::dense::{Layout, Weights};
    use lwie_qwen4_metal::engine::{state_bytes, Engine, Form, Part, Replay, Session, Settings};
    use lwie_qwen4_metal::expert_step::{Chaining, Conversion, Mechanism, Options};
    use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, STAGED, STAGE_BYTES};
    use lwie_qwen4_metal::files::ModelFiles;
    use lwie_qwen4_metal::metal::Device;
    use lwie_qwen4_metal::ngram::store::{Reads, RowStore};
    use lwie_qwen4_metal::memory::{extent_bytes, Parts, EXPERT_BYTES};
    use lwie_qwen4_metal::output::best_of;

    const WIDTH: usize = 2048;
    const SLOTS: usize = 256;
    /// The experts round their rows to BF16, and the error goes through the
    /// blocks after them.
    const LIMIT: f64 = 1e-2;

    fn engine(device: &Device, small: &Small, experts: Options) -> Engine {
        engine_with(device, small, Settings { experts, ..Settings::default() })
    }

    fn engine_with(device: &Device, small: &Small, settings: Settings) -> Engine {
        let trunk = small.trunk();
        let files = ModelFiles::open(&small.directory).unwrap();
        let weights = Weights::load(device, &files, &Layout::new(&trunk)).unwrap();
        // Empty, so the first steps miss every expert that they use.
        let files = ExpertFiles::open(&small.directory, &trunk, Reading::default()).unwrap();
        let store = Slots::new(device, files, SLOTS, Box::new(Recent::new(SLOTS))).unwrap();
        let rows = RowStore::open(&small.directory, &trunk.ngram, 1 << 20, Reads::default()).unwrap();
        let settings = Settings { captures: CAPTURES.to_vec(), ..settings };
        // SAFETY: the weights are new and only this engine has them.
        unsafe { Engine::new(device, &weights, &trunk, store, rows, settings).unwrap() }
    }

    /// What a step gives, for each token of a text.
    #[derive(Default, PartialEq)]
    struct Rows {
        captures: Vec<Vec<f32>>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
        state: Vec<f32>,
    }

    fn read(engine: &mut Engine, text: &[u32]) -> Rows {
        let (rows, repeated) = read_noting(engine, text);
        assert_eq!(repeated, []);
        rows
    }

    /// Also gives the steps that lost their pass and ran again.
    fn read_noting(engine: &mut Engine, text: &[u32]) -> (Rows, Vec<usize>) {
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
            rows.hidden.extend(engine.hidden());
            rows.scores.extend(scores);
        }
        assert_eq!(session.tokens() as usize, text.len());
        engine.settle(&mut session).unwrap();
        rows.state = (0..3).flat_map(|index| session.state(index)).collect();
        (rows, repeated)
    }

    /// The error of the median row of each output, as a share of the row. Rounding
    /// can swap two experts with nearly the same score, which moves a few rows a lot,
    /// so the other rows tell whether a kernel is wrong.
    fn errors(expected: [&[f32]; 4], found: [&[f32]; 4]) -> [f64; 4] {
        std::array::from_fn(|output| {
            let width = expected[output].len() / TEXT.len();
            let mut rows: Vec<_> = expected[output].chunks(width).zip(found[output].chunks(width))
                .map(|(expected, found)| difference(expected, found).mean).collect();
            rows.sort_unstable_by(f64::total_cmp);
            rows[rows.len() / 2]
        })
    }

    impl Rows {
        /// After both blocks, before the head, and the scores.
        fn outputs(&self) -> [&[f32]; 4] {
            [&self.captures[0], &self.captures[1], &self.hidden, &self.scores]
        }
    }

    fn close(errors: [f64; 4]) -> bool {
        errors.into_iter().all(|error| error <= LIMIT)
    }

    /// One test, because the model takes a while to write.
    #[test]
    fn plain_steps_give_the_rows_of_the_reference_in_every_form() {
        let small = Small::new(&TEXT);
        let reference = small.reference();
        let run = reference.run(&TEXT, KeyValues::Int8, &CAPTURES).unwrap();
        let scores = reference.logits(&run.hidden).unwrap();
        let device = Device::open().unwrap();
        // The default forms of the expert step round a row in another way when one of
        // its experts is missing, and here a second reading finds them all.
        let unchained = Options { chaining: Chaining::Never, conversion: Conversion::First, ..Options::default() };
        let mut engine = engine(&device, &small, unchained);
        the_plan_has_room_for_the_buffers(&device, &small, &mut engine);
        println!("{:?}, {:?}", engine.experts().mechanism(), engine.experts().reason());

        let first = read(&mut engine, &TEXT);
        let expected = [&run.captures[0], &run.captures[1], &run.hidden, &scores].map(|rows: &Vec<f32>| &rows[..]);
        let found = errors(expected, first.outputs());
        println!("{found:.4?}");
        assert!(close(found), "{found:.4?}");
        assert!(engine.counters().read > 0);
        // Another token before a row changes it.
        let mut other = TEXT;
        other[0] = 12;
        assert!(!close(errors(expected, read(&mut engine, &other).outputs())));

        for (name, form) in [
            ("a second reading", Form::default()),
            ("early", Form { early: true, ..Form::default() }),
            ("parts apart", Form { apart: true, ..Form::default() }),
            ("host step", Form { host_step: true, ..Form::default() }),
        ] {
            engine.form = form;
            assert!(read(&mut engine, &TEXT) == first, "{name} differs");
        }

        a_step_has_few_dispatches(&mut engine);
        parts_name_each_command(&mut engine);
        an_unknown_token_leaves_the_session_as_it_was(&mut engine);
        drop(engine);
        early_dispatches_give_the_same_rows(&device, &small, expected);
        a_lost_pass_runs_again(&device, &small, &first);
        a_replay_leaves_the_steps_as_they_are(&device, &small, &first.hidden);
    }

    /// The dispatches that start beside those that they read from. A device can run
    /// the later one first, and a step then gives up and runs again.
    fn early_dispatches_give_the_same_rows(device: &Device, small: &Small, expected: [&[f32]; 4]) {
        for chaining in [Chaining::Never, Chaining::Resident, Chaining::Always] {
            let same_bits = chaining == Chaining::Never;
            let experts = Options { chaining, conversion: if same_bits { Conversion::First } else { Conversion::Later }, ..Options::default() };
            let mut engine = engine_with(device, small, Settings { experts, overlap: true, ..Settings::default() });
            for patience in [0, 2, Form::default().patience] {
                let plain = Form { patience, ..Form::default() };
                engine.form = plain;
                let expected_bits = read(&mut engine, &TEXT);
                assert!(close(errors(expected, expected_bits.outputs())));
                for (name, form, same) in [
                    ("early state", Form { early_state: true, ..plain }, true),
                    ("state settled beside", Form { settle_beside: true, ..plain }, true),
                    ("both", Form { early_state: true, settle_beside: true, ..plain }, true),
                    ("early mixes", Form { early_mix: true, ..plain }, false),
                    ("all", Form { early_mix: true, early_state: true, settle_beside: true, ..plain }, false),
                    ("all, in parts", Form { early_mix: true, early_state: true, settle_beside: true, apart: true, ..plain }, false),
                ] {
                    engine.form = form;
                    let (rows, repeated) = read_noting(&mut engine, &TEXT);
                    let found = errors(expected, rows.outputs());
                    println!("{chaining:?}, patience {patience}, {name}: {found:.4?}, {} steps ran again", repeated.len());
                    assert!(close(found), "{name}: {found:.4?}");
                    assert!(!same || !same_bits || rows == expected_bits, "{name} differs");
                }
            }
        }
    }

    /// Block `LOST_AT` looks only once for each expert that it misses. The blocks after it
    /// and the recurrent state must not keep what the lost pass left, also when
    /// rows of earlier tokens wait on the tape.
    fn a_lost_pass_runs_again(device: &Device, small: &Small, first: &Rows) {
        let mut engine = engine(device, small, Options { loses_at: Some(LOST_AT), chaining: Chaining::Never, conversion: Conversion::First, ..Options::default() });
        let waits = engine.experts().mechanism() == Mechanism::Spin;
        let (rows, repeated) = read_noting(&mut engine, &TEXT);
        assert_eq!(repeated, if waits { new_experts(&small.reference().run(&TEXT, KeyValues::Int8, &CAPTURES).unwrap(), LOST_AT) } else { Vec::new() });
        assert!(rows == *first, "a pass that ran again differs");
    }

    /// Run first, while the engine has no other session.
    fn the_plan_has_room_for_the_buffers(device: &Device, small: &Small, engine: &mut Engine) {
        let mut session = engine.session().unwrap();
        engine.step(&mut session, TEXT[0]).unwrap();
        let weights = Layout::new(&small.trunk()).total();
        let store = SLOTS as u64 * EXPERT_BYTES + (STAGED * STAGE_BYTES) as u64;
        // The head of this model has fewer scores, so it takes less than its part.
        let planned = state_bytes(3) + Parts::planned(0).head * u64::from(VOCABULARY) / 248_320;
        let held = device.allocated() - weights - store - extent_bytes();
        println!("The buffers hold {held} bytes, and the plan {planned}");
        assert!(held <= planned && held * 20 >= planned * 19, "{held} bytes are not within 5% below {planned}");
    }

    /// 11 dispatches for a recurrent block, 14 for one with attention, and 12 around them.
    fn a_step_has_few_dispatches(engine: &mut Engine) {
        engine.form = Form::default();
        let mut session = engine.session().unwrap();
        let stepped = engine.step(&mut session, TEXT[0]).unwrap();
        if engine.experts().mechanism() == Mechanism::Spin {
            assert_eq!(stepped.times.iter().map(|times| times.dispatches).collect::<Vec<_>>(), [3 * 11 + 14 + 12]);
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
        let options = Options { scratches: 2 * BLOCKS, chaining: Chaining::Never, conversion: Conversion::First, ..Options::default() };
        let mut engine = engine(device, small, options);
        read(&mut engine, &TEXT);
        let (mut session, mut spare) = (engine.session().unwrap(), engine.session().unwrap());
        let whole = Replay { waits: true, without: None, passes: true, rest: true };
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
            assert_eq!(count(whole), (59, true));
            assert_eq!(count(Replay { waits: false, ..whole }), (59, false));
            assert_eq!(count(Replay { passes: false, ..whole }), (59 - 2 * BLOCKS, true));
            assert_eq!(count(Replay { rest: false, ..whole }), (2 * BLOCKS, true));
        }
    }

    fn an_unknown_token_leaves_the_session_as_it_was(engine: &mut Engine) {
        let mut session = engine.session().unwrap();
        assert!(engine.step(&mut session, VOCABULARY).is_err());
        assert_eq!(session.tokens(), 0);
        engine.step(&mut session, TEXT[0]).unwrap();
    }
}
