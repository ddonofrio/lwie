//! The plain step on a small made model.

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
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::dense::{Layout, Weights};
    use lwie_qwen4_metal::engine::{state_bytes, Engine, Form, Part, Replay, Session, Settings};
    use lwie_qwen4_metal::expert_step::{Chaining, Mechanism, Options};
    use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, STAGED, STAGE_BYTES};
    use lwie_qwen4_metal::files::ModelFiles;
    use lwie_qwen4_metal::metal::Device;
    use lwie_qwen4_metal::ngram::store::{Reads, RowStore};
    use lwie_qwen4_metal::memory::{extent_bytes, Parts, EXPERT_BYTES};
    use lwie_qwen4_metal::output::best_of;
    use lwie_qwen4_metal::reference::{Reference, Run, Stage};

    const WIDTH: usize = 2048;
    const SLOTS: usize = 256;
    /// The experts round their rows to BF16, and the error goes through the
    /// blocks after them.
    const LIMIT: f64 = 1e-2;
    /// That error can swap two experts whose router scores are this close, and the
    /// row after them is then another. Scores of chosen experts are 0.1 to 1.5.
    const TIE: f32 = 1e-2;
    /// The most tokens of the text that may have such a swap. The Linux emulation has 2.
    const SWAPS: usize = 3;

    fn engine(device: &Device, small: &Small, experts: Options) -> Engine {
        let trunk = small.trunk();
        let files = ModelFiles::open(&small.directory).unwrap();
        let weights = Weights::load(device, &files, &Layout::new(&trunk)).unwrap();
        // Empty, so the first steps miss every expert that they use.
        let files = ExpertFiles::open(&small.directory, &trunk, Reading::default()).unwrap();
        let store = Slots::new(device, files, SLOTS, Box::new(Recent::new(SLOTS))).unwrap();
        let rows = RowStore::open(&small.directory, &trunk.ngram, 1 << 20, Reads::default()).unwrap();
        let settings = Settings { captures: CAPTURES.to_vec(), experts, ..Settings::default() };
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
        assert_eq!(repeated, []);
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

    /// What the reference gives for the text.
    struct Expected<'a> {
        reference: Reference<'a>,
        run: Run,
        scores: Vec<f32>,
        /// For each block, the rows that its router reads.
        inputs: Vec<Vec<f32>>,
    }

    impl<'a> Expected<'a> {
        fn new(small: &'a Small) -> Self {
            let reference = small.reference();
            let run = reference.run(&TEXT, KeyValues::Int8, &CAPTURES).unwrap();
            let scores = reference.logits(&run.hidden).unwrap();
            let mut inputs = Vec::new();
            let keep = |stage: Stage<'_>| {
                if let Stage::ExpertMix { mixed, .. } = stage {
                    inputs.push(mixed.output.clone());
                }
                Ok(())
            };
            reference.walk(&TEXT, KeyValues::Int8, keep).unwrap();
            Self { reference, run, scores, inputs }
        }

        /// The first block where a token has other experts than in the reference, or
        /// `BLOCKS`, and how far apart the scores of the swapped experts are.
        fn swap(&self, found: &Read, token: usize) -> (usize, f32) {
            for block in 0..BLOCKS {
                let count = self.run.experts[block].len() / TEXT.len();
                let own = |experts: &[u32]| experts[token * count..][..count].to_vec();
                let (expected, found) = (own(&self.run.experts[block]), own(&found.experts[block]));
                let input = &self.inputs[block][token * WIDTH..][..WIDTH];
                let (order, scores) = self.reference.best_experts(block, input, 256).unwrap();
                let score = |expert: &u32| scores[order.iter().position(|one| one == expert).unwrap()];
                let lost = expected.iter().filter(|one| !found.contains(one)).map(score).reduce(f32::max);
                let won = found.iter().filter(|one| !expected.contains(one)).map(score).reduce(f32::min);
                if let (Some(lost), Some(won)) = (lost, won) {
                    return (block, lost - won);
                }
            }
            (BLOCKS, 0.0)
        }

        /// Whether the rows are those of the reference. A token counts up to the
        /// block where rounding swapped two of its experts.
        fn agrees(&self, found: &Read) -> bool {
            assert_eq!(found.experts.len(), BLOCKS);
            let swaps: Vec<_> = (0..TEXT.len()).map(|token| self.swap(found, token)).collect();
            let kept = |blocks: usize, width: usize, rows: &[f32]| -> Vec<f32> {
                let same = swaps.iter().zip(rows.chunks(width)).filter(|((block, _), _)| *block >= blocks);
                same.flat_map(|(_, row)| row.to_vec()).collect()
            };
            let found = &found.rows;
            let mut report = Report::default();
            let mut compare = |name: String, blocks, width, expected: &[f32], found: &[f32]| {
                report.compare_rounded(name, LIMIT, &kept(blocks, width, expected), &kept(blocks, width, found));
            };
            for ((block, expected), found) in CAPTURES.iter().zip(&self.run.captures).zip(&found.captures) {
                compare(format!("rows after block {block}"), block + 1, WIDTH, expected, found);
            }
            compare("rows of the head".into(), BLOCKS, WIDTH, &self.run.hidden, &found.hidden);
            compare("scores".into(), BLOCKS, VOCABULARY as usize, &self.scores, &found.scores);
            println!("{report}");
            let swapped: Vec<_> = swaps.iter().enumerate().filter(|(_, (block, _))| *block < BLOCKS).collect();
            println!("Tokens with a swap, its block and the distance of the scores: {swapped:?}");
            report.passed() && swapped.len() <= SWAPS && swapped.iter().all(|(_, (_, apart))| *apart <= TIE)
        }
    }

    /// One test, because the model takes a while to write.
    #[test]
    fn plain_steps_give_the_rows_of_the_reference_in_every_form() {
        let small = Small::new(&TEXT);
        let expected = Expected::new(&small);
        let device = Device::open().unwrap();
        the_plan_has_room_for_the_buffers(&device, &small);
        // A block that misses no expert sums in another order (`Chaining::Resident`),
        // so equal bits need the same misses.
        let mut engine = engine(&device, &small, Options { scratches: BLOCKS, ..Options::default() });
        let missing = read_noting(&mut engine, &TEXT);
        assert!(expected.agrees(&missing));
        let reads = engine.counters().read;
        assert!(reads > 0);
        let resident = read_noting(&mut engine, &TEXT);
        assert!(expected.agrees(&resident));
        assert_eq!(engine.counters().read, reads);
        // The tape sums the state's rows in another order too.
        for patience in [0, 16] {
            engine.form = Form { patience, ..Form::default() };
            assert!(expected.agrees(&read_noting(&mut engine, &TEXT)), "the state waits for {patience} rows");
        }
        engine.form = Form::default();
        // Another token before a row changes it.
        let mut other = TEXT;
        other[0] = 12;
        assert!(!expected.agrees(&read_noting(&mut engine, &other)));
        drop(engine);

        // With the default options the blocks share a scratch.
        let mut engine = self::engine(&device, &small, Options::default());
        println!("{:?}, {:?}", engine.experts().mechanism(), engine.experts().reason());
        assert!(read(&mut engine, &TEXT) == missing.rows, "blocks that share a scratch differ");
        for (name, form) in [
            ("shared scratch", Form::default()),
            ("early", Form { early: true, ..Form::default() }),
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
        if spins {
            a_lost_pass_runs_again(&device, &small);
        }
        a_replay_leaves_the_steps_as_they_are(&device, &small, &resident.rows.hidden);
    }

    /// Block `LOST_AT` looks only once for each expert that it misses. The blocks after it
    /// and the recurrent state must not keep what the lost pass left, also when
    /// rows of earlier tokens wait on the tape. The second run misses fewer experts,
    /// so only without chained passes are the bits the same.
    fn a_lost_pass_runs_again(device: &Device, small: &Small) {
        let options = Options { chaining: Chaining::Never, scratches: BLOCKS, ..Options::default() };
        let first = read_noting(&mut engine(device, small, options.clone()), &TEXT);
        let mut engine = engine(device, small, Options { loses_at: Some(LOST_AT), ..options });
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
        let held = device.allocated() - weights - store - extent_bytes();
        println!("The buffers hold {held} bytes, and the plan {planned}");
        assert!(held <= planned && held * 20 >= planned * 19, "{held} bytes are not within 5% below {planned}");
    }

    /// 12 dispatches for a recurrent block, 15 for one with attention, and 12 around them.
    /// One or two of a block's are empty, because the route chooses its form of the passes.
    fn a_step_has_few_dispatches(engine: &mut Engine) {
        engine.form = Form::default();
        let mut session = engine.session().unwrap();
        let stepped = engine.step(&mut session, TEXT[0]).unwrap();
        if engine.experts().mechanism() == Mechanism::Spin {
            assert_eq!(stepped.times.iter().map(|times| times.dispatches).collect::<Vec<_>>(), [3 * 12 + 15 + 12]);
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
        let whole = Replay { waits: true, passes: true, rest: true };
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
            assert_eq!(count(whole), (63, true));
            assert_eq!(count(Replay { waits: false, ..whole }), (63, false));
            assert_eq!(count(Replay { passes: false, ..whole }), (63 - 3 * BLOCKS, true));
            assert_eq!(count(Replay { rest: false, ..whole }), (3 * BLOCKS, true));
        }
    }

    fn an_unknown_token_leaves_the_session_as_it_was(engine: &mut Engine) {
        let mut session = engine.session().unwrap();
        assert!(engine.step(&mut session, VOCABULARY).is_err());
        assert_eq!(session.tokens(), 0);
        engine.step(&mut session, TEXT[0]).unwrap();
    }
}
