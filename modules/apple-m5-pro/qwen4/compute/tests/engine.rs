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
    used.enumerate()
        .filter_map(|(token, used)| {
            (used.iter().filter(|&&one| seen.insert(one)).count() > 0).then_some(token)
        })
        .collect()
}

/// The model is of use only if its rows neither vanish nor grow, and if its
/// tokens and its experts differ.
#[test]
fn the_small_model_has_rows_of_a_usual_size() {
    let small = Small::new(&TEXT);
    let reference = small.reference();
    assert_eq!(
        (reference.blocks(), reference.vocabulary()),
        (BLOCKS, VOCABULARY as usize)
    );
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
    use expected::{blocks_agree, Expected, Found};
    use lwie_qwen4_metal::dense::Layout;
    use lwie_qwen4_metal::dense_product::Choice;
    use lwie_qwen4_metal::engine::{
        state_bytes, Engine, Form, Part, Plain, Replay, Session, Settings,
    };
    use lwie_qwen4_metal::expert_step::{Mechanism, Options};
    use lwie_qwen4_metal::expert_store::{STAGED, STAGE_BYTES};
    use lwie_qwen4_metal::memory::{extent_bytes, Parts, EXPERT_BYTES};
    use lwie_qwen4_metal::metal::{Device, Played};
    use lwie_qwen4_metal::order::{changes, Order};
    use lwie_qwen4_metal::output::best_of;
    use lwie_qwen4_metal::stream_mix::{Half, Norm, StreamMixes};
    use small::{form, CAPTURES, SLOTS};

    const WIDTH: usize = 2048;
    /// What the choice of blocks holds before a text is long: 520 places of 16 bits for
    /// each of 512 rows of a prompt. From its part of the plan.
    const CHOICE_LISTS: u64 = 532_480;

    fn engine(device: &Device, small: &Small, experts: Options) -> Engine {
        small::engine(
            device,
            small,
            Settings {
                experts,
                ..Settings::default()
            },
        )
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
        /// The scores that they come from.
        routed: Vec<Vec<f32>>,
    }

    fn read(engine: &mut Engine, text: &[u32]) -> Rows {
        let Read { rows, repeated, .. } = read_noting(engine, text);
        assert_eq!(repeated, Vec::<usize>::new());
        rows
    }

    fn read_noting(engine: &mut Engine, text: &[u32]) -> Read {
        let mut experts = vec![
            Vec::new();
            if engine.experts().scratches() >= BLOCKS {
                BLOCKS
            } else {
                0
            }
        ];
        let mut routed = vec![Vec::new(); experts.len()];
        let mut repeated = Vec::new();
        let mut session = engine.session().unwrap();
        let mut rows = Rows {
            captures: vec![Vec::new(); CAPTURES.len()],
            ..Rows::default()
        };
        for (position, &token) in text.iter().enumerate() {
            let stepped = engine.step(&mut session, token).unwrap();
            if stepped.repeated {
                repeated.push(position);
            }
            let scores = engine.scores();
            assert_eq!(
                stepped.best,
                best_of(&scores, None, 20),
                "position {position}"
            );
            for (block, all) in rows.captures.iter_mut().enumerate() {
                let first = (Session::place(position as u32) * CAPTURES.len() + block) * WIDTH;
                // SAFETY: the step has ended.
                all.extend(unsafe { session.captures().read::<f32>(first, WIDTH) });
            }
            for (block, (all, scores)) in experts.iter_mut().zip(&mut routed).enumerate() {
                // SAFETY: the step has ended, and each block has a scratch of its own.
                all.extend(unsafe { engine.experts().routes(block, 1) }.0);
                // SAFETY: as above.
                scores.extend(unsafe { engine.experts().scores(block, 1) });
            }
            rows.hidden.extend(engine.hidden());
            rows.scores.extend(scores);
        }
        assert_eq!(session.tokens() as usize, text.len());
        engine.settle(&mut session).unwrap();
        rows.state = (0..3).flat_map(|index| session.state(index)).collect();
        Read {
            rows,
            repeated,
            experts,
            routed,
        }
    }

    /// One test, because the model takes a while to write.
    #[test]
    fn plain_steps_give_the_rows_of_the_reference_in_every_form() {
        let small = Small::new(&TEXT);
        let expected = Expected::new(small.reference(), &TEXT, &CAPTURES);
        let agrees = |read: &Read| {
            let Rows {
                captures,
                hidden,
                scores,
                ..
            } = &read.rows;
            expected.agrees(Found {
                experts: &read.experts,
                routed: &read.routed,
                captures,
                hidden,
                scores,
            })
        };
        let device = Device::open().unwrap();
        the_plan_has_room_for_the_buffers(&device, &small);
        let mut engine = engine(
            &device,
            &small,
            Options {
                scratches: BLOCKS,
                ..Options::default()
            },
        );
        let missing = read_noting(&mut engine, &TEXT);
        assert!(agrees(&missing));
        let reads = engine.counters().read;
        assert!(reads > 0);
        let resident = read_noting(&mut engine, &TEXT);
        assert!(
            resident.rows == missing.rows,
            "experts in memory give other bits than missing ones"
        );
        assert_eq!(engine.counters().read, reads);
        // The tape sums the state's rows in another order, so the last bits differ.
        for patience in [0, 16] {
            engine.form = Form { patience, ..form() };
            assert!(
                agrees(&read_noting(&mut engine, &TEXT)),
                "the state waits for {patience} rows"
            );
        }
        engine.form = form();
        // Another token before a row changes it.
        let mut other = TEXT;
        other[0] = 12;
        assert!(!agrees(&read_noting(&mut engine, &other)));
        a_plain_row_changes_no_bit(&mut engine, &agrees);
        each_block_alone_agrees(&mut engine, &small);
        drop(engine);

        // With the default options the blocks share a scratch.
        let mut engine = self::engine(&device, &small, Options::default());
        println!(
            "{:?}, {:?}",
            engine.experts().mechanism(),
            engine.experts().reason()
        );
        assert!(
            read(&mut engine, &TEXT) == missing.rows,
            "blocks that share a scratch differ"
        );
        for (name, form) in [
            ("shared scratch", form()),
            (
                "one command",
                Form {
                    early: false,
                    ..form()
                },
            ),
            (
                "parts apart",
                Form {
                    apart: true,
                    ..form()
                },
            ),
            (
                "host step",
                Form {
                    host_step: true,
                    ..form()
                },
            ),
        ] {
            engine.form = form;
            assert!(read(&mut engine, &TEXT) == resident.rows, "{name} differs");
        }
        skipping_tokens_changes_no_choice(&mut engine);

        a_step_has_few_dispatches(&mut engine);
        parts_name_each_command(&mut engine);
        an_unknown_token_leaves_the_session_as_it_was(&mut engine);
        // Only a kernel that waits can lose a pass.
        let spins = engine.experts().mechanism() == Mechanism::Spin;
        drop(engine);
        if spins {
            a_lost_pass_runs_again(&device, &small, &missing);
        }
        a_replay_leaves_the_steps_as_they_are(&device, &small, &resident.rows.hidden);
    }

    /// The head can leave out the exact scores of tokens that cannot be among the best.
    fn skipping_tokens_changes_no_choice(engine: &mut Engine) {
        let [every, reachable] = [form(), Form::default()].map(|form| {
            engine.form = form;
            let mut session = engine.session().unwrap();
            TEXT.map(|token| engine.step(&mut session, token).unwrap().best)
        });
        assert_eq!(every, reachable);
        engine.form = form();
    }

    /// The text in passes of several sizes. Last on its engine, which goes on to copy
    /// its streams.
    fn each_block_alone_agrees(engine: &mut Engine, small: &Small) {
        engine.trace().unwrap();
        let reference = small.reference();
        for width in [1, 2, 4, 8, TEXT.len()] {
            let mut session = engine.session().unwrap();
            let (mut streams, mut experts, mut hidden) = (
                vec![Vec::new(); BLOCKS + 1],
                vec![Vec::new(); BLOCKS],
                Vec::new(),
            );
            for tokens in TEXT.chunks(width) {
                let parents: Vec<_> = (0..tokens.len()).map(|row| row.checked_sub(1)).collect();
                engine.verify(&mut session, tokens, &parents).unwrap();
                for row in 0..tokens.len() {
                    streams
                        .iter_mut()
                        .enumerate()
                        .for_each(|(blocks, all)| all.extend(engine.streams_at(blocks, row)));
                    hidden.extend(engine.hidden_after(row));
                }
                // SAFETY: the pass has ended, and each block has a scratch of its own.
                experts.iter_mut().enumerate().for_each(|(block, all)| {
                    all.extend(unsafe { engine.experts().routes(block, tokens.len()) }.0)
                });
                let mut command = engine.device().command().unwrap();
                // SAFETY: the command ends here, before another pass.
                unsafe {
                    engine
                        .keep(
                            &mut command,
                            &mut session,
                            &(0..tokens.len()).collect::<Vec<_>>(),
                        )
                        .unwrap()
                };
                command.commit().wait().unwrap();
            }
            println!("Passes of {width} rows");
            assert!(
                blocks_agree(&reference, &TEXT, &streams, &experts, &hidden),
                "passes of {width} rows"
            );
        }
    }

    /// Block `LOST_AT` looks only once for each expert that it misses. The blocks after it
    /// and the recurrent state must not keep what the lost pass left, also when
    /// rows of earlier tokens wait on the tape.
    fn a_lost_pass_runs_again(device: &Device, small: &Small, first: &Read) {
        let mut engine = engine(
            device,
            small,
            Options {
                loses_at: Some(LOST_AT),
                ..Options::default()
            },
        );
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
        let planned = state_bytes(3)
            + CHOICE_LISTS
            + Parts::planned(0).head * u64::from(VOCABULARY) / 248_320;
        let held = device.buffers() - weights - store - extent_bytes();
        println!("The buffers hold {held} bytes, and the plan {planned}");
        // Metal rounds them up to pages and also counts the kernels. The plan has these
        // bytes in the part of the process.
        println!(
            "Metal allocates {} bytes more",
            device.allocated() - device.buffers()
        );
        // Without the matrix units the attention needs 1,056,768 bytes less.
        assert!(
            held <= planned && held * 10 >= planned * 9,
            "{held} bytes are not within 10% below {planned}"
        );
    }

    /// The mixes that norm first can add the outputs of a block. Their kernels round in
    /// another way than the others, so they are compared with each other.
    fn a_plain_row_changes_no_bit(engine: &mut Engine, agrees: &impl Fn(&Read) -> bool) {
        let before = |rounded| {
            let choose = |half: Half, _, _| Choice {
                rounded: rounded && half == Half::Up,
                ..half.in_registers()
            };
            StreamMixes::with(engine.device(), choose, |_| Norm::Before).unwrap()
        };
        let mixes = [before(false), before(true)];
        let usual = engine.replace_mixes(mixes);
        let [none, mixers, all] = [Plain::None, Plain::Mixers, Plain::All].map(|plain| {
            engine.form = Form { plain, ..form() };
            read_noting(engine, &TEXT)
        });
        // The same for a pass of eight rows.
        let chain: Vec<_> = (0..8).map(|row: usize| row.checked_sub(1)).collect();
        let [apart, joined, whole] = [Plain::None, Plain::Mixers, Plain::All].map(|plain| {
            engine.form = Form {
                plain,
                ..Form::default()
            };
            let mut session = engine.session().unwrap();
            engine.verify(&mut session, &TEXT[..8], &chain).unwrap();
            (0..8)
                .map(|row| engine.hidden_after(row))
                .collect::<Vec<_>>()
        });
        engine.replace_mixes(usual);
        for (name, rows) in [("mixers", &joined), ("all", &whole)] {
            let largest = apart
                .iter()
                .flatten()
                .zip(rows.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                *rows == apart,
                "plain rows of {name} change a pass of eight rows by up to {largest:e}"
            );
        }
        assert!(agrees(&none));
        assert!(
            mixers.rows == none.rows && all.rows == none.rows,
            "a plain row changes the result"
        );
    }

    /// 12 dispatches for a recurrent block, 15 for one with attention, and 16 around them.
    /// One or two of a block's are empty, because the route chooses the form of its passes.
    fn a_step_has_few_dispatches(engine: &mut Engine) {
        engine.form = form();
        let mut session = engine.session().unwrap();
        let stepped = engine.step(&mut session, TEXT[0]).unwrap();
        if engine.experts().mechanism() == Mechanism::Spin {
            assert_eq!(stepped.times.len(), 2);
            assert_eq!(
                stepped
                    .times
                    .iter()
                    .map(|times| times.dispatches)
                    .sum::<usize>(),
                3 * 12 + 15 + 16
            );
        }
    }

    fn parts_name_each_command(engine: &mut Engine) {
        engine.form = Form {
            apart: true,
            ..form()
        };
        let mut session = engine.session().unwrap();
        let stepped = engine.step(&mut session, TEXT[0]).unwrap();
        let count = |part| stepped.parts.iter().filter(|&&own| own == part).count();
        assert_eq!(
            (
                count(Part::Mixes),
                count(Part::Experts),
                count(Part::Recurrent)
            ),
            (18, 4, 3)
        );
        if engine.experts().mechanism() == Mechanism::Spin {
            assert_eq!(stepped.times.len(), stepped.parts.len());
        }
    }

    /// Its own outputs are of no use, so this only holds it to its dispatches.
    fn a_replay_leaves_the_steps_as_they_are(device: &Device, small: &Small, hidden: &[f32]) {
        let options = Options {
            scratches: 2 * BLOCKS,
            ..Options::default()
        };
        let mut engine = engine(device, small, options);
        read(&mut engine, &TEXT);
        let (mut session, mut spare) = (engine.session().unwrap(), engine.session().unwrap());
        let whole = Replay::WHOLE;
        let played = |order| Replay {
            played: Played {
                order,
                ..whole.played
            },
            ..whole
        };
        let passes = 3 * BLOCKS;
        let rest = 3 * 12 + 15 + 16 - 3 * BLOCKS;
        for (position, &token) in TEXT.iter().enumerate() {
            let stepped = engine.step(&mut session, token).unwrap();
            assert!(
                engine.hidden() == hidden[position * WIDTH..][..WIDTH],
                "position {position} differs after a replay"
            );
            if stepped.reads > 0 {
                continue;
            }
            let mut count = |replay| {
                let (times, ran) = engine.replay(&session, &mut spare, replay).unwrap();
                assert_eq!(times.dispatches, ran.len());
                (times.dispatches, times.barriers, changes(&ran))
            };
            let (dispatches, barriers, changed) = count(whole);
            assert_eq!(dispatches, rest + passes);
            let free = count(Replay {
                waits: false,
                ..whole
            });
            assert_eq!((free.0, free.1), (rest + passes, 0));
            assert_eq!(
                count(Replay {
                    passes: false,
                    ..whole
                })
                .0,
                rest
            );
            assert_eq!(
                count(Replay {
                    rest: false,
                    ..whole
                })
                .0,
                passes
            );

            // The same groups with the same barriers in another order.
            let [by_kernel, in_blocks] =
                [Order::ByKernel, Order::InBlocks].map(|order| count(played(order)));
            assert_eq!(
                [(by_kernel.0, by_kernel.1), (in_blocks.0, in_blocks.1)],
                [(dispatches, barriers); 2]
            );
            assert!(
                by_kernel.2 < in_blocks.2 && in_blocks.2 <= changed,
                "{} and {} of {changed} changes",
                by_kernel.2,
                in_blocks.2
            );
            let together = count(played(Order::Together(1)));
            assert_eq!((together.0, together.1), (dispatches, barriers));
            let apart = Replay {
                played: Played {
                    apart: true,
                    ..whole.played
                },
                ..whole
            };
            assert_eq!(count(apart), (dispatches, dispatches - 1, changed));
        }

        // A pass of four rows, before its rows are kept.
        let mut verify = |engine: &mut Engine, session: &mut Session, replays: &[Order]| {
            let stepped = engine
                .verify(session, &TEXT[..4], &[None, Some(0), Some(1), Some(1)])
                .unwrap();
            let rows: Vec<_> = (0..4).map(|row| engine.hidden_after(row)).collect();
            let counts: Vec<_> = replays
                .iter()
                .map(|&order| {
                    assert_eq!(stepped.reads, 0, "the pass before read its experts");
                    let (times, ran) = engine.replay(session, &mut spare, played(order)).unwrap();
                    (times.dispatches, times.barriers, ran.len())
                })
                .collect();
            let mut command = engine.device().command().unwrap();
            // SAFETY: the command ends here, before another pass.
            unsafe { engine.keep(&mut command, session, &[]).unwrap() };
            command.commit().wait().unwrap();
            (stepped.best, rows, counts)
        };
        // The first passes read the experts and bring the state up to date.
        for _ in 0..2 {
            verify(&mut engine, &mut session, &[]);
        }
        let (best, rows, counts) = verify(
            &mut engine,
            &mut session,
            &[Order::AsRun, Order::ByKernel, Order::InBlocks],
        );
        assert!(counts.iter().all(|one| *one == counts[0]), "{counts:?}");
        let again = verify(&mut engine, &mut session, &[]);
        assert!(
            (best, rows) == (again.0, again.1),
            "a replay changes a pass of four rows"
        );
    }

    /// Kernels that leave out code which a pass does not run, compiled beside the usual ones.
    fn an_unknown_token_leaves_the_session_as_it_was(engine: &mut Engine) {
        let mut session = engine.session().unwrap();
        assert!(engine.step(&mut session, VOCABULARY).is_err());
        assert_eq!(session.tokens(), 0);
        engine.step(&mut session, TEXT[0]).unwrap();
    }
}
