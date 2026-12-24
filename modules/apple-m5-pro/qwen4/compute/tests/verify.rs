//! Passes of several rows on the small made model.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "fixtures/expected.rs"]
mod expected;
#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::attention::ATTENDED;
use lwie_qwen4_metal::engine::Tree;
use lwie_qwen4_metal::ngram::store::{Window, END_TOKEN};

/// Two branches from the first row, one of them with a branch of its own, and a
/// second row after the text.
const PARENTS: [Option<usize>; 9] = [None, Some(0), Some(0), Some(1), Some(2), Some(2), None, Some(6), Some(4)];
const TOKENS: [u32; 9] = [7, 90, 11, 4095, 5, 0, 2048, 11, 7];

#[test]
fn a_tree_has_the_positions_and_windows_of_its_paths() {
    let text = [11, END_TOKEN, 5];
    let last = text.into_iter().fold(Window::START, Window::then);
    let tree = Tree::new(3, last, &TOKENS, &PARENTS).unwrap();
    for row in 0..TOKENS.len() {
        let path = tree.attended.path(row);
        assert_eq!(tree.attended.position(row) as usize, 2 + path.len());
        assert_eq!(tree.windows[row], path.iter().fold(last, |window, &row| window.then(TOKENS[row])), "row {row}");
    }
    assert_eq!(tree.attended.path(8), [0, 2, 4, 8]);
}

#[test]
fn only_a_path_from_the_text_on_can_be_kept() {
    let tree = Tree::new(3, Window::START, &TOKENS, &PARENTS).unwrap();
    assert_eq!(tree.end(&[]).unwrap(), None);
    assert_eq!(tree.end(&[0]).unwrap(), Some(0));
    assert_eq!(tree.end(&[0, 2, 4, 8]).unwrap(), Some(8));
    assert_eq!(tree.end(&[6, 7]).unwrap(), Some(7));
    for wrong in [&[2][..], &[0, 3], &[2, 0], &[0, 0], &[0, 9], &[0, 6]] {
        assert!(tree.end(wrong).is_err(), "{wrong:?}");
    }
}

#[test]
fn a_pass_without_a_place_for_its_rows_is_refused() {
    let new = |committed, parents: &[Option<usize>]| Tree::new(committed, Window::START, &vec![5; parents.len()], parents);
    assert!(new(0, &[]).is_err());
    assert!(new(0, &[None; 17]).is_err());
    assert!(new(0, &[Some(0)]).is_err());
    assert!(new(0, &[None, Some(2), Some(0)]).is_err());
    assert!(Tree::new(0, Window::START, &[5, 5], &[None]).is_err());
    // The length of the longest path counts, not the number of rows.
    assert!(new(ATTENDED - 2, &[None, Some(0), Some(0), Some(0)]).is_ok());
    assert!(new(ATTENDED - 2, &[None, Some(0), Some(1)]).is_err());
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::expected::{Expected, Found};
    use super::small::{engine, Small, BLOCKS, CAPTURES, VOCABULARY};
    use super::{PARENTS, TOKENS};
    use lwie_qwen4_metal::check::difference;
    use lwie_qwen4_metal::engine::{Engine, Form, Rounded, Session, Settings};
    use lwie_qwen4_metal::expert_step::{Mechanism, Options};
    use lwie_qwen4_metal::recurrent::ROWS;
    use lwie_qwen4_metal::decode::{from_bf16, to_bf16};
    use lwie_qwen4_metal::metal::{Device, HARDWARE};
    use lwie_qwen4_metal::output::best_of;

    const TEXT: [u32; 6] = [11, 4095, 11, 4095, 7, 90];
    const WIDTH: usize = 2048;
    /// The products of several rows round their rows to BF16 too. Noise of that size on
    /// every product of the reference gives errors of 1.2e-2 to 1.9e-2 in the head's rows.
    const LIMIT: f64 = 3e-2;
    /// The most tokens of a text that may have a swap of two experts with almost the
    /// same score. Kernels that round move the scores.
    const SWAPS: usize = 3;

    struct Bench {
        device: Device,
        engine: Engine,
    }

    /// What the model says after one token.
    #[derive(PartialEq)]
    struct Row {
        captures: Vec<f32>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
        /// For each block. Empty if the blocks share a scratch.
        experts: Vec<Vec<u32>>,
    }

    impl Row {
        /// Where two rows differ, and by how much, from the first captured block to the head.
        fn apart(&self, other: &Self) -> String {
            let blocks = self.captures.chunks(WIDTH).zip(other.captures.chunks(WIDTH));
            let parts = blocks.chain([(&self.hidden[..], &other.hidden[..]), (&self.scores[..], &other.scores[..])]);
            parts.map(|(one, other)| format!("{:.1e}", difference(one, other).mean)).collect::<Vec<_>>().join(" ")
        }
    }

    /// The rows of a text, one after another.
    struct Rows {
        captures: Vec<Vec<f32>>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
        experts: Vec<Vec<u32>>,
    }

    impl Rows {
        fn new() -> Self {
            Self { captures: vec![Vec::new(); CAPTURES.len()], hidden: Vec::new(), scores: Vec::new(), experts: vec![Vec::new(); BLOCKS] }
        }

        fn push(&mut self, row: &Row) {
            self.captures.iter_mut().zip(row.captures.chunks(WIDTH)).for_each(|(all, one)| all.extend(one));
            self.hidden.extend(&row.hidden);
            self.scores.extend(&row.scores);
            self.experts.iter_mut().zip(&row.experts).for_each(|(all, one)| all.extend(one));
        }

        fn agree(&self, expected: &Expected<'_>) -> bool {
            let Self { captures, hidden, scores, experts } = self;
            expected.agrees(Found { experts, captures, hidden, scores }, SWAPS)
        }
    }

    /// What a text leaves behind, once its state is written.
    #[derive(PartialEq)]
    struct Left {
        state: Vec<f32>,
        keys: Vec<f32>,
        values: Vec<f32>,
        block_keys: Vec<f32>,
    }

    impl Bench {
        /// The model's answer in a row of the last pass, which captured it at `place`.
        fn row(&self, session: &Session, row: usize, place: usize) -> Row {
            let width = CAPTURES.len() * WIDTH;
            let experts = self.engine.experts();
            Row {
                experts: (0..if experts.scratches() >= BLOCKS { BLOCKS } else { 0 }).map(|block| {
                    // SAFETY: the pass has ended, and each block has a scratch of its own.
                    let all = unsafe { experts.routes(block, row + 1) }.0;
                    all[all.len() / (row + 1) * row..].to_vec()
                }).collect(),
                // SAFETY: the pass has ended.
                captures: unsafe { session.captures().read(place * width, width) },
                hidden: self.engine.hidden_after(row),
                scores: self.engine.scores_after(row),
            }
        }

        fn steps(&mut self, session: &mut Session, tokens: &[u32]) -> Option<Row> {
            let mut last = None;
            for &token in tokens {
                let place = Session::place(session.tokens());
                self.engine.step(session, token).unwrap();
                last = Some(self.row(session, 0, place));
            }
            last
        }

        fn verify(&mut self, session: &mut Session, tokens: &[u32], parents: &[Option<usize>]) -> Vec<Row> {
            let stepped = self.engine.verify(session, tokens, parents).unwrap();
            // A device may run an overlapping dispatch before those that it reads from.
            let Form { early_mix, early_state, .. } = self.engine.form;
            assert!(!stepped.repeated || early_mix || early_state);
            assert_eq!(stepped.best.len(), tokens.len());
            stepped.best.iter().enumerate().map(|(row, best)| {
                let found = self.row(session, row, row);
                assert_eq!(*best, best_of(&found.scores, None, 20), "row {row}");
                found
            }).collect()
        }

        fn keep(&self, session: &mut Session, kept: &[usize]) {
            let mut command = self.device.command().unwrap();
            // SAFETY: the command ends here, before another pass.
            unsafe { self.engine.keep(&mut command, session, kept).unwrap() };
            command.commit().wait().unwrap();
        }

        fn left(&self, session: &mut Session) -> Left {
            self.engine.settle(session).unwrap();
            let stored = session.stored(0).unwrap();
            Left {
                state: (0..3).flat_map(|index| session.state(index)).collect(),
                keys: stored.keys, values: stored.values, block_keys: stored.block_keys,
            }
        }

        fn after(&mut self, tokens: &[u32]) -> (Session, Option<Row>) {
            let mut session = self.engine.session().unwrap();
            let last = self.steps(&mut session, tokens);
            (session, last)
        }
    }

    fn path(row: usize) -> Vec<usize> {
        let mut path: Vec<_> = std::iter::successors(Some(row), |&row| PARENTS[row]).collect();
        path.reverse();
        path
    }

    /// One test, because the model takes a while to write.
    #[test]
    fn passes_of_several_rows_give_what_plain_steps_give() {
        // The n-gram rows of tokens that follow each other only here are zeros,
        // except those of the longest path.
        let text: Vec<u32> = TEXT.into_iter().chain(path(8).into_iter().map(|row| TOKENS[row])).chain(TEXT).collect();
        let small = Small::new(&text);
        let device = Device::open().unwrap();
        let mut bench = Bench { engine: engine(&device, &small, apart(Options::default())), device };

        let expected = |text: &[u32]| {
            let mut expected = Expected::new(small.reference(), text, &CAPTURES);
            expected.limit = LIMIT;
            expected
        };
        let whole = expected(&text);
        chains(&mut bench, &whole, &text, &(1..=16).collect::<Vec<_>>());
        let texts: Vec<Vec<u32>> = (0..TOKENS.len()).map(|row| {
            TEXT.into_iter().chain(path(row).into_iter().map(|row| TOKENS[row])).chain(TEXT).collect()
        }).collect();
        let expected: Vec<_> = texts.iter().map(|text| expected(text)).collect();
        for form in [Form::default(), Form { early: false, ..Form::default() },
                     Form { early: true, blocks: 1, ..Form::default() }, Form { patience: 0, ..Form::default() },
                     Form { host_step: true, ..Form::default() }, Form { apart: true, ..Form::default() }] {
            bench.engine.form = form;
            for (row, expected) in expected.iter().enumerate() {
                println!("{form:?}, the path of row {row}");
                assert!(read_with_a_tree(&mut bench, row, row).agree(expected));
            }
            // Another path does not pass for this one.
            assert!(!read_with_a_tree(&mut bench, 1, 2).agree(&expected[1]));
        }
        bench.engine.form = Form::default();
        a_pass_of_one_row_is_a_plain_step(&mut bench);
        a_pass_that_keeps_nothing_leaves_no_trace(&mut bench);
        wrong_calls_are_refused(&mut bench);
        a_lost_pass_leaves_no_trace(&mut bench, &small);
        blocks_can_share_a_scratch(&mut bench, &small);

        bench.engine.form.early_mix = true;
        assert!(bench.engine.verify(&mut bench.engine.session().unwrap(), &[5, 7], &[None, None]).is_err(), "no kernels that overlap");
        bench.engine = engine(&bench.device, &small, Settings { overlap: true, ..Settings::default() });
        dispatches_that_overlap_give_the_same_rows(&mut bench);

        bench.engine = engine(&bench.device, &small, Settings::default());
        bench.engine.form.rounded = Rounded::from(2);
        assert!(bench.engine.verify(&mut bench.engine.session().unwrap(), &[5, 7], &[None, None]).is_err(), "no kernels for BF16");
        bench.engine = engine(&bench.device, &small, Settings { rounded: true, ..apart(Options::default()) });
        rows_in_bf16_change_no_bit_from_eight_rows_on(&mut bench);
        // Smaller passes have products in registers, which round nothing by themselves.
        bench.engine.form.rounded = Rounded::from(1);
        chains(&mut bench, &whole, &text, &[1, 2, 4]);
        bench.engine.form = Form::default();

        // Without the matrix units, the rows beside a path do not change a bit of it.
        bench.engine = engine(&bench.device, &small, Settings { registers: true, ..apart(Options::default()) });
        // Without the write, more kept rows would wait after the longer passes.
        bench.engine.form.patience = 0;
        longer_chains_begin_alike(&mut bench, &text);
        trees_equal_their_paths(&mut bench);
    }

    /// Each block keeps its routes, so that the test can read them.
    fn apart(experts: Options) -> Settings {
        Settings { experts: Options { scratches: BLOCKS, ..experts }, ..Settings::default() }
    }

    fn chain(rows: usize) -> Vec<Option<usize>> {
        (0..rows).map(|row| row.checked_sub(1)).collect()
    }

    fn chains(bench: &mut Bench, expected: &Expected<'_>, text: &[u32], sizes: &[usize]) {
        for &rows in sizes {
            let mut session = bench.engine.session().unwrap();
            let mut read = Rows::new();
            for tokens in text.chunks(rows) {
                bench.verify(&mut session, tokens, &chain(tokens.len())).iter().for_each(|row| read.push(row));
                bench.keep(&mut session, &(0..tokens.len()).collect::<Vec<_>>());
            }
            println!("Chains of {rows}");
            assert!(read.agree(expected));
        }
    }

    /// The text of the path to a row, which a tree checks, with the plain steps and the
    /// pass of two rows around it. `last` is the row that the tree gives for the end of the path.
    fn read_with_a_tree(bench: &mut Bench, row: usize, last: usize) -> Rows {
        let kept = path(row);
        let mut session = bench.engine.session().unwrap();
        let mut read = Rows::new();
        TEXT.iter().for_each(|&token| read.push(&bench.steps(&mut session, &[token]).unwrap()));
        let tree = bench.verify(&mut session, &TOKENS, &PARENTS);
        kept.iter().for_each(|&at| read.push(&tree[if at == row { last } else { at }]));
        bench.keep(&mut session, &kept);
        assert_eq!(session.tokens() as usize, TEXT.len() + kept.len());
        // The passes after a commit go on from the kept path, plain or not.
        bench.verify(&mut session, &TEXT[..2], &[None, Some(0)]).iter().for_each(|row| read.push(row));
        bench.keep(&mut session, &[0, 1]);
        TEXT[2..].iter().for_each(|&token| read.push(&bench.steps(&mut session, &[token]).unwrap()));
        read
    }

    fn longer_chains_begin_alike(bench: &mut Bench, text: &[u32]) {
        let mut first = |rows: usize| {
            let (mut session, _) = bench.after(&TEXT);
            bench.verify(&mut session, &text[..rows], &chain(rows))
        };
        let longest = first(16);
        // The first of these passes read experts, and the second finds them in memory.
        let mut different = Vec::new();
        for rows in (1..=16).rev() {
            for (row, found) in first(rows).iter().enumerate().filter(|(row, found)| **found != longest[*row]) {
                different.push(format!("row {row} of a chain of {rows}, {}", found.apart(&longest[row])));
            }
        }
        assert!(different.is_empty(), "{different:#?}");
    }

    /// The rows of a path come first in the tree, because the recurrent step adds the rows
    /// before an output in an order that follows their places. The path alone goes through
    /// one pass too: plain steps group the rows in another way, which changes the last bits.
    fn trees_equal_their_paths(bench: &mut Bench) {
        let mut different = Vec::new();
        for row in 0..TOKENS.len() {
            let kept = path(row);
            let order: Vec<_> = kept.iter().copied().chain((0..TOKENS.len()).filter(|row| !kept.contains(row))).collect();
            let tokens: Vec<_> = order.iter().map(|&row| TOKENS[row]).collect();
            let parents: Vec<_> = order.iter().map(|&row| PARENTS[row].map(|parent| {
                order.iter().position(|&row| row == parent).unwrap()
            })).collect();
            let ends = [kept.len(), tokens.len()].map(|rows| {
                let (mut session, _) = bench.after(&TEXT);
                let mut read = bench.verify(&mut session, &tokens[..rows], &parents[..rows]);
                read.truncate(kept.len());
                bench.keep(&mut session, &(0..kept.len()).collect::<Vec<_>>());
                read.extend(bench.verify(&mut session, &TEXT[..2], &chain(2)));
                bench.keep(&mut session, &[0, 1]);
                read.extend(bench.steps(&mut session, &TEXT[2..]));
                (read, bench.left(&mut session))
            });
            let apart: Vec<_> = ends[0].0.iter().zip(&ends[1].0).map(|(alone, beside)| alone.apart(beside)).collect();
            if ends[0] != ends[1] {
                different.push(format!("the path of row {row}, {apart:?}"));
            }
        }
        assert!(different.is_empty(), "{different:#?}");
    }

    /// As with the default options, where a block's routes take the place of the last one's.
    fn blocks_can_share_a_scratch(bench: &mut Bench, small: &Small) {
        let (mut session, _) = bench.after(&TEXT);
        let apart = bench.verify(&mut session, &TOKENS, &PARENTS);
        bench.engine = engine(&bench.device, small, Settings::default());
        let (mut session, _) = bench.after(&TEXT);
        let shared = bench.verify(&mut session, &TOKENS, &PARENTS);
        for (row, (apart, shared)) in apart.iter().zip(&shared).enumerate() {
            assert!((&apart.captures, &apart.hidden, &apart.scores) == (&shared.captures, &shared.hidden, &shared.scores), "row {row}");
        }
    }

    /// Counts of the products before let the mixes and the recurrent steps start.
    fn dispatches_that_overlap_give_the_same_rows(bench: &mut Bench) {
        let mut run = |form: Form, rows: usize| {
            bench.engine.form = form;
            let (mut session, _) = bench.after(&TEXT);
            let chain: Vec<_> = (0..rows).map(|row| row.checked_sub(1)).collect();
            let tokens: Vec<_> = TOKENS.into_iter().cycle().take(rows).collect();
            let mut found = bench.verify(&mut session, &tokens, &chain);
            bench.keep(&mut session, &[0]);
            found.extend(bench.verify(&mut session, &TOKENS, &PARENTS));
            bench.keep(&mut session, &path(8));
            (found, bench.left(&mut session))
        };
        for patience in [0, ROWS] {
            let plain = Form { patience, ..Form::default() };
            for rows in [1, 2, 3, 4, 8, 16] {
                // The first run reads the experts.
                run(plain, rows);
                let (expected, left) = run(plain, rows);
                for (form, same) in [
                    (Form { early_state: true, ..plain }, true),
                    (Form { settle_beside: true, ..plain }, true),
                    (Form { early_inputs: true, ..plain }, true),
                    (Form { early_output: true, ..plain }, true),
                    (Form { early_route: true, ..plain }, true),
                    (Form { shared_beside: true, ..plain }, true),
                    (Form { joined_gate: true, ..plain }, true),
                    (Form { early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..plain }, true),
                    (Form { early_mix: true, ..plain }, false),
                    (Form { early_mix: true, early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..plain }, false),
                ] {
                    let (found, found_left) = run(form, rows);
                    if same {
                        assert!(found == expected && found_left == left, "{rows} rows, {form:?}");
                        continue;
                    }
                    // The early mixes add in another order. The median row leaves out
                    // the rows in which that swaps two experts of nearly the same score.
                    let mut errors: Vec<_> = expected.iter().zip(&found).map(|(expected, found)| {
                        difference(&expected.captures, &found.captures).mean.max(difference(&expected.scores, &found.scores).mean)
                    }).collect();
                    errors.sort_unstable_by(f64::total_cmp);
                    println!("{rows} rows, patience {patience}, early mixes: median {:.1e}, largest {:.1e}", errors[errors.len() / 2], errors[errors.len() - 1]);
                    assert!(errors[errors.len() / 2] <= LIMIT, "{rows} rows, {form:?}: {errors:?}");
                }
            }
        }
    }

    /// The products of such a pass are all in the matrix units, which round their rows.
    fn rows_in_bf16_change_no_bit_from_eight_rows_on(bench: &mut Bench) {
        if bench.device.name() != HARDWARE {
            return;
        }
        let mut run = |rounded| {
            bench.engine.form = Form { rounded, ..Form::default() };
            let (mut session, _) = bench.after(&TEXT);
            let chain: Vec<_> = (0..8).map(|row: usize| row.checked_sub(1)).collect();
            let mut rows = bench.verify(&mut session, &TOKENS[..8], &chain);
            bench.keep(&mut session, &[0, 1, 2]);
            rows.extend(bench.verify(&mut session, &TOKENS, &PARENTS));
            bench.keep(&mut session, &path(8));
            (rows, bench.left(&mut session))
        };
        let never = Rounded::NEVER;
        let (expected, left) = run(never);
        for rounded in [Rounded { mixed: 8, ..never }, Rounded { gated: 8, ..never }, Rounded { head: 8, ..never }, Rounded::from(8)] {
            let (found, found_left) = run(rounded);
            assert!(found_left == left, "{rounded:?}");
            for (row, (found, expected)) in found.iter().zip(&expected).enumerate() {
                assert!(found.captures == expected.captures && found.scores == expected.scores, "{rounded:?}, row {row}");
                // The row of the head comes back as it was stored.
                let stored = |value: &f32| if rounded.head == 8 { from_bf16(to_bf16(*value)) } else { *value };
                assert!(expected.hidden.iter().map(stored).eq(found.hidden.iter().copied()), "{rounded:?}, row {row}");
            }
        }
    }

    fn a_pass_of_one_row_is_a_plain_step(bench: &mut Bench) {
        let (mut plain, _) = bench.after(&TEXT);
        let mut session = bench.engine.session().unwrap();
        for token in TEXT {
            bench.verify(&mut session, &[token], &[None]);
            bench.keep(&mut session, &[0]);
        }
        let ends = [&mut plain, &mut session].map(|session| (bench.steps(session, &[5]), bench.left(session)));
        assert!(ends[0] == ends[1]);
    }

    fn a_pass_that_keeps_nothing_leaves_no_trace(bench: &mut Bench) {
        // The dropped pass can write the state, so both write it in every pass.
        bench.engine.form.patience = 0;
        let (mut plain, _) = bench.after(&TEXT);
        let (mut session, _) = bench.after(&TEXT[..3]);
        for token in &TEXT[3..] {
            bench.verify(&mut session, &TOKENS, &PARENTS);
            bench.keep(&mut session, &[]);
            bench.steps(&mut session, &[*token]);
        }
        let ends = [&mut plain, &mut session].map(|session| (bench.steps(session, &[5]), bench.left(session)));
        assert!(ends[0] == ends[1]);
        bench.engine.form = Form::default();
    }

    /// A pass whose expert comes too late runs twice. The first run can already have
    /// written the state with the kept rows that waited, and wrong rows everywhere else.
    fn a_lost_pass_leaves_no_trace(bench: &mut Bench, small: &Small) {
        if bench.engine.experts().mechanism() != Mechanism::Spin {
            println!("No pass can be lost here: {:?}", bench.engine.experts().reason());
            return;
        }
        // Both arms compute their results with the host between the blocks.
        bench.engine.form.host_step = true;
        for block in 0..BLOCKS {
            for patience in [0, ROWS] {
                // The store of a new engine is empty, so its passes miss experts.
                let mut losing = engine(&bench.device, small, apart(Options { loses_at: Some(block), ..Options::default() }));
                bench.engine.form.patience = patience;
                losing.form.patience = patience;
                let name = format!("block {block}, patience {patience}");

                let (mut plain, _) = bench.after(&TEXT);
                let (mut session, _) = bench.after(&TEXT);
                // A token before the losing pass that no state has yet, and one after it.
                for token in [TOKENS[0], TOKENS[1]] {
                    let place = Session::place(plain.tokens());
                    bench.engine.step(&mut plain, token).unwrap();
                    let expected = bench.row(&plain, 0, place);
                    let stepped = losing.step(&mut session, token).unwrap();
                    assert!(stepped.repeated || token != TOKENS[0], "{name}: the step has to be lost");
                    std::mem::swap(&mut bench.engine, &mut losing);
                    let found = bench.row(&session, 0, place);
                    std::mem::swap(&mut bench.engine, &mut losing);
                    assert!(expected == found, "{name}, a plain step");
                }

                let expected = bench.verify(&mut plain, &TOKENS, &PARENTS);
                let stepped = losing.verify(&mut session, &TOKENS, &PARENTS).unwrap();
                assert!(stepped.repeated, "{name}: the tree has to be lost");
                std::mem::swap(&mut bench.engine, &mut losing);
                for (row, expected) in expected.iter().enumerate() {
                    assert!(*expected == bench.row(&session, row, row), "{name}, row {row} of the tree");
                }
                std::mem::swap(&mut bench.engine, &mut losing);
                for session in [&mut plain, &mut session] {
                    bench.keep(session, &path(8));
                }
                let ends = [&mut plain, &mut session].map(|session| (bench.steps(session, &TEXT), bench.left(session)));
                assert!(ends[0] == ends[1], "{name}, after the tree");
            }
        }
        bench.engine.form = Form::default();
    }

    fn wrong_calls_are_refused(bench: &mut Bench) {
        let (mut session, _) = bench.after(&TEXT);
        let mut command = bench.device.command().unwrap();
        // SAFETY: a call that fails leaves nothing in the command.
        assert!(unsafe { bench.engine.keep(&mut command, &mut session, &[0]) }.is_err(), "no pass came before");
        assert!(bench.engine.verify(&mut session, &[5, VOCABULARY], &[None, Some(0)]).is_err());
        bench.verify(&mut session, &TOKENS, &PARENTS);
        assert!(bench.engine.step(&mut session, 5).is_err(), "the pass waits for its kept rows");
        // SAFETY: as above.
        assert!(unsafe { bench.engine.keep(&mut command, &mut session, &[0, 3]) }.is_err(), "not a path");
        bench.keep(&mut session, &[0, 1]);
        assert_eq!(session.tokens() as usize, TEXT.len() + 2);
        bench.steps(&mut session, &[5]);
    }
}
