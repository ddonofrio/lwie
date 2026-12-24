//! Passes of several rows on the small made model.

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
    use super::small::{engine, Small, BLOCKS, CAPTURES, VOCABULARY};
    use super::{PARENTS, TOKENS};
    use lwie_qwen4_metal::check::{difference, Report};
    use lwie_qwen4_metal::engine::{Engine, Form, Rounded, Session, Settings};
    use lwie_qwen4_metal::expert_step::{Mechanism, Options};
    use lwie_qwen4_metal::recurrent::ROWS;
    use lwie_qwen4_metal::decode::{from_bf16, to_bf16};
    use lwie_qwen4_metal::metal::{Device, HARDWARE};
    use lwie_qwen4_metal::output::best_of;

    const TEXT: [u32; 6] = [11, 4095, 11, 4095, 7, 90];
    const WIDTH: usize = 2048;
    /// Passes of other sizes use other kernels, which round to BF16 where one row
    /// does not.
    const LIMIT: f64 = 1e-2;

    struct Bench {
        device: Device,
        engine: Engine,
        /// How far a row may be from its plain step.
        limit: f64,
        /// The comparisons that failed. The test goes on after one, because the arm
        /// of equal bits tells a wrong kernel from one that only rounds.
        failed: Vec<String>,
    }

    /// What the model says after one token.
    #[derive(PartialEq)]
    struct Row {
        captures: Vec<f32>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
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
        fn judge(&mut self, report: &Report) {
            if !report.passed() {
                self.failed.push(format!("limit {:e}, {:?}\n{report}", self.limit, self.engine.form));
            }
        }

        /// The model's answer in a row of the last pass, which captured it at `place`.
        fn row(&self, session: &Session, row: usize, place: usize) -> Row {
            let width = CAPTURES.len() * WIDTH;
            Row {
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

    fn compare(report: &mut Report, limit: f64, name: &str, expected: &Row, found: &Row) {
        report.compare_rounded(format!("{name}, captures"), limit, &expected.captures, &found.captures);
        report.compare_rounded(format!("{name}, row of the head"), limit, &expected.hidden, &found.hidden);
        report.compare_rounded(format!("{name}, scores"), limit, &expected.scores, &found.scores);
    }

    fn compare_left(report: &mut Report, limit: f64, name: &str, expected: &Left, found: &Left) {
        for (part, expected, found) in [
            ("state", &expected.state, &found.state), ("keys", &expected.keys, &found.keys),
            ("values", &expected.values, &found.values), ("block keys", &expected.block_keys, &found.block_keys),
        ] {
            report.compare_rounded(format!("{name}, {part}"), limit, expected, found);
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
        let mut bench = Bench { engine: engine(&device, &small, Settings::default()), limit: LIMIT, failed: Vec::new(), device };

        chains(&mut bench, &text);
        for form in [Form::default(), Form { early: true, ..Form::default() },
                     Form { early: true, blocks: 1, ..Form::default() }, Form { patience: 0, ..Form::default() },
                     Form { host_step: true, ..Form::default() }, Form { apart: true, ..Form::default() }] {
            bench.engine.form = form;
            trees(&mut bench);
        }
        bench.engine.form = Form::default();
        a_pass_of_one_row_is_a_plain_step(&mut bench);
        a_pass_that_keeps_nothing_leaves_no_trace(&mut bench);
        wrong_calls_are_refused(&mut bench);
        a_lost_pass_leaves_no_trace(&mut bench, &small);

        bench.engine.form.early_mix = true;
        assert!(bench.engine.verify(&mut bench.engine.session().unwrap(), &[5, 7], &[None, None]).is_err(), "no kernels that overlap");
        bench.engine = engine(&bench.device, &small, Settings { overlap: true, ..Settings::default() });
        dispatches_that_overlap_give_the_same_rows(&mut bench);

        bench.engine = engine(&bench.device, &small, Settings::default());
        bench.engine.form.rounded = Rounded::from(2);
        assert!(bench.engine.verify(&mut bench.engine.session().unwrap(), &[5, 7], &[None, None]).is_err(), "no kernels for BF16");
        bench.engine = engine(&bench.device, &small, Settings { rounded: true, ..Settings::default() });
        rows_in_bf16_change_no_bit_from_eight_rows_on(&mut bench);
        rows_in_bf16_stay_near_in_small_passes(&mut bench);
        bench.engine.form = Form::default();

        // Without the matrix units, the size of a pass does not change a bit.
        bench.engine = engine(&bench.device, &small, Settings { registers: true, ..Settings::default() });
        bench.limit = 0.0;
        chains(&mut bench, &text);
        trees(&mut bench);
        assert!(bench.failed.is_empty(), "{}", bench.failed.join("\n"));
    }

    fn chains(bench: &mut Bench, text: &[u32]) {
        let mut report = Report::default();
        let mut plain = bench.engine.session().unwrap();
        let expected: Vec<_> = text.iter().map(|&token| bench.steps(&mut plain, &[token]).unwrap()).collect();
        let expected_left = bench.left(&mut plain);
        for rows in 2..=16 {
            let mut session = bench.engine.session().unwrap();
            // What the limit has to hold, for the record.
            let (mut worst, mut others) = ([0.0_f64; 3], 0);
            for (index, tokens) in text.chunks(rows).enumerate() {
                let parents: Vec<_> = (0..tokens.len()).map(|row| row.checked_sub(1)).collect();
                let found = bench.verify(&mut session, tokens, &parents);
                for (row, found) in found.iter().enumerate() {
                    let position = index * rows + row;
                    let expected = &expected[position];
                    compare(&mut report, bench.limit, &format!("chain of {rows}, token {position}"), expected, found);
                    let first = |row: &Row| best_of(&row.scores, None, 1)[0];
                    let (plain, own) = (first(expected), first(found));
                    for (worst, (expected, found)) in worst.iter_mut().zip([
                        (&expected.captures, &found.captures), (&expected.hidden, &found.hidden), (&expected.scores, &found.scores),
                    ]) {
                        *worst = worst.max(difference(expected, found).mean);
                    }
                    if plain.id != own.id {
                        others += 1;
                        println!("chain of {rows}, token {position}: {plain:?} by plain steps and {own:?} here");
                    }
                }
                bench.keep(&mut session, &(0..tokens.len()).collect::<Vec<_>>());
            }
            let [captures, hidden, scores] = worst;
            println!(
                "chains of {rows}, limit {:.0e}: captures {captures:.1e}, row of the head {hidden:.1e}, scores {scores:.1e}, \
                 {others} of {} first choices differ", bench.limit, text.len(),
            );
            compare_left(&mut report, bench.limit, &format!("chain of {rows}"), &expected_left, &bench.left(&mut session));
        }
        bench.judge(&report);
    }

    fn trees(bench: &mut Bench) {
        let mut report = Report::default();
        let name = format!("{:?}", bench.engine.form);
        for row in 0..TOKENS.len() {
            let kept = path(row);
            let tokens: Vec<_> = TEXT.into_iter().chain(kept.iter().map(|&row| TOKENS[row])).collect();
            let (mut plain, expected) = bench.after(&tokens);
            let (mut session, _) = bench.after(&TEXT);
            let found = bench.verify(&mut session, &TOKENS, &PARENTS);
            compare(&mut report, bench.limit, &format!("{name}, row {row}"), &expected.unwrap(), &found[row]);
            // The passes after a commit go on from the kept path, plain or not.
            bench.keep(&mut session, &kept);
            assert_eq!(session.tokens() as usize, tokens.len());
            let after = bench.verify(&mut session, &TEXT[..2], &[None, Some(0)]);
            bench.keep(&mut session, &[0, 1]);
            let last = bench.steps(&mut session, &TEXT[2..]).unwrap();
            for (index, found) in after.iter().chain([&last]).enumerate() {
                let count = [1, 1, TEXT.len() - 2][index];
                let expected = bench.steps(&mut plain, &TEXT[index..index + count]).unwrap();
                compare(&mut report, bench.limit, &format!("{name}, {index} after row {row}"), &expected, found);
            }
            compare_left(&mut report, bench.limit, &format!("{name}, after row {row}"), &bench.left(&mut plain), &bench.left(&mut session));
        }
        bench.judge(&report);

        // Another path does not pass for this one.
        let (_, expected) = bench.after(&[&TEXT[..], &[TOKENS[0], TOKENS[1]]].concat());
        let (mut session, _) = bench.after(&TEXT);
        let found = bench.verify(&mut session, &TOKENS, &PARENTS);
        let mut control = Report::default();
        compare(&mut control, LIMIT, "another path", &expected.unwrap(), &found[2]);
        assert!(!control.passed(), "{control}");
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
                    (Form { early_mix: true, ..plain }, false),
                    (Form { early_mix: true, early_state: true, settle_beside: true, ..plain }, false),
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
                    assert!(errors[errors.len() / 2] <= LIMIT, "{rows} rows, {form:?}: {errors:.1e?}");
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
        // The first run reads the experts, and a missing one takes a kernel that rounds
        // in another place.
        run(never);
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

    /// Smaller passes have products in registers, which round nothing by themselves. In
    /// this model of made weights a pass of another size in f32 moves a row by up to
    /// 3e-2 too, so the limit only finds wrong rows. The passes start a text, before a
    /// near tie between two experts can turn a rounding into another choice.
    fn rows_in_bf16_stay_near_in_small_passes(bench: &mut Bench) {
        let mut report = Report::default();
        for rows in [1, 2, 4] {
            let [expected, found] = [Rounded::NEVER, Rounded::from(1)].map(|rounded| {
                bench.engine.form = Form { rounded, ..Form::default() };
                let mut session = bench.engine.session().unwrap();
                bench.verify(&mut session, &TOKENS[..rows], &vec![None; rows])
            });
            for (row, (expected, found)) in expected.iter().zip(&found).enumerate() {
                assert!(expected != found, "{rows} rows in BF16 change nothing");
                compare(&mut report, 5e-2, &format!("{rows} rows, row {row}"), expected, found);
            }
        }
        bench.judge(&report);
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
        let (mut plain, _) = bench.after(&TEXT);
        let (mut session, _) = bench.after(&TEXT[..3]);
        for token in &TEXT[3..] {
            bench.verify(&mut session, &TOKENS, &PARENTS);
            bench.keep(&mut session, &[]);
            bench.steps(&mut session, &[*token]);
        }
        let ends = [&mut plain, &mut session].map(|session| (bench.steps(session, &[5]), bench.left(session)));
        assert!(ends[0] == ends[1]);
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
                let settings = Settings { experts: Options { loses_at: Some(block), ..Options::default() }, ..Settings::default() };
                let mut losing = engine(&bench.device, small, settings);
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
