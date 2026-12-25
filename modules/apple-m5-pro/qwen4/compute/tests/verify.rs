//! Passes of several rows on the small made model.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "fixtures/expected.rs"]
mod expected;
#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::engine::Tree;
use lwie_qwen4_metal::memory::CONTEXT;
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
    // Every row takes a place, also beside another one.
    let context = CONTEXT as u32;
    assert!(new(context - 4, &[None, Some(0), Some(0), Some(0)]).is_ok());
    assert!(new(context - 3, &[None, Some(0), Some(0), Some(0)]).is_err());
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::expected::{Expected, Found};
    use super::small::{engine, Small, BLOCKS, CAPTURES, VOCABULARY};
    use super::{PARENTS, TOKENS};
    use lwie_qwen4_metal::check::difference;
    use lwie_qwen4_metal::dense_product::Sizes;
    use lwie_qwen4_metal::engine::{Ahead, Encoded, Engine, Form, Rounded, Session, Settings, Stepped};
    use lwie_qwen4_metal::expert_step::{Mechanism, Options};
    use lwie_qwen4_metal::handoff::POLLS;
    use lwie_qwen4_metal::qwen4::Mixer;
    use lwie_qwen4_metal::recurrent::{Recurrent, ROWS};
    use lwie_qwen4_metal::stream_mix::StreamMixes;
    use lwie_qwen4_metal::metal::Device;
    use lwie_qwen4_metal::output::{best_of, Candidate};

    const TEXT: [u32; 6] = [11, 4095, 11, 4095, 7, 90];
    const WIDTH: usize = 2048;
    /// The products of several rows round their rows to BF16 too. Noise of that size on
    /// every product of the reference gives errors of 1.2e-2 to 1.9e-2 in the head's rows.
    const LIMIT: f64 = 3e-2;

    struct Bench {
        device: Device,
        engine: Engine,
        /// Runs the trees encoded ahead, with the looks of the two gates of a pass.
        ahead: Option<(Ahead, [u32; 2])>,
    }

    /// What the model says after one token.
    #[derive(PartialEq)]
    struct Row {
        captures: Vec<f32>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
        /// For each block. Empty if the blocks share a scratch.
        experts: Vec<Vec<u32>>,
        routed: Vec<Vec<f32>>,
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
    #[derive(PartialEq)]
    struct Rows {
        captures: Vec<Vec<f32>>,
        hidden: Vec<f32>,
        scores: Vec<f32>,
        experts: Vec<Vec<u32>>,
        routed: Vec<Vec<f32>>,
    }

    impl Rows {
        fn new() -> Self {
            Self {
                captures: vec![Vec::new(); CAPTURES.len()], hidden: Vec::new(), scores: Vec::new(),
                experts: vec![Vec::new(); BLOCKS], routed: vec![Vec::new(); BLOCKS],
            }
        }

        fn push(&mut self, row: &Row) {
            self.captures.iter_mut().zip(row.captures.chunks(WIDTH)).for_each(|(all, one)| all.extend(one));
            self.hidden.extend(&row.hidden);
            self.scores.extend(&row.scores);
            self.experts.iter_mut().zip(&row.experts).for_each(|(all, one)| all.extend(one));
            self.routed.iter_mut().zip(&row.routed).for_each(|(all, one)| all.extend(one));
        }

        fn agree(&self, expected: &Expected<'_>) -> bool {
            let Self { captures, hidden, scores, experts, routed } = self;
            expected.agrees(Found { experts, routed, captures, hidden, scores })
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
            let blocks = if experts.scratches() >= BLOCKS { BLOCKS } else { 0 };
            Row {
                experts: (0..blocks).map(|block| {
                    // SAFETY: the pass has ended, and each block has a scratch of its own.
                    let all = unsafe { experts.routes(block, row + 1) }.0;
                    all[all.len() / (row + 1) * row..].to_vec()
                }).collect(),
                routed: (0..blocks).map(|block| {
                    // SAFETY: as above.
                    let all = unsafe { experts.scores(block, row + 1) };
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
            let stepped = match self.run_ahead(session, tokens, parents) {
                Some(stepped) => stepped,
                None => self.engine.verify(session, tokens, parents).unwrap(),
            };
            assert!(!stepped.repeated);
            assert_eq!(stepped.best.len(), tokens.len());
            stepped.best.iter().enumerate().map(|(row, best)| {
                let found = self.row(session, row, row);
                assert_eq!(*best, best_of(&found.scores, None, 20), "row {row}");
                found
            }).collect()
        }

        /// None if `verify` has to run the pass, also because this one was lost.
        fn run_ahead(&mut self, session: &mut Session, tokens: &[u32], parents: &[Option<usize>]) -> Option<Stepped<Vec<Vec<Candidate>>>> {
            let (ahead, polls) = self.ahead.as_mut()?;
            ahead.set_patience(polls[0], polls[1]);
            let size = tokens.len().next_power_of_two();
            // SAFETY: every pass before has ended, and this one runs at once.
            let stepped = unsafe {
                let pass = self.engine.encode_ahead(session, ahead, size).unwrap().map(Encoded::commit).unwrap();
                self.engine.verify_ahead(session, ahead, pass, tokens, parents, |_| Ok(())).unwrap()
            };
            ahead.collect().unwrap();
            assert_eq!(stepped.is_none(), polls.contains(&0), "a gate that never looks loses the pass");
            stepped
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

    fn bench(settings: Settings) -> (Bench, Small, Vec<u32>) {
        // The n-gram rows of tokens that follow each other only here are zeros,
        // except those of the longest path.
        let text: Vec<u32> = TEXT.into_iter().chain(path(8).into_iter().map(|row| TOKENS[row])).chain(TEXT).collect();
        let small = Small::new(&text);
        let device = Device::open().unwrap();
        (Bench { engine: engine(&device, &small, settings), ahead: None, device }, small, text)
    }

    /// Few tests, because the model takes a while to write.
    #[test]
    fn passes_of_several_rows_give_what_plain_steps_give() {
        let (mut bench, small, text) = bench(apart(Options::default()));

        let expected = |text: &[u32]| {
            let mut expected = Expected::new(small.reference(), text, &CAPTURES);
            expected.limit = LIMIT;
            expected
        };
        let whole = expected(&text);
        let every: Vec<_> = (1..=16).collect();
        chains(&mut bench, &whole, &text, &every);
        an_early_route_keeps_the_bits(&mut bench, &small, &text);
        a_block_without_a_part_is_noticed(&bench.device, &small, &whole, &text);
        let between = Settings { sizes: Sizes::BetweenAndThird, ..apart(Options { wide_tiles: true, ..Options::default() }) };
        let default = std::mem::replace(&mut bench.engine, engine(&bench.device, &small, between));
        for rounded in [Rounded::FASTEST, Rounded::NEVER] {
            bench.engine.form.rounded = rounded;
            chains(&mut bench, &whole, &text, &every);
        }
        bench.engine = default;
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

        bench.engine = engine(&bench.device, &small, apart(Options::default()));
        // Rows of BF16 from the first size on, and rows of f32 in every size.
        for (rounded, sizes) in [(Rounded::from(1), &[1, 2][..]), (Rounded::NEVER, &[1, 2, 3, 4, 8, 16])] {
            println!("{rounded:?}");
            bench.engine.form.rounded = rounded;
            chains(&mut bench, &whole, &text, sizes);
        }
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

    /// Everything that a tree, its commit and the passes after them leave.
    fn after_a_tree(bench: &mut Bench, kept: &[usize]) -> (Vec<Row>, Left) {
        let (mut session, _) = bench.after(&TEXT);
        let mut rows = bench.verify(&mut session, &TOKENS, &PARENTS);
        bench.keep(&mut session, kept);
        rows.extend(bench.verify(&mut session, &TEXT[..2], &[None, Some(0)]));
        bench.keep(&mut session, &[0, 1]);
        rows.extend(bench.verify(&mut session, &TEXT[2..3], &[None]));
        bench.keep(&mut session, &[0]);
        rows.extend(bench.steps(&mut session, &TEXT[3..]));
        (rows, bench.left(&mut session))
    }

    /// Bit for bit the pass that is encoded with its rows, also when a gate gives up.
    /// The matrix units are left out, because they round by the number of rows. A row
    /// that waits for the state rounds in another way than one in the state. A pass
    /// ahead writes the state by its size and the other by its tree, so the two are
    /// alike when every pass writes it. If rows wait, the gates that open are the control.
    #[test]
    fn a_pass_encoded_ahead_is_the_same_pass() {
        let (mut bench, ..) = bench(Settings { registers: true, ..Settings::default() });
        if bench.engine.experts().mechanism() != Mechanism::Spin {
            assert!(bench.engine.ahead().is_err());
            return;
        }
        for patience in [ROWS, 0] {
            bench.engine.form.patience = patience;
            for kept in [path(8), path(1), Vec::new()] {
                bench.ahead = (patience > 0).then(|| (bench.engine.ahead().unwrap(), [POLLS; 2]));
                let expected = after_a_tree(&mut bench, &kept);
                for polls in [[POLLS; 2], [0, POLLS], [POLLS, 0]] {
                    bench.ahead = Some((bench.engine.ahead().unwrap(), polls));
                    let found = after_a_tree(&mut bench, &kept);
                    for (index, (expected, found)) in expected.0.iter().zip(&found.0).enumerate() {
                        assert!(expected == found, "looks {polls:?}, patience {patience}, kept {kept:?}: row {index}");
                    }
                    assert!(expected == found, "looks {polls:?}, patience {patience}, kept {kept:?}: what is left");
                }
            }
        }
        bench.engine.form = Form::default();

        // Wrong calls and passes that nobody needs do not hold the device.
        let (mut session, _) = bench.after(&TEXT);
        let (mut plain, _) = bench.after(&TEXT);
        let (mut ahead, _) = bench.ahead.take().unwrap();
        ahead.set_patience(POLLS, POLLS);
        for wrong in 0..3 {
            // SAFETY: every pass before has ended.
            let pass = unsafe { bench.engine.encode_ahead(&mut session, &mut ahead, 2).unwrap().unwrap() };
            // SAFETY: as above.
            unsafe {
                match wrong {
                    0 => drop(pass),
                    1 => bench.engine.drop_ahead(&mut session, &mut ahead, pass.commit()).unwrap(),
                    _ => assert!(bench.engine.verify_ahead(
                        &mut session, &mut ahead, pass.commit(), &[5, VOCABULARY], &[None, Some(0)], |_| Ok(()),
                    ).is_err()),
                }
            }
        }
        let ends = [&mut plain, &mut session].map(|session| (bench.steps(session, &[5]), bench.left(session)));
        assert!(ends[0] == ends[1]);
    }

    fn chain(rows: usize) -> Vec<Option<usize>> {
        (0..rows).map(|row| row.checked_sub(1)).collect()
    }

    fn read_in_chains(bench: &mut Bench, text: &[u32], rows: usize) -> Rows {
        let mut session = bench.engine.session().unwrap();
        let mut read = Rows::new();
        for tokens in text.chunks(rows) {
            bench.verify(&mut session, tokens, &chain(tokens.len())).iter().for_each(|row| read.push(row));
            bench.keep(&mut session, &(0..tokens.len()).collect::<Vec<_>>());
        }
        read
    }

    fn chains(bench: &mut Bench, expected: &Expected<'_>, text: &[u32], sizes: &[usize]) {
        for &rows in sizes {
            println!("Chains of {rows}");
            assert!(read_in_chains(bench, text, rows).agree(expected));
        }
    }

    /// The route of 3 or 4 rows can start beside the mix that writes its rows. A wait that
    /// it gives up loses the pass, which then runs again.
    fn an_early_route_keeps_the_bits(bench: &mut Bench, small: &Small, text: &[u32]) {
        let early = Form::default();
        assert!(early.early_route);
        for rows in [3, 4] {
            bench.engine.form = Form { early_route: false, ..early };
            let usual = read_in_chains(bench, text, rows);
            bench.engine.form = early;
            println!("Chains of {rows} with an early route");
            assert!(read_in_chains(bench, text, rows) == usual, "an early route changes a bit at {rows} rows");
        }
        if bench.engine.experts().mechanism() == Mechanism::Spin {
            let mut lost = Bench { ahead: None, device: bench.device.clone(), engine: losing(&bench.device, small, 1) };
            lost.engine.form = early;
            let mut session = lost.engine.session().unwrap();
            assert!(lost.engine.verify(&mut session, &text[..4], &chain(4)).unwrap().repeated, "a route that never looks has not lost the pass");
        }
    }

    /// The recurrent step in less code takes the same steps.
    #[test]
    fn a_short_recurrent_step_keeps_the_bits() {
        let (mut bench, _small, text) = bench(apart(Options::default()));
        let mut short = Recurrent::short(&bench.device, 8, Sizes::default()).unwrap();
        for rows in 1..=16 {
            let usual = read_in_chains(&mut bench, &text, rows);
            println!("Chains of {rows} with a short recurrent step");
            bench.engine.exchange_recurrent(&mut short);
            assert!(read_in_chains(&mut bench, &text, rows) == usual, "the short recurrent step changes a bit at {rows} rows");
            bench.engine.exchange_recurrent(&mut short);
        }
    }

    /// Mixes that share their kernels, with and without a second half for every row.
    #[test]
    fn shared_mixes_keep_the_bits() {
        let (mut bench, _small, text) = bench(apart(Options::default()));
        let mut shared = [false, true].map(|both| StreamMixes::sharing(&bench.device, Sizes::default(), both).unwrap());
        for rows in 1..=16 {
            let usual = read_in_chains(&mut bench, &text, rows);
            for (mixes, both) in shared.iter_mut().zip([false, true]) {
                println!("Chains of {rows} with shared mixes, second half too: {both}");
                bench.engine.exchange_mixes(mixes);
                assert!(read_in_chains(&mut bench, &text, rows) == usual, "shared mixes change a bit at {rows} rows, second half too: {both}");
                bench.engine.exchange_mixes(mixes);
            }
        }
    }

    /// The limit has to tell rounding from a stage that adds nothing in a single block.
    fn a_block_without_a_part_is_noticed(device: &Device, small: &Small, expected: &Expected<'_>, text: &[u32]) {
        let trunk = small.trunk();
        for (block, layer) in trunk.layers.iter().enumerate() {
            let mixer = match &layer.mixer {
                Mixer::Recurrent(own) => own.output,
                Mixer::Attention(own) => own.output,
            };
            for (part, tensor) in [
                ("mixer", mixer), ("router", layer.experts.router), ("shared expert", layer.experts.shared_down),
                ("mix before the mixer", layer.mixer_mix.up), ("mix before the experts", layer.expert_mix.up),
            ] {
                let before = small.erase(tensor);
                let engine = engine(device, small, apart(Options::default()));
                small.restore(tensor, &before);
                let mut bench = Bench { device: device.clone(), engine, ahead: None };
                println!("Block {block} without its {part}");
                assert!(!read_in_chains(&mut bench, text, 8).agree(expected), "block {block} without its {part}");
            }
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

    /// An engine that loses a pass at `block`. While the GPU is busy with other commands,
    /// the probe of a new engine can wait too long and choose the host's step, which loses
    /// no pass. Then this tries again.
    fn losing(device: &Device, small: &Small, block: usize) -> Engine {
        for _ in 0..5 {
            let engine = engine(device, small, apart(Options { loses_at: Some(block), ..Options::default() }));
            if engine.experts().mechanism() == Mechanism::Spin {
                return engine;
            }
            println!("The GPU was busy: {:?}", engine.experts().reason());
        }
        panic!("five engines in a row do not wait in their kernels");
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
                let mut losing = losing(&bench.device, small, block);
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
