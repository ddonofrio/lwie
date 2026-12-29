//! Runs a draft of one layer with random weights on the device, against the scalar
//! form in `benchmarks/dflash.py`. `examples/draft` does it with the real draft.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/draft/mod.rs"]
mod fixture;

use lwie_qwen4_metal::draft::list::Span;
use lwie_qwen4_metal::draft::pack::round_bf16;
use lwie_qwen4_metal::draft::{
    Draft, Folder, Guesses, Request, Sizes, Tuning, Vocabulary, Window, CANDIDATES, LEVELS,
    MOST_ROWS, SOURCE,
};
use lwie_qwen4_metal::embedding::Table;
use lwie_qwen4_metal::metal::{Device, View, HARDWARE};
use lwie_qwen4_metal::output::parts::{split, HIGH_BYTES};
use std::sync::{Mutex, MutexGuard, PoisonError};

const WIDTH: usize = 2048;
const VOCABULARY: usize = 248_320;
const TARGETS: usize = 5;
/// Rows of the target that a test adds to the window.
const ROWS: usize = 150;
/// More rows than the window holds.
const LONG: usize = 2090;
/// Room for another order of the sums.
const LIMIT: f32 = 0.02;

/// One test at a time. The device counts the memory of all of them, and one reads the count.
static TURN: Mutex<()> = Mutex::new(());

/// Splitmix64 over a counter. `fixtures/draft/generate.py` repeats it.
struct Random(u64);

impl Random {
    /// The numbers of the part `part`, such as one tensor.
    fn new(part: u64) -> Self {
        Self(part << 40)
    }

    fn next(&mut self) -> u64 {
        self.0 += 1;
        let mut value = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        value = (value ^ value >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ value >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ value >> 31
    }

    /// Even over -1 to 1.
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

struct Setup {
    device: Device,
    folder: Folder,
    embedding: View,
    head: View,
    captures: View,
    _files: fixture::Folder,
    /// The last field, so it ends after the memory of the others.
    _turn: MutexGuard<'static, ()>,
}

fn setup() -> Option<Setup> {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        eprintln!("skipped: the draft needs the matrix units of {HARDWARE}");
        return None;
    }
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut part = 0;
    let files = fixture::Folder::filled(&fixture::draft(1), |name, shape| {
        part += 1;
        let mut random = Random::new(part);
        let (middle, scale) = match (name, shape) {
            (name, _) if name.contains("codebook") => (0.0, 0.7),
            (_, [_]) => (1.0, 0.3),
            (_, [_, inputs]) => (0.0, (3.0 / *inputs as f32).sqrt()),
            _ => (0.5, 0.3),
        };
        Some(
            (0..shape.iter().product::<u64>())
                .map(|_| round_bf16(middle + scale * random.value()))
                .collect(),
        )
    });
    let blocks = |part: u64, bytes: usize, scales: &[usize], scale: u16| {
        let mut random = Random::new(part);
        let mut block: Vec<u8> = (0..VOCABULARY * WIDTH / 256 * bytes)
            .map(|_| (random.next() >> 32) as u8)
            .collect();
        for block in block.chunks_exact_mut(bytes) {
            for at in scales {
                block[*at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }
        device.buffer_of(&block).unwrap().whole()
    };
    // F16 of about 0.002 and 0.0001.
    let (embedding, head) = (
        blocks(101, 176, &[0, 2], 0x1019),
        blocks(102, 210, &[208], 0x068E),
    );
    // SAFETY: no command uses the head yet.
    split(unsafe { head.bytes_mut() }, WIDTH, 4).unwrap();
    let mut random = Random::new(103);
    let captures: Vec<f32> = (0..LONG * TARGETS * WIDTH)
        .map(|_| random.value())
        .collect();
    let captures = device.buffer_of(&captures).unwrap().whole();
    Some(Setup {
        folder: Folder::open(&files.0).unwrap(),
        device,
        embedding,
        head,
        captures,
        _files: files,
        _turn: turn,
    })
}

impl Setup {
    fn load(&self, tuning: Tuning) -> Draft {
        Draft::load(
            &self.device,
            &self.folder,
            &Table::Resident(self.embedding.clone()),
            &self.head,
            tuning,
        )
        .unwrap()
    }

    /// The guesses after `rows` rows, which join the window `share` at a time.
    fn guesses(
        &self,
        draft: &mut Draft,
        rows: usize,
        share: usize,
        span: impl Into<Span>,
    ) -> Guesses {
        let span = span.into();
        let rows: Vec<u32> = (0..rows as u32).collect();
        let shares: Vec<_> = rows.chunks(share).collect();
        for (index, share) in shares.iter().enumerate() {
            let known = *share.last().unwrap() as usize + 1;
            let request = Request {
                token: 77,
                known,
                rows: share,
                temperature: 0.8,
                cut: 0.9,
            };
            // SAFETY: each command has ended before the next request.
            unsafe { draft.prepare(&request).unwrap() };
            let mut command = self.device.command().unwrap();
            if index + 1 < shares.len() {
                draft.encode_window(&mut command, &self.captures, share.len());
            } else {
                // SAFETY: as above.
                unsafe { draft.prepare_list() };
                // Room for more rows than the request names.
                draft.encode(
                    &mut command,
                    &self.captures,
                    share.len().next_multiple_of(16),
                    span,
                );
            }
            command.commit().wait().unwrap();
        }
        // SAFETY: the last command has ended.
        unsafe { draft.guesses() }.unwrap()
    }
}

/// The same candidates with scores inside the limit, but for places at the end
/// that another rounding swaps.
fn assert_close(found: &Guesses, expected: &Guesses, name: &str) {
    for level in 0..LEVELS {
        let common = expected.ids[level]
            .iter()
            .zip(expected.scores[level])
            .filter(|&(id, score)| {
                let place = found.ids[level].iter().position(|own| own == id);
                assert!(
                    place.is_some_and(|place| (found.scores[level][place] - score).abs() < LIMIT)
                        || score - expected.scores[level][CANDIDATES - 1] < LIMIT,
                    "{name}, level {level}, token {id}"
                );
                place.is_some()
            });
        assert!(common.count() >= CANDIDATES - 2, "{name}, level {level}");
    }
}

/// Any Mac can compile the source, also one that cannot run it. The header of
/// the matrix units comes with macOS 26.
#[test]
fn the_kernels_compile() {
    let device = Device::open().unwrap();
    for macros in [
        vec![],
        vec![
            ("CACHE_BITS", 16),
            ("PIECES", 1),
            ("HEAD_PIECES", 1),
            ("STEP_COLUMNS", 32),
            ("REMAINDER", 0),
            ("CAUSAL", 0),
        ],
        vec![("PIECES", 4), ("HEAD_PIECES", 8), ("LAYERS", 1)],
        vec![
            ("CACHE_BITS", 8),
            ("UNITS", 1),
            ("PIECES", 8),
            ("REMAINDER", 0),
        ],
        vec![
            ("CACHE_BITS", 16),
            ("UNITS", 1),
            ("PARTS", 2),
            ("CAUSAL", 0),
        ],
    ] {
        match device.library(SOURCE, &macros) {
            Ok(_) => (),
            Err(error) if error.to_string().contains("file not found") => {
                eprintln!("skipped: {error}");
                return;
            }
            Err(error) => panic!("{macros:?}: {error}"),
        }
    }
}

/// Every line has a level, its candidates with the scores of the head, and the
/// scores after the first candidate of the level before.
#[test]
fn a_run_past_the_window_guesses_as_the_scalar_form() {
    let Some(setup) = setup() else { return };
    let mut expected = Guesses {
        ids: Default::default(),
        scores: Default::default(),
        table: Vec::new(),
        odds: Vec::new(),
    };
    let mut after = Vec::new();
    for (level, line) in include_str!("fixtures/draft/guesses.tsv")
        .lines()
        .enumerate()
    {
        for (place, entry) in line.split('\t').enumerate() {
            let mut fields = entry.split(':');
            expected.ids[level][place] = fields.next().unwrap().parse().unwrap();
            expected.scores[level][place] = fields.next().unwrap().parse().unwrap();
            after.push(fields.next().unwrap().parse::<f32>().unwrap());
        }
    }
    let found = setup.guesses(
        &mut setup.load(Tuning {
            window: Window::Fp32,
            ..Tuning::default()
        }),
        LONG,
        MOST_ROWS,
        Vocabulary::Narrow,
    );
    assert_close(&found, &expected, "scalar form");
    for level in 0..LEVELS {
        assert_eq!(found.ids[level][0], expected.ids[level][0]);
        for (id, score) in expected.ids[level].iter().zip(&after[level * CANDIDATES..]) {
            if let Some(place) = found.ids[level].iter().position(|own| own == id) {
                let own = found.table[level * CANDIDATES * CANDIDATES + place];
                assert!(
                    (own - score).abs() < LIMIT,
                    "level {level}, token {id}: {own} and {score}"
                );
            }
        }
    }
}

#[test]
fn every_choice_of_kernels_gives_the_same_guesses() {
    let Some(setup) = setup() else { return };
    let plain = Tuning {
        window: Window::Fp32,
        ..Tuning::default()
    };
    let expected = setup.guesses(&mut setup.load(plain), ROWS, MOST_ROWS, Vocabulary::Narrow);
    assert!(expected
        .scores
        .iter()
        .all(|scores| scores.is_sorted_by(|a, b| a >= b) && scores[0].is_finite()));
    assert!(expected
        .ids
        .as_flattened()
        .iter()
        .all(|&id| id < Vocabulary::Narrow.limit() || id >= Vocabulary::SPECIAL));
    for (name, tuning) in [
        (
            "one piece",
            Tuning {
                pieces: 1,
                head_pieces: 1,
                ..plain
            },
        ),
        (
            "fewer pieces",
            Tuning {
                pieces: 2,
                head_pieces: 8,
                ..plain
            },
        ),
        (
            "wide steps",
            Tuning {
                step_columns: 64,
                head_pieces: 2,
                ..plain
            },
        ),
        (
            "larger groups",
            Tuning {
                pieces: 4,
                gate_pieces: 2,
                row_tiles: 2,
                ..plain
            },
        ),
        (
            "two tiles",
            Tuning {
                row_tiles: 2,
                ..plain
            },
        ),
        (
            "half precision window",
            Tuning {
                window: Window::Fp16,
                ..plain
            },
        ),
    ] {
        let mut draft = setup.load(tuning);
        assert_close(
            &setup.guesses(&mut draft, ROWS, MOST_ROWS, Vocabulary::Narrow),
            &expected,
            name,
        );
    }
}

/// These forms round otherwise, and leave out the oldest tokens of a full window.
#[test]
fn the_matrix_units_attend_to_the_window() {
    let Some(setup) = setup() else { return };
    let plain = Tuning {
        window: Window::Fp32,
        ..Tuning::default()
    };
    for rows in [1, ROWS, LONG] {
        let expected = setup.guesses(&mut setup.load(plain), rows, MOST_ROWS, Vocabulary::Narrow);
        for (window, parts) in [(Window::Bf16, 8), (Window::Int8, 2)] {
            let mut draft = setup.load(Tuning {
                window,
                parts,
                ..plain
            });
            let found = setup.guesses(&mut draft, rows, MOST_ROWS, Vocabulary::Narrow);
            assert_near(
                &found,
                &expected,
                &format!("{window:?} in {parts}, {rows} rows"),
            );
            let again = setup.guesses(&mut draft, rows, 61, Vocabulary::Narrow);
            assert_eq!(
                (again.ids, again.odds),
                (found.ids, found.odds),
                "{window:?}, {rows} rows in small shares"
            );
        }
    }
}

#[test]
fn one_number_for_each_value_gives_near_guesses() {
    let Some(setup) = setup() else { return };
    let plain = Tuning::default();
    let expected = setup.guesses(&mut setup.load(plain), ROWS, MOST_ROWS, Vocabulary::Narrow);
    let mut draft = setup.load(Tuning {
        remainder: false,
        ..plain
    });
    assert_near(
        &setup.guesses(&mut draft, ROWS, MOST_ROWS, Vocabulary::Narrow),
        &expected,
        "one number",
    );
}

/// Most of the candidates, with scores that a rounding of 8 bits explains.
fn assert_near(found: &Guesses, expected: &Guesses, name: &str) {
    let (mut common, mut most) = (0, 0.0_f32);
    for level in 0..LEVELS {
        for (id, score) in expected.ids[level].iter().zip(expected.scores[level]) {
            if let Some(place) = found.ids[level].iter().position(|own| own == id) {
                common += 1;
                most = most.max((found.scores[level][place] - score).abs());
            }
        }
    }
    eprintln!(
        "{name}: {common} of {} candidates, scores within {most}",
        LEVELS * CANDIDATES
    );
    assert!(
        common * 10 >= LEVELS * CANDIDATES * 9 && most < 0.5,
        "{name}: {common}, {most}"
    );
}

#[test]
fn the_window_does_not_depend_on_how_its_rows_arrive() {
    let Some(setup) = setup() else { return };
    let expected = setup.guesses(
        &mut setup.load(Tuning::default()),
        ROWS,
        MOST_ROWS,
        Vocabulary::Whole,
    );
    // The second time, the rows of the first are in the window already.
    let mut draft = setup.load(Tuning::default());
    for share in [7, 1] {
        assert_close(
            &setup.guesses(&mut draft, ROWS, share, Vocabulary::Whole),
            &expected,
            "small shares",
        );
    }
}

/// A resumed prompt gives the rows after its copy in other groups than a whole one, and
/// a request with a seed needs the same guesses from both.
#[test]
fn the_groups_of_the_rows_change_no_bit() {
    let Some(setup) = setup() else { return };
    let run = |cuts: &[usize]| {
        let mut draft = setup.load(Tuning::default());
        for (&first, &known) in cuts.iter().zip(&cuts[1..]) {
            let rows: Vec<_> = (first as u32..known as u32).collect();
            // SAFETY: each command has ended before the next request.
            unsafe {
                draft
                    .prepare(&Request {
                        token: 77,
                        known,
                        rows: &rows,
                        temperature: 0.8,
                        cut: 0.9,
                    })
                    .unwrap()
            };
            let mut command = setup.device.command().unwrap();
            draft.encode(
                &mut command,
                &setup.captures,
                rows.len(),
                Vocabulary::Narrow,
            );
            command.commit().wait().unwrap();
        }
        // SAFETY: the last command has ended.
        let found = unsafe { draft.guesses() }.unwrap();
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        (
            found.ids,
            bits(found.scores.as_flattened()),
            bits(&found.table),
            bits(&found.odds),
        )
    };
    let whole = run(&[0, 64, 128, ROWS]);
    // Copies after 60 and 124 tokens, and rows one and two at a time.
    for cuts in [
        &[0, 60, 124, ROWS][..],
        &[0, 60, 61, 63, 127, ROWS],
        &[0, 64, 124, 148, 149, ROWS],
    ] {
        assert!(run(cuts) == whole, "{cuts:?}");
    }
}

/// A prompt gives its rows in commands that the device has before the last one ends.
#[test]
fn a_window_read_at_once_has_the_bits_of_one_read_in_parts() {
    let Some(setup) = setup() else { return };
    // With a start between two shares, and more rows than the window has.
    for (first, known) in [(0, ROWS), (40, LONG - 1)] {
        let rows: Vec<_> = (first as u32..known as u32).collect();
        let run = |at_once: bool| {
            let mut draft = setup.load(Tuning::default());
            if at_once {
                // SAFETY: no other command of the draft runs.
                unsafe {
                    draft
                        .read_window(&setup.device, &setup.captures, known, &rows)
                        .unwrap()
                };
            } else {
                for share in rows.chunks(MOST_ROWS) {
                    let share_known = share[share.len() - 1] as usize + 1;
                    // SAFETY: each command has ended before the next request.
                    unsafe {
                        draft
                            .prepare(&Request {
                                token: 0,
                                known: share_known,
                                rows: share,
                                temperature: 0.0,
                                cut: 1.0,
                            })
                            .unwrap()
                    };
                    let mut command = setup.device.command().unwrap();
                    draft.encode_window(&mut command, &setup.captures, share.len());
                    command.commit().wait().unwrap();
                }
            }
            let held = draft.held();
            // SAFETY: as above.
            unsafe {
                draft
                    .prepare(&Request {
                        token: 77,
                        known: known + 1,
                        rows: &[known as u32],
                        temperature: 0.8,
                        cut: 0.9,
                    })
                    .unwrap()
            };
            let mut command = setup.device.command().unwrap();
            draft.encode(&mut command, &setup.captures, 1, Vocabulary::Narrow);
            command.commit().wait().unwrap();
            // SAFETY: the last command has ended.
            let found = unsafe { draft.guesses().unwrap() };
            (held, found.ids, found.scores, found.table)
        };
        assert!(run(true) == run(false), "{first} to {known}");
    }
}

/// A text that goes back and takes another way guesses from the rows that are left:
/// as a window that never had the others.
#[test]
fn a_text_that_goes_back_leaves_no_row_behind() {
    let Some(setup) = setup() else { return };
    let run = |draft: &mut Draft, rows: std::ops::Range<u32>| {
        let rows: Vec<_> = rows.collect();
        for share in rows.chunks(MOST_ROWS) {
            let known = share[share.len() - 1] as usize + 1;
            // SAFETY: each command has ended before the next request.
            unsafe {
                draft
                    .prepare(&Request {
                        token: 77,
                        known,
                        rows: share,
                        temperature: 0.8,
                        cut: 0.9,
                    })
                    .unwrap()
            };
            let mut command = setup.device.command().unwrap();
            draft.encode(
                &mut command,
                &setup.captures,
                share.len(),
                Vocabulary::Narrow,
            );
            command.commit().wait().unwrap();
        }
        // SAFETY: the last command has ended.
        let found = unsafe { draft.guesses() }.unwrap();
        (found.ids, found.scores, found.table)
    };
    let mut plain = setup.load(Tuning::default());
    let expected = run(&mut plain, 0..80);
    let mut draft = setup.load(Tuning::default());
    run(&mut draft, 0..150);
    assert_eq!(draft.held(), 0..150);
    draft.keep(60);
    assert_eq!((run(&mut draft, 60..80), draft.held()), (expected, 0..80));

    // The rows from 2,048 on took the places of the first ones, and the block's own rows
    // those of eight more.
    const OLDEST: usize = LONG + 8 - 2048;
    run(&mut draft, 80..LONG as u32);
    assert_eq!(draft.held(), OLDEST..LONG);
    draft.keep(1000);
    let found = run(&mut draft, 1000..1010);
    assert_eq!(draft.held(), OLDEST..1010);
    let mut late = setup.load(Tuning::default());
    assert_eq!(run(&mut late, OLDEST as u32..1010), found);
    draft.keep(0);
    assert_eq!(
        (run(&mut draft, 0..80), draft.held()),
        (run(&mut plain, 0..80), 0..80)
    );
}

#[test]
fn the_odds_are_those_of_the_scores() {
    let Some(setup) = setup() else { return };
    // The device keeps a few MB of its own after the first load of a process.
    drop(setup.load(Tuning::default()));
    let before = setup.device.allocated();
    let mut draft = setup.load(Tuning::default());
    let held = setup.device.allocated() - before;
    let planned = Sizes::new(&setup.folder, Tuning::default().window).total() as u64;
    // Each of the six buffers may round up to a page.
    assert!(
        (planned..planned + 6 * 16_384 + (1 << 20)).contains(&held),
        "{held} of {planned}"
    );

    // Eleven for each layer, four for the rows that join, one of them for each
    // layer, and four at the end. A run with tiles of the list copies its new rows.
    let plan = draft.dispatches(&setup.captures, 1, Vocabulary::Narrow);
    assert_eq!(
        (plan.len(), plan.iter().map(Vec::len).sum::<usize>()),
        (14, 19)
    );
    let listed = draft.dispatches(
        &setup.captures,
        1,
        Span {
            range: Vocabulary::Listed,
            tiles: 16,
        },
    );
    assert_eq!(listed.iter().map(Vec::len).sum::<usize>(), 20);

    let found = setup.guesses(&mut draft, ROWS, 5, Vocabulary::Middle);
    for level in 0..LEVELS {
        for place in 0..if level == 0 { 1 } else { CANDIDATES } {
            let token = if level == 0 {
                77
            } else {
                found.ids[level - 1][place]
            };
            // SAFETY: no command of the draft runs.
            let scores = unsafe { draft.scores_after(&found, level, token) }.unwrap();
            let at = (level * CANDIDATES + place) * CANDIDATES;
            let expected = odds(scores, 0.8, 0.9);
            for candidate in 0..CANDIDATES {
                assert!((found.table[at + candidate] - scores[candidate]).abs() < LIMIT);
                assert!((found.odds[at + candidate] - expected[candidate]).abs() < LIMIT);
            }
        }
    }
}

/// The candidates of a run over the whole head that `allowed` admits, with their
/// scores, and those of a run with a list.
fn assert_listed(found: &Guesses, whole: &Guesses, allowed: impl Fn(u32) -> bool, name: &str) {
    for level in 0..LEVELS {
        let ids = &found.ids[level];
        assert!(
            ids.iter().all(|&id| allowed(id)),
            "{name}, level {level}: {ids:?}"
        );
        assert!(
            (1..CANDIDATES).all(|place| !ids[..place].contains(&ids[place])),
            "{name}, level {level}: a token twice"
        );
        assert!(found.scores[level].is_sorted_by(|a, b| a >= b));
        // The best ones that are admitted come first, with the same bits.
        let best: Vec<_> = (0..CANDIDATES)
            .filter(|&place| allowed(whole.ids[level][place]))
            .collect();
        for (place, &own) in best.iter().enumerate() {
            assert_eq!(
                ids[place], whole.ids[level][own],
                "{name}, level {level}, place {place}"
            );
            assert_eq!(
                found.scores[level][place].to_bits(),
                whole.scores[level][own].to_bits(),
                "{name}, level {level}"
            );
        }
    }
}

#[test]
fn a_list_gives_the_scores_of_the_whole_head() {
    let Some(setup) = setup() else { return };
    // Another scale for each token of a tile and each of its eight blocks.
    // SAFETY: no command uses the head yet.
    for (block, bytes) in
        unsafe { &mut setup.head.bytes_mut()[..VOCABULARY * WIDTH / 256 * HIGH_BYTES] }
            .as_chunks_mut::<{ 32 * HIGH_BYTES }>()
            .0
            .iter_mut()
            .enumerate()
    {
        for (lane, scale) in bytes[32 * 144..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            *scale = (0x0600 + ((block * 32 + lane) * 7 % 200) as u16).to_le_bytes();
        }
    }
    let mut draft = setup.load(Tuning::default());
    let whole = setup.guesses(&mut draft, ROWS, MOST_ROWS, Vocabulary::Whole);
    // Every second of the best tokens, behind others that move them between lanes.
    let offered: Vec<u32> = (0..45)
        .map(|n| 150_000 + 7 * n)
        .chain(whole.ids.as_flattened().iter().copied().step_by(2))
        .collect();
    for range in [Vocabulary::Listed, Vocabulary::Narrow] {
        // The second time, the rows are in the table already.
        draft.list().start(&offered);
        for name in ["new rows", "old rows"] {
            let span = Span {
                range,
                ..draft.list().span()
            };
            let found = setup.guesses(&mut draft, ROWS, MOST_ROWS, span);
            assert_listed(
                &found,
                &whole,
                |id| range.contains(id) || offered.contains(&id),
                name,
            );
        }
    }
    // The rows of a text before are still in the table and do not count.
    draft.list().start(&[]);
    let span = draft.list().span();
    assert!(span.tiles > 0);
    let found = setup.guesses(&mut draft, ROWS, MOST_ROWS, span);
    assert_listed(
        &found,
        &whole,
        |id| Vocabulary::Listed.contains(id),
        "another text",
    );
    // A list that lost its oldest rows has the new ones in their place.
    draft.list().offer((0..5000).map(|n| 100_000 + n));
    let last = &whole.ids.as_flattened()[..CANDIDATES];
    draft.list().offer(last.iter().copied());
    let list = draft.list().clone();
    let span = list.span();
    assert_eq!(
        span,
        Span {
            range: Vocabulary::Listed,
            tiles: 128
        }
    );
    let found = setup.guesses(&mut draft, ROWS, MOST_ROWS, span);
    assert_listed(
        &found,
        &whole,
        |id| Vocabulary::Listed.contains(id) || list.contains(id),
        "a full table",
    );
    assert_eq!(found.ids[0], whole.ids[0]);
}

/// `benchmarks/drafts.py`, `odds`.
fn odds(scores: [f32; CANDIDATES], temperature: f32, cut: f32) -> [f32; CANDIDATES] {
    let best = scores.iter().copied().fold(f32::MIN, f32::max);
    let weights = scores.map(|score| ((score - best) / temperature).exp());
    let total: f32 = weights.iter().sum();
    let mut order: [usize; CANDIDATES] = std::array::from_fn(|place| place);
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let (mut before, mut kept) = (0.0, [0.0; CANDIDATES]);
    for (rank, &place) in order.iter().enumerate() {
        if rank == 0 || before <= cut {
            kept[place] = weights[place];
        }
        before += weights[place] / total;
    }
    let total: f32 = kept.iter().sum();
    kept.map(|weight| weight / total)
}

/// Without the low bits of the head, a code counts as the middle of the four that it
/// can be. So a score is the mean of those with every low part at 1 and at 2.
#[test]
fn the_high_bits_alone_give_the_scores_in_the_middle() {
    let Some(setup) = setup() else { return };
    let low = VOCABULARY * WIDTH / 256 * HIGH_BYTES;
    let guesses = |bits: u8, low_bits, span: &dyn Fn(&mut Draft) -> Span| {
        // SAFETY: every command has ended.
        unsafe { setup.head.bytes_mut()[low..].fill(bits) };
        let mut draft = setup.load(Tuning {
            low_bits,
            ..Tuning::default()
        });
        let span = span(&mut draft);
        setup.guesses(&mut draft, ROWS, MOST_ROWS, span)
    };
    let whole = |_: &mut Draft| Vocabulary::Whole.into();
    let listed = |draft: &mut Draft| {
        draft
            .list()
            .start(&(0..200).map(|n| 100_000 + 17 * n).collect::<Vec<_>>());
        draft.list().span()
    };
    let spans: [&dyn Fn(&mut Draft) -> Span; 2] = [&whole, &listed];
    for span in spans {
        let [one, two] = [0x55, 0xAA].map(|bits| guesses(bits, true, span));
        // The bits that the run leaves out are those of a code at the end.
        let found = guesses(0xFF, false, span);
        let mut shared = 0;
        for level in 0..found.ids.len() {
            let score = |other: &Guesses, id| {
                other.ids[level]
                    .iter()
                    .position(|own| *own == id)
                    .map(|place| other.scores[level][place])
            };
            for (&id, &score_found) in found.ids[level].iter().zip(&found.scores[level]) {
                let (Some(one), Some(two)) = (score(&one, id), score(&two, id)) else {
                    continue;
                };
                shared += 1;
                let middle = (one + two) / 2.0;
                assert!(
                    (score_found - middle).abs() <= middle.abs() * 5e-3,
                    "token {id}: {score_found} for {middle}"
                );
            }
        }
        assert!(
            shared * 2 > found.ids.as_flattened().len(),
            "only {shared} candidates are in all three"
        );
    }
}

/// The host scores the links as the last kernel does, from rows that it reads.
#[test]
fn the_host_scores_the_same_links() {
    let Some(setup) = setup() else { return };
    let mut held = setup.load(Tuning::default());
    let mut read = setup.load(Tuning {
        stream_books: true,
        ..Tuning::default()
    });
    let [held, read] =
        [&mut held, &mut read].map(|draft| setup.guesses(draft, ROWS, 5, Vocabulary::Whole));
    assert_eq!((held.ids, held.scores), (read.ids, read.scores));
    assert!(held.table[..CANDIDATES]
        .iter()
        .zip(&held.scores[0])
        .any(|(link, score)| link != score));
    for (at, (kernel, host)) in held
        .table
        .iter()
        .zip(&read.table)
        .enumerate()
        .filter(|(at, _)| !(CANDIDATES..CANDIDATES * CANDIDATES).contains(at))
    {
        assert!((kernel - host).abs() < LIMIT, "{kernel} and {host} at {at}");
    }
}
