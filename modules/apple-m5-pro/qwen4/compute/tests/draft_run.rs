//! Runs a draft of one layer with random weights on the device. The guesses of
//! the real draft are compared with `benchmarks/dflash.py` by `examples/draft`.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/draft/mod.rs"]
mod fixture;

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::arrange::arrange;
use lwie_qwen4_metal::draft::pack::round_bf16;
use lwie_qwen4_metal::draft::{Draft, Folder, Guesses, Request, Sizes, Tuning, Vocabulary, CANDIDATES, LEVELS, MOST_ROWS, SOURCE};
use lwie_qwen4_metal::metal::{Device, View, HARDWARE};

const WIDTH: usize = 2048;
const VOCABULARY: usize = 248_320;
const TARGETS: usize = 5;
/// Rows of the target that the test has.
const ROWS: usize = 150;
/// Room for another order of the sums.
const LIMIT: f32 = 0.02;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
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
}

fn setup() -> Option<Setup> {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        eprintln!("skipped: the draft needs the matrix units of {HARDWARE}");
        return None;
    }
    let mut random = Random(1);
    let files = fixture::Folder::filled(&fixture::draft(1), |name, shape| {
        let (middle, scale) = match (name, shape) {
            (name, _) if name.contains("codebook") => (0.0, 0.7),
            (_, [_]) => (1.0, 0.3),
            (_, [_, inputs]) => (0.0, (3.0 / *inputs as f32).sqrt()),
            _ => (0.5, 0.3),
        };
        Some((0..shape.iter().product::<u64>()).map(|_| round_bf16(middle + scale * random.value())).collect())
    });
    let mut blocks = |bytes: usize, scales: &[usize], scale: u16| {
        let mut block: Vec<u8> = (0..VOCABULARY * WIDTH / 256 * bytes).map(|_| (random.next() >> 32) as u8).collect();
        for block in block.chunks_exact_mut(bytes) {
            for at in scales {
                block[*at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }
        device.buffer_of(&block).unwrap().whole()
    };
    // F16 of about 0.002 and 0.0001.
    let (embedding, head) = (blocks(176, &[0, 2], 0x1019), blocks(210, &[208], 0x068E));
    // SAFETY: no command uses the head yet.
    arrange(Format::Q6_K, WIDTH, unsafe { head.bytes_mut() }, 4).unwrap();
    let captures: Vec<f32> = (0..ROWS * TARGETS * WIDTH).map(|_| random.value()).collect();
    let captures = device.buffer_of(&captures).unwrap().whole();
    Some(Setup { folder: Folder::open(&files.0).unwrap(), device, embedding, head, captures, _files: files })
}

impl Setup {
    fn load(&self, tuning: Tuning) -> Draft {
        Draft::load(&self.device, &self.folder, &self.embedding, &self.head, tuning).unwrap()
    }

    /// The guesses after `ROWS` rows, which join the window `share` at a time.
    fn guesses(&self, draft: &mut Draft, share: usize, vocabulary: Vocabulary) -> Guesses {
        let rows: Vec<u32> = (0..ROWS as u32).collect();
        let shares: Vec<_> = rows.chunks(share).collect();
        for (index, share) in shares.iter().enumerate() {
            let known = *share.last().unwrap() as usize + 1;
            let request = Request { token: 77, known, rows: share, temperature: 0.8, cut: 0.9 };
            // SAFETY: each command has ended before the next request.
            unsafe { draft.prepare(&request).unwrap() };
            let mut command = self.device.command().unwrap();
            if index + 1 < shares.len() {
                draft.encode_window(&mut command, &self.captures, share.len());
            } else {
                // Room for more rows than the request names.
                draft.encode(&mut command, &self.captures, share.len().next_multiple_of(16), vocabulary);
            }
            command.commit().wait().unwrap();
        }
        // SAFETY: the last command has ended.
        unsafe { draft.guesses() }
    }
}

/// The same candidates with scores inside the limit, but for places at the end
/// that another rounding swaps.
fn assert_close(found: &Guesses, expected: &Guesses, name: &str) {
    for level in 0..LEVELS {
        let common = expected.ids[level].iter().zip(expected.scores[level]).filter(|&(id, score)| {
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
        vec![("CACHE_BITS", 16), ("PIECES", 1), ("HEAD_PIECES", 1), ("STEP_COLUMNS", 32), ("REMAINDER", 0), ("CAUSAL", 0)],
        vec![("PIECES", 4), ("HEAD_PIECES", 8), ("LAYERS", 1)],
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

#[test]
fn every_choice_of_kernels_gives_the_same_guesses() {
    let Some(setup) = setup() else { return };
    let plain = Tuning::default();
    let expected = setup.guesses(&mut setup.load(plain), MOST_ROWS, Vocabulary::Narrow);
    assert!(expected.scores.iter().all(|scores| scores.is_sorted_by(|a, b| a >= b) && scores[0].is_finite()));
    assert!(expected.ids.as_flattened().iter().all(|&id| id < Vocabulary::Narrow.limit() || id >= Vocabulary::SPECIAL));
    for (name, tuning) in [
        ("one piece", Tuning { pieces: 1, head_pieces: 1, ..plain }),
        ("more pieces", Tuning { pieces: 4, head_pieces: 8, ..plain }),
        ("narrow steps", Tuning { step_columns: 32, head_pieces: 2, ..plain }),
        ("half precision window", Tuning { cache_bits: 16, ..plain }),
    ] {
        let mut draft = setup.load(tuning);
        assert_close(&setup.guesses(&mut draft, MOST_ROWS, Vocabulary::Narrow), &expected, name);
    }
}

#[test]
fn the_window_does_not_depend_on_how_its_rows_arrive() {
    let Some(setup) = setup() else { return };
    let expected = setup.guesses(&mut setup.load(Tuning::default()), MOST_ROWS, Vocabulary::Whole);
    // The second time, the rows of the first are in the window already.
    let mut draft = setup.load(Tuning::default());
    for share in [7, 1] {
        assert_close(&setup.guesses(&mut draft, share, Vocabulary::Whole), &expected, "small shares");
    }
}

#[test]
fn the_odds_are_those_of_the_scores() {
    let Some(setup) = setup() else { return };
    let before = setup.device.allocated();
    let mut draft = setup.load(Tuning::default());
    let held = setup.device.allocated() - before;
    let planned = Sizes::new(&setup.folder, Tuning::default().cache_bits).total() as u64;
    // Each of the five buffers may round up to a page.
    assert!((planned..planned + 5 * 16_384 + (1 << 20)).contains(&held), "{held} of {planned}");

    // Ten for each layer, four for the rows that join, one of them for each
    // layer, and four at the end.
    let plan = draft.dispatches(&setup.captures, 1, Vocabulary::Narrow);
    assert_eq!((plan.len(), plan.iter().map(Vec::len).sum::<usize>()), (14, 18));

    let found = setup.guesses(&mut draft, 5, Vocabulary::Middle);
    for level in 0..LEVELS {
        for place in 0..if level == 0 { 1 } else { CANDIDATES } {
            let token = if level == 0 { 77 } else { found.ids[level - 1][place] };
            // SAFETY: no command of the draft runs.
            let scores = unsafe { draft.scores_after(&found, level, token) };
            let at = (level * CANDIDATES + place) * CANDIDATES;
            let expected = odds(scores, 0.8, 0.9);
            for candidate in 0..CANDIDATES {
                assert!((found.table[at + candidate] - scores[candidate]).abs() < LIMIT);
                assert!((found.odds[at + candidate] - expected[candidate]).abs() < LIMIT);
            }
        }
    }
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
