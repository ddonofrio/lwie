//! The n-gram stage against the scalar reference, on a model whose n-gram tensors
//! hold pseudo-random values and whose other weights are a hole in the file.

use lwie_qwen4_metal::gguf::{self, Directory, Tensor};
use lwie_qwen4_metal::ngram::history::{History, REACH};
use lwie_qwen4_metal::ngram::store::{
    Fetched, Reads, RowStore, Window, END_TOKEN, ROW_BYTES, TOKEN_BYTES,
};
use lwie_qwen4_metal::qwen4::{bind, Ngram};
use lwie_qwen4_metal::reference::ngram_rows;
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;

#[path = "fixtures/qwen4.rs"]
mod fixture;
use fixture::{model, Files};

const TEXT: [u32; 14] = [
    11, 248_319, 11, 248_319, 7, END_TOKEN, 7, 11, 248_319, 0, 0, 0, 5, 90_210,
];

/// Numbers that follow from `seed` alone.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ mixed >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ mixed >> 31
    }
}

fn write(directory: &Directory, tensor: &Tensor, start: u64, bytes: &[u8]) {
    let file = OpenOptions::new()
        .write(true)
        .open(&directory.parts[tensor.part].path)
        .unwrap();
    file.write_all_at(bytes, tensor.offset + start).unwrap();
}

/// A packed row that follows from its number.
fn packed(row: u64) -> Vec<u8> {
    let mut numbers = Numbers(row);
    (0..ROW_BYTES / 18)
        .flat_map(|_| {
            // An F16 scale between 2^-7 and 2^-5, and the codes.
            let scale = 0x2000 + (numbers.next() % 0x800) as u16;
            let codes = [numbers.next().to_le_bytes(), numbers.next().to_le_bytes()].concat();
            [scale.to_le_bytes().to_vec(), codes].concat()
        })
        .collect()
}

fn rows(ngram: &Ngram<'_>, text: &[u32], position: usize) -> Vec<u64> {
    ngram_rows(
        text,
        position,
        END_TOKEN,
        ngram.layer_multipliers,
        ngram.head_offsets,
        ngram.head_vocab_sizes,
    )
}

fn windows(text: &[u32]) -> Vec<Window> {
    text.iter()
        .scan(Window::START, |window, &token| {
            *window = window.then(token);
            Some(*window)
        })
        .collect()
}

/// A model that has the table rows of `text`.
fn files(text: &[u32]) -> (Files, Directory) {
    let files = Files::new(&model());
    let directory = gguf::open(&files.first()).unwrap();
    let ngram = bind(&directory).unwrap().trunk.ngram;
    for position in 0..text.len() {
        for row in rows(&ngram, text, position) {
            write(
                &directory,
                ngram.table,
                row * ROW_BYTES as u64,
                &packed(row),
            );
        }
    }
    (files, directory)
}

fn expected(ngram: &Ngram<'_>, text: &[u32]) -> Vec<u8> {
    (0..text.len())
        .flat_map(|position| rows(ngram, text, position))
        .flat_map(packed)
        .collect()
}

#[test]
fn the_rows_of_a_window_are_those_of_the_reference() {
    let (_files, directory) = files(&[]);
    let ngram = bind(&directory).unwrap().trunk.ngram;
    let store = RowStore::open(&directory, &ngram, 0, Reads::default()).unwrap();
    for (position, window) in windows(&TEXT).into_iter().enumerate() {
        assert_eq!(
            store.rows(window).to_vec(),
            rows(&ngram, &TEXT, position),
            "position {position}"
        );
    }
}

#[test]
fn a_fetch_brings_the_bytes_of_the_file() {
    let (_files, directory) = files(&TEXT);
    let ngram = bind(&directory).unwrap().trunk.ngram;
    let (windows, expected) = (windows(&TEXT), expected(&ngram, &TEXT));
    // The text repeats some pairs and triples, and a fetch reads each one once.
    let mut groups: Vec<_> = (0..TEXT.len())
        .flat_map(|position| {
            let rows = rows(&ngram, &TEXT, position);
            [rows[..8].to_vec(), rows[8..].to_vec()]
        })
        .collect();
    groups.sort_unstable();
    groups.dedup();
    assert!(groups.len() < 2 * TEXT.len());
    for reads in [
        Reads::default(),
        Reads {
            readers: 1,
            block: 1,
            file_cache: true,
            sorted: false,
        },
        Reads {
            readers: 3,
            block: 16_384,
            file_cache: false,
            sorted: true,
        },
        Reads {
            readers: 40,
            block: 1,
            file_cache: false,
            sorted: true,
        },
    ] {
        let mut store = RowStore::open(&directory, &ngram, 1 << 20, reads).unwrap();
        for read in [groups.len(), 0] {
            let mut output = vec![0; expected.len()];
            assert_eq!(
                store.fetch(&windows, &mut output).unwrap(),
                Fetched {
                    groups: 2 * TEXT.len(),
                    read
                }
            );
            assert_eq!(output, expected, "{reads:?}");
        }
        assert_eq!(
            store.fetch(&[], &mut []).unwrap(),
            Fetched { groups: 0, read: 0 }
        );
    }
}

#[test]
fn a_full_cache_drops_the_groups_unused_for_longest() {
    let (_files, directory) = files(&TEXT);
    let ngram = bind(&directory).unwrap().trunk.ngram;
    // The smallest cache is one set of eight groups, the ones of four tokens.
    let mut store = RowStore::open(&directory, &ngram, 0, Reads::default()).unwrap();
    let mut fetch = |tokens: &[u32]| {
        let windows: Vec<_> = tokens
            .iter()
            .map(|&token| Window::START.then(token))
            .collect();
        let mut output = vec![0; tokens.len() * TOKEN_BYTES];
        let fetched = store.fetch(&windows, &mut output).unwrap();
        if tokens[0] == TEXT[0] {
            assert_eq!(output[..TOKEN_BYTES], expected(&ngram, &TEXT[..1]));
        }
        fetched.read
    };
    assert_eq!(fetch(&[11, 1, 2, 3]), 8);
    assert_eq!(fetch(&[11, 1, 2]), 0);
    assert_eq!(fetch(&[4]), 2);
    assert_eq!(fetch(&[11, 1, 2, 4]), 0);
    assert_eq!(fetch(&[3]), 2);
}

#[test]
fn a_table_that_ends_early_fails_the_fetch_and_the_next_one_works() {
    let (_files, directory) = files(&TEXT);
    let ngram = bind(&directory).unwrap().trunk.ngram;
    let mut store = RowStore::open(&directory, &ngram, 1 << 20, Reads::default()).unwrap();
    let part = &directory.parts[1];
    let file = OpenOptions::new().write(true).open(&part.path).unwrap();
    let mut output = vec![0; TEXT.len() * TOKEN_BYTES];
    file.set_len(part.data_offset).unwrap();
    let error = store.fetch(&windows(&TEXT), &mut output).unwrap_err();
    assert!(error.to_string().contains("n-gram table"), "{error}");
    file.set_len(part.bytes).unwrap();
    assert!(store.fetch(&windows(&TEXT), &mut output).unwrap().read > 0);
}

#[test]
fn unusable_settings_are_refused() {
    let (_files, directory) = files(&[]);
    let ngram = bind(&directory).unwrap().trunk.ngram;
    for (readers, block) in [(0, 4096), (1, 0), (1, 5000), (1, 32_768)] {
        assert!(RowStore::open(
            &directory,
            &ngram,
            0,
            Reads {
                readers,
                block,
                file_cache: false,
                sorted: true
            }
        )
        .is_err());
    }
}

/// Follows every slot of a pass back to the token that wrote it.
#[test]
fn each_row_reads_its_own_past() {
    let mut history = History::new(6);
    // What each slot holds: a token, or none before the text.
    let mut held = vec![None; History::slots(6)];
    let mut text: Vec<u32> = Vec::new();
    let mut numbers = Numbers(1);
    let mut token = 0;
    for _ in 0..200 {
        let count = 1 + numbers.next() as usize % 6;
        let parents: Vec<_> = (0..count)
            .map(|row| (numbers.next() as usize % (row + 1)).checked_sub(1))
            .collect();
        let slots = history.place(&parents);
        let mut paths: Vec<Vec<u32>> = Vec::new();
        for (row, parent) in parents.iter().enumerate() {
            token += 1;
            held[slots[row][3] as usize] = Some(token);
            let before = parent.map_or(text.clone(), |parent| paths[parent].clone());
            paths.push([before, vec![token]].concat());
        }
        for (path, slots) in paths.iter().zip(&slots) {
            for (tap, &slot) in slots.iter().enumerate() {
                let expected = path
                    .len()
                    .checked_sub(1 + 3 * (3 - tap))
                    .map(|index| path[index]);
                assert_eq!(held[slot as usize], expected);
            }
        }
        // Keeps the path to one row, or none.
        let mut kept = Vec::new();
        let mut row = (numbers.next() as usize % (count + 1)).checked_sub(1);
        if let Some(row) = row {
            text = paths[row].clone();
        }
        while let Some(index) = row {
            kept.insert(0, index);
            row = parents[index];
        }
        history.keep(kept);
    }
    assert!(text.len() > REACH);
    history.clear();
    assert_eq!(history.place(&[None])[0][..3], [0; 3]);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::*;
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::metal::{Device, View};
    use lwie_qwen4_metal::ngram::kernels::{Kernels, State, Tensors};
    use lwie_qwen4_metal::qwen4::STREAM_WIDTH;
    use lwie_qwen4_metal::reference::{Config, Reference};

    const WIDE: usize = STREAM_WIDTH as usize;
    const LIMIT: f64 = 1e-5;

    /// Values of about `size`, of either sign.
    fn random(numbers: &mut Numbers, count: usize, size: f32) -> Vec<f32> {
        (0..count)
            .map(|_| ((numbers.next() >> 40) as f32 / (1 << 23) as f32 - 1.0) * size)
            .collect()
    }

    /// Fills the dense tensors in the formats of the file, and gives their views.
    fn fill(device: &Device, directory: &Directory, ngram: &Ngram<'_>) -> Tensors {
        let mut numbers = Numbers(2);
        let mut tensor = |tensor: &Tensor, size: f32, shift: f32| -> View {
            let count = tensor.dimensions.iter().product::<u64>() as usize;
            let values = random(&mut numbers, count, size)
                .into_iter()
                .map(|value| value + shift);
            let bytes: Vec<u8> = match tensor.bytes as usize / count {
                4 => values.flat_map(f32::to_le_bytes).collect(),
                _ if tensor.name.contains("conv1d") => {
                    // F16 between 2^-3 and 2^-1, of either sign.
                    values
                        .flat_map(|value| {
                            ((0x3000 + (value.abs() * 2047.0) as u16)
                                | (u16::from(value < 0.0) << 15))
                                .to_le_bytes()
                        })
                        .collect()
                }
                _ => values
                    .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            };
            write(directory, tensor, 0, &bytes);
            device.buffer_of(&bytes).unwrap().whole()
        };
        Tensors {
            key: tensor(ngram.key, 0.05, 0.0),
            value: tensor(ngram.value, 0.05, 0.0),
            key_norm: tensor(ngram.key_norm, 0.3, 1.0),
            query_norm: tensor(ngram.query_norm, 0.3, 1.0),
            convolution: tensor(ngram.convolution, 1.0, 0.0),
            convolution_norm: tensor(ngram.convolution_norm, 0.3, 1.0),
        }
    }

    /// Runs passes that each follow `parents`, keeps the rows of `kept` and
    /// compares every row with the reference on the text up to it.
    #[test]
    fn chains_steps_and_trees_give_the_streams_of_the_reference() {
        let (files, directory) = files(&TEXT);
        let device = Device::open().unwrap();
        let (model, own) = (bind(&directory).unwrap(), bind(&directory).unwrap());
        let ngram = &model.trunk.ngram;
        let tensors = fill(&device, &directory, ngram);
        let paths = [files.first(), files.second()];
        let reference = Reference::new(
            Config::supported(&directory).unwrap(),
            own.trunk,
            own.prediction,
            &paths,
        )
        .unwrap();

        let before = random(&mut Numbers(3), TEXT.len() * WIDE, 2.0);
        let mut after = before.clone();
        reference.add_ngrams(&TEXT, &mut after).unwrap();
        let mut unchanged = Report::default();
        unchanged.compare("streams before the stage", LIMIT, &after, &before);
        assert!(!unchanged.passed());

        let kernels = Kernels::new(&device).unwrap();
        let mut store = RowStore::open(&directory, ngram, 1 << 20, Reads::default()).unwrap();
        let mut report = Report::default();
        // The rows of each pass, by their place in the text. A row twice in a pass
        // is a second branch, which the pass drops.
        let steps: Vec<Vec<usize>> = (0..TEXT.len()).map(|position| vec![position]).collect();
        let chain = vec![(0..TEXT.len()).collect()];
        let parts = vec![vec![0, 1, 2], (3..8).collect(), (8..14).collect()];
        let trees = vec![
            vec![0, 0, 1, 1, 2, 3, 4, 2, 3, 4],
            vec![5, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10, 11, 12, 13],
        ];
        for (name, passes) in [
            ("steps", steps),
            ("chain", chain),
            ("parts", parts),
            ("trees", trees),
        ] {
            let mut state = State::new(&device, 20).unwrap();
            let all = windows(&TEXT);
            for rows in passes {
                let count = rows.len();
                // The parent is the last earlier row with the token before.
                let parents: Vec<_> = rows
                    .iter()
                    .enumerate()
                    .map(|(row, &position)| {
                        (0..row).rev().find(|&other| rows[other] + 1 == position)
                    })
                    .collect();
                let wanted: Vec<_> = rows.iter().map(|&position| all[position]).collect();
                let take = |values: &[f32]| {
                    rows.iter()
                        .flat_map(|&position| values[position * WIDE..][..WIDE].to_vec())
                        .collect::<Vec<_>>()
                };
                // SAFETY: no command of this state is running.
                unsafe {
                    state.place(&parents);
                    let packed = state.packed.part(0, count * TOKEN_BYTES).unwrap();
                    store.fetch(&wanted, packed.bytes_mut()).unwrap();
                }
                let streams = device.buffer_of(&take(&before)).unwrap().whole();
                let mut command = device.command().unwrap();
                kernels.decode(&mut command, &state, count);
                command.barrier();
                kernels.products(&mut command, &tensors, &state, count);
                command.barrier();
                kernels.gate(&mut command, &tensors, &state, &streams, count);
                command.barrier();
                kernels.add(&mut command, &tensors, &state, &streams, count);
                command.commit().wait().unwrap();
                // SAFETY: the only command that uses the streams has ended.
                let found: Vec<f32> = unsafe { streams.read(0, count * WIDE) };
                report.compare(
                    format!("{name}, {count} rows from {}", rows[0]),
                    LIMIT,
                    &take(&after),
                    &found,
                );
                // Keeps the last branch.
                let mut kept = vec![count - 1];
                while let Some(parent) = parents[kept[0]] {
                    kept.insert(0, parent);
                }
                state.history.keep(kept);
            }
        }
        print!("{report}");
        assert!(report.passed(), "{report}");
    }
}
