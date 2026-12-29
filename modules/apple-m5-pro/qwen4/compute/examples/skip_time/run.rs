use lwie_qwen4_metal::decode::to_bf16;
use lwie_qwen4_metal::dense::{Layout, Weights};
use lwie_qwen4_metal::dense_product::{
    arrange, matrices, prepare, Bits, Choice, Decode, DenseProducts, Kernel, Rows, Shape, MOST_ROWS,
};
use lwie_qwen4_metal::engine::Rounded;
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::metal::{footprint, Command, Device, Pipeline, View, HARDWARE};
use lwie_qwen4_metal::output::sampler::Settings;
use lwie_qwen4_metal::output::{
    parts, Candidate, Head, Scored, Selection, MOST_KEPT, MOST_SKIPPING,
};
use lwie_qwen4_metal::qwen4;
use std::collections::HashMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Outcome<T> = Result<T, Box<dyn Error>>;

const PASSES: [usize; 5] = [1, 2, 4, 8, 16];
/// Times of a visit after its unmeasured command. The visit is their median.
const REPEATS: usize = 3;
/// Rows that a visit takes in turn, those of a window for each command. The same
/// rows twice would find the low bits of their tokens in a cache.
const TURNS: usize = REPEATS + 1;
const KEEP: usize = Settings::LAUNCH.top_k;
const WIDTH: usize = qwen4::WIDTH as usize;
/// Bytes of the matrices that each command multiplies before the head: the last
/// ones of the blocks, each after the one before, as in a pass.
const BEFORE: usize = 300_000_000;
const WINDOWS: usize = 64;

/// Reads a span and computes nothing else. A group reads 32 KiB.
const READ: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void read_span(device const uint4 *words [[buffer(0)]], device uint *sums [[buffer(1)]],
                      constant uint &count [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = group * 2048 + lane; i < min(count, (group + 1) * 2048); i += 256) sum ^= words[i];
    if (sum.x == 0x9e3779b9u && sum.y == sum.z) sums[lane] = sum.w;
}";
const READ_BYTES: usize = 2048 * 16;

/// The recorded rows of one folder of the scalar reference.
struct Record {
    name: String,
    hidden: File,
    /// The best tokens of the reference, by the place of the row in `hidden.f32`.
    best: HashMap<usize, Vec<Candidate>>,
    /// Places whose row is recorded, in order.
    places: Vec<usize>,
}

impl Record {
    fn open(folder: &Path) -> Outcome<Self> {
        let lengths: Vec<usize> = fs::read_to_string(folder.join("sequences.txt"))?
            .lines()
            .map(|line| line.split_whitespace().count())
            .collect();
        let hidden = File::open(folder.join("hidden.f32"))?;
        if hidden.metadata()?.len() != (lengths.iter().sum::<usize>() * WIDTH * 4) as u64 {
            return Err(format!(
                "{}: hidden.f32 does not hold one row for each token",
                folder.display()
            )
            .into());
        }
        let mut best = HashMap::new();
        for line in fs::read_to_string(folder.join("top20.tsv"))?.lines() {
            let mut fields = line.split('\t');
            let mut number = || {
                fields
                    .next()
                    .ok_or("A line of top20.tsv is short")?
                    .parse::<usize>()
                    .map_err(Box::<dyn Error>::from)
            };
            let (sequence, prefix) = (number()?, number()?);
            let tokens = fields
                .map(|field| {
                    let (id, score) = field
                        .split_once(':')
                        .ok_or("A field of top20.tsv has no score")?;
                    Ok(Candidate {
                        id: id.parse()?,
                        score: score.parse()?,
                    })
                })
                .collect::<Outcome<Vec<_>>>()?;
            // The place of the first row of a sequence is the length of those before.
            best.insert(
                lengths[..sequence].iter().sum::<usize>() + prefix - 1,
                tokens,
            );
        }
        let mut places: Vec<_> = best.keys().copied().collect();
        places.sort_unstable();
        let name = folder.file_name().map_or_else(
            || folder.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        Ok(Self {
            name,
            hidden,
            best,
            places,
        })
    }

    /// The first places of `count` windows of `rows` consecutive rows, spread over
    /// the record and moved by `shift` of the step between two.
    fn windows(&self, rows: usize, count: usize, shift: f64) -> Vec<usize> {
        let starts: Vec<_> = self
            .places
            .windows(rows)
            .filter(|own| own[rows - 1] == own[0] + rows - 1)
            .map(|own| own[0])
            .collect();
        let step = starts.len() as f64 / count as f64;
        let mut chosen: Vec<_> = (0..count)
            .filter_map(|at| starts.get(((at as f64 + shift) * step) as usize).copied())
            .collect();
        chosen.dedup();
        chosen
    }

    fn rows(&mut self, first: usize, rows: usize) -> io::Result<Vec<f32>> {
        let mut bytes = vec![0; rows * WIDTH * 4];
        self.hidden
            .seek(SeekFrom::Start((first * WIDTH * 4) as u64))?;
        self.hidden.read_exact(&mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arm {
    /// Only the products that come before every arm.
    Nothing,
    /// The product with the whole head in the order of the other matrices, and the best
    /// 20. The same again for the noise.
    Tiles,
    Again,
    /// The head of the engine, and the same with an exact score for every token.
    Head,
    Every,
    /// `Tiles` and `Head` with the most tokens that a request can ask for.
    TilesMany,
    HeadMany,
    /// The product alone with this choice, over both parts or over the first.
    Product(Choice),
    /// The bytes of the whole head, and those of its first part.
    Read,
    ReadHigh,
}

impl Arm {
    fn name(self) -> String {
        match self {
            Self::Product(Choice {
                matrix,
                simds,
                parts,
                spread,
                ahead,
                direct,
                decode,
                bits,
                ..
            }) => format!(
                "{bits:?}-{}-{simds}-{parts}{}{}{}{}",
                if matrix { "matrix" } else { "lanes" },
                if spread { "-spread" } else { "" },
                if ahead > 0 {
                    format!("-ahead{ahead}")
                } else {
                    String::new()
                },
                if direct { "-direct" } else { "" },
                decode.suffix(),
            ),
            arm => format!("{arm:?}"),
        }
    }
}

struct Bench {
    device: Device,
    /// What runs before the head, with its rows.
    before: Vec<(Shape, View)>,
    products: DenseProducts,
    noise: View,
    spare: View,
    shape: Shape,
    /// In two parts, and in the order of the other matrices.
    matrix: View,
    tiles: View,
    kernels: HashMap<(Choice, usize), Kernel>,
    selection: Selection,
    scores: View,
    head: Head,
    read: Pipeline,
    /// The rows of each turn, in f32 and in BF16.
    hidden: Vec<[View; 2]>,
    best: View,
}

/// Whether the engine stores the rows of such a pass in BF16.
fn rounds(rows: usize) -> bool {
    rows >= Rounded::FASTEST.head
}

/// The choice of the module for all bits.
fn usual(shape: Shape, rows: usize) -> Choice {
    if rounds(rows) {
        Choice::over_bf16(shape, rows)
    } else {
        Choice::new(shape, rows)
    }
}

/// In short code over stored rows, and with tiles of 8 rows if `short`.
fn slim(choice: Choice, short: bool) -> Choice {
    Choice {
        direct: true,
        slim: true,
        short,
        ..choice.rounded()
    }
}

/// What the screen tries for a class of rows, over the parts that such a pass reads.
fn choices(shape: Shape, rows: usize) -> Vec<Choice> {
    let (lanes, units) = (Choice::lanes, Choice::units);
    let own: Vec<_> = if rows <= 2 {
        [
            lanes(8, 16).spread().ahead(2),
            lanes(4, 16).ahead(2),
            lanes(4, 16).spread().ahead(2),
            lanes(8, 8).ahead(2),
            lanes(8, 8).spread().ahead(2),
            lanes(8, 16).spread().ahead(1),
            lanes(4, 4).spread(),
        ]
        .into_iter()
        .flat_map(|choice| [choice, choice.decode(Decode::Mantissa)])
        .collect()
    } else {
        [
            units(4, 4),
            units(4, 4).spread(),
            units(8, 8).spread(),
            units(8, 4).spread(),
            units(4, 2).spread(),
        ]
        .into_iter()
        .flat_map(|choice| {
            [Decode::Mantissa, Decode::Subnormal].map(|decode| choice.decode(decode))
        })
        .flat_map(|choice| {
            [
                choice.rounded(),
                Choice {
                    direct: true,
                    ..choice.rounded()
                },
                slim(choice, false),
                slim(choice, true),
            ]
        })
        .collect()
    };
    let mut all = vec![
        Choice::estimating(shape, rows, rounds(rows)),
        usual(shape, rows).bits(Bits::Apart),
    ];
    // A pass that skips tokens estimates from the high bits, and a larger one reads both parts.
    let bits = if rows <= MOST_SKIPPING {
        Bits::High
    } else {
        Bits::Apart
    };
    all.extend(own.into_iter().map(|choice| choice.bits(bits)));
    let mut seen = Vec::new();
    all.retain(|choice| {
        choice.valid(shape) && choice.fits(shape, rows) && !seen.contains(choice) && {
            seen.push(*choice);
            true
        }
    });
    all
}

/// # Safety
/// No command reads the rows during the call.
unsafe fn write([exact, rounded]: &[View; 2], rows: &[f32]) {
    let halves: Vec<u16> = rows.iter().map(|&value| to_bf16(value)).collect();
    // SAFETY: the caller's promise.
    unsafe {
        exact.write(0, rows);
        rounded.write(0, &halves);
    }
}

impl Bench {
    /// GPU milliseconds of one command over the rows of a turn.
    fn command(&mut self, arm: Arm, rows: usize, turn: usize) -> io::Result<f64> {
        let mut command = self.device.command()?;
        for (shape, matrix) in &self.before {
            let input = Rows {
                view: &self.noise,
                stride: shape.inputs,
            };
            self.products.encode(
                &mut command,
                *shape,
                matrix,
                input,
                Rows {
                    view: &self.spare,
                    stride: shape.outputs,
                },
                rows,
            );
            command.barrier();
        }
        let rounded = rounds(rows);
        let hidden = Rows {
            view: &self.hidden[turn][usize::from(rounded)],
            stride: WIDTH,
        };
        let scores = Rows {
            view: &self.scores,
            stride: self.shape.outputs,
        };
        let read = |command: &mut Command, bytes: usize| {
            let count = bytes / 16;
            command.dispatch(
                &self.read,
                &[&self.matrix, &self.spare],
                &[count as u32],
                (count * 16).div_ceil(READ_BYTES),
            );
        };
        let keep = if matches!(arm, Arm::TilesMany | Arm::HeadMany) {
            MOST_KEPT
        } else {
            KEEP
        };
        match arm {
            Arm::Nothing => {}
            Arm::Tiles | Arm::Again | Arm::TilesMany => {
                self.kernels[&(usual(self.shape, rows), rows)].encode(
                    &mut command,
                    self.shape,
                    &self.tiles,
                    hidden,
                    scores,
                    None,
                    rows,
                );
                command.barrier();
                self.selection
                    .encode(&mut command, scores, None, keep, &self.best, rows);
            }
            Arm::Head | Arm::HeadMany => self.head.encode(
                &mut command,
                hidden,
                rounded,
                None,
                keep,
                &self.best,
                rows,
                Scored::Reachable,
            ),
            Arm::Every => self.head.encode(
                &mut command,
                hidden,
                rounded,
                None,
                keep,
                &self.best,
                rows,
                Scored::All,
            ),
            Arm::Product(choice) => self.kernels[&(choice, rows)].encode(
                &mut command,
                self.shape,
                &self.matrix,
                hidden,
                scores,
                None,
                rows,
            ),
            Arm::Read => read(&mut command, self.shape.bytes()),
            Arm::ReadHigh => read(
                &mut command,
                self.shape.outputs * WIDTH / 256 * parts::HIGH_BYTES,
            ),
        }
        let times = command.commit().wait()?;
        Ok((times.end - times.start) * 1e3)
    }

    fn visit(&mut self, arm: Arm, rows: usize) -> io::Result<f64> {
        self.command(arm, rows, 0)?;
        let mut times = (1..TURNS)
            .map(|turn| self.command(arm, rows, turn))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(median(&mut times))
    }

    /// Every arm on every window and the next ones of its record, in mirrored orders.
    /// A line of times for each window.
    fn rounds(
        &mut self,
        records: &mut [Record],
        windows: &[(usize, usize)],
        arms: &[Arm],
        rows: usize,
    ) -> io::Result<Vec<Vec<f64>>> {
        windows
            .iter()
            .enumerate()
            .map(|(round, &(record, first))| {
                let own: Vec<_> = windows
                    .iter()
                    .filter(|window| window.0 == record)
                    .map(|window| window.1)
                    .collect();
                if own.len() < TURNS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "{} has {} windows of {rows} rows, and a visit takes {TURNS}",
                            records[record].name,
                            own.len()
                        ),
                    ));
                }
                let place = own
                    .iter()
                    .position(|&other| other == first)
                    .expect("the window is one of its record");
                for (turn, hidden) in self.hidden.iter().enumerate() {
                    // SAFETY: every command has ended.
                    unsafe {
                        write(
                            hidden,
                            &records[record].rows(own[(place + turn) % own.len()], rows)?,
                        )
                    };
                }
                let mut order: Vec<_> = (0..arms.len()).collect();
                order.rotate_left(round / 2 % arms.len());
                if round % 2 == 1 {
                    order.reverse();
                }
                let mut times = vec![0.0; arms.len()];
                for arm in order {
                    times[arm] = self.visit(arms[arm], rows)?;
                }
                Ok(times)
            })
            .collect()
    }

    fn select(&mut self, arm: Arm, rows: usize) -> io::Result<Vec<Vec<Candidate>>> {
        self.command(arm, rows, 0)?;
        // SAFETY: the only command has ended.
        Ok((0..rows)
            .map(|row| unsafe { Selection::read(&self.best, KEEP, row) })
            .collect())
    }

    /// Compares the selection that skips with the same formula over every token, and
    /// both heads with the scalar reference.
    fn check(
        &mut self,
        records: &mut [Record],
        windows: &[(usize, usize)],
        rows: usize,
    ) -> Outcome<()> {
        let (mut found, mut scores) = ([Quality::default(), Quality::default()], Vec::new());
        for &(record, first) in windows {
            // SAFETY: every command has ended.
            unsafe { write(&self.hidden[0], &records[record].rows(first, rows)?) };
            let whole = self.select(Arm::Tiles, rows)?;
            let skipped = self.select(Arm::Head, rows)?;
            let some = self.head_scores(rows);
            let every = self.select(Arm::Every, rows)?;
            // A token that was skipped keeps its estimate, which hardly ever is its score.
            let all = self.head_scores(rows);
            let scored = (0..self.shape.outputs).filter(|token| {
                (0..rows).any(|row| some[row][*token].to_bits() == all[row][*token].to_bits())
            });
            scores.push(scored.count() as f64);
            if skipped != every {
                return Err(format!(
                    "{} from row {first}, {rows} rows: skipping changed the selection",
                    records[record].name
                )
                .into());
            }
            for (row, (whole, skipped)) in whole.iter().zip(&skipped).enumerate() {
                let expected = &records[record].best[&(first + row)];
                found[0].add(expected, whole)?;
                found[1].add(expected, skipped)?;
            }
        }
        for (name, quality) in ["tiles", "head"].iter().zip(found) {
            quality.print(name, rows);
        }
        let [middle, most] = [0.5, 0.9].map(|share| quantile(&mut scores, share));
        println!(
            "# check x{rows}: the same selection with and without skipping on {} passes, tokens scored in full: median {middle:.0}, p90 {most:.0}, most {:.0}",
            windows.len(), quantile(&mut scores, 1.0),
        );
        Ok(())
    }

    fn head_scores(&self, rows: usize) -> Vec<Vec<f32>> {
        // SAFETY: every command has ended.
        (0..rows)
            .map(|row| unsafe { self.head.scores(row) })
            .collect()
    }
}

/// How near selections are to those of the scalar reference.
#[derive(Default)]
struct Quality {
    rows: usize,
    first: usize,
    other: usize,
    overlap: f64,
    /// Over the tokens that both selections have.
    square: f64,
    largest: f64,
    shared: usize,
}

impl Quality {
    fn add(&mut self, expected: &[Candidate], found: &[Candidate]) -> io::Result<()> {
        self.rows += 1;
        self.first += usize::from(expected[0].id == found[0].id);
        let (a, b) = (
            Settings::LAUNCH.odds(expected)?,
            Settings::LAUNCH.odds(found)?,
        );
        self.overlap += a
            .iter()
            .map(|one| {
                b.iter()
                    .find(|other| other.id == one.id)
                    .map_or(0.0, |other| one.odds.min(other.odds))
            })
            .sum::<f64>();
        for one in expected {
            match found.iter().find(|other| other.id == one.id) {
                Some(other) => {
                    let error = f64::from(one.score - other.score).abs();
                    self.square += error * error;
                    self.largest = self.largest.max(error);
                    self.shared += 1;
                }
                None => self.other += 1,
            }
        }
        Ok(())
    }

    fn print(&self, name: &str, rows: usize) {
        println!(
            "# check x{rows} {name}: {} rows, {} same first tokens, {} of {} tokens differ, overlap {:.6}, score error {:.1e} mean {:.1e} largest",
            self.rows, self.first, self.other, self.rows * KEEP, self.overlap / self.rows as f64,
            (self.square / self.shared as f64).sqrt(), self.largest,
        );
    }
}

/// The value at a share of the sorted list, from 0 to 1.
fn quantile(values: &mut [f64], share: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let place = share * (values.len() - 1) as f64;
    let (low, part) = (place as usize, place.fract());
    values[low] + part * (values[(low + 1).min(values.len() - 1)] - values[low])
}

fn median(values: &mut [f64]) -> f64 {
    quantile(values, 0.5)
}

/// A line for each arm: what it adds to the command, and that against the whole
/// head in the same round. Both are medians with the tenth, the ninetieth and the
/// hundredth percentile.
fn print(kind: &str, rows: usize, name: &str, arms: &[Arm], times: &[&Vec<f64>]) {
    for (at, arm) in arms.iter().enumerate() {
        let mut own: Vec<_> = times.iter().map(|round| round[at] - round[0]).collect();
        let mut against: Vec<_> = times.iter().map(|round| round[at] - round[1]).collect();
        let slower = against
            .iter()
            .filter(|&&difference| difference > 0.0)
            .count();
        let parts = |values: &mut Vec<f64>, sign: bool| {
            [0.5, 0.1, 0.9, 1.0]
                .map(|share| {
                    let value = quantile(values, share);
                    if sign {
                        format!("{value:+.4}")
                    } else {
                        format!("{value:.4}")
                    }
                })
                .join("\t")
        };
        println!(
            "{kind}\t{rows}\t{name}\t{}\t{}\t{}\t{slower} of {}",
            arm.name(),
            parts(&mut own, false),
            parts(&mut against, true),
            times.len()
        );
    }
}

pub fn main() -> Outcome<()> {
    let (mut paths, mut count) = (Vec::new(), WINDOWS);
    for argument in std::env::args().skip(1) {
        match argument.strip_prefix("windows=") {
            Some(number) => count = number.parse()?,
            None => paths.push(PathBuf::from(argument)),
        }
    }
    let [path, folders @ ..] = paths.as_slice() else {
        return Err("Pass the first file of the model and the folders of the records".into());
    };
    if folders.is_empty() || count < 4 {
        return Err("The timing needs a record and at least four windows".into());
    }
    let mut records = folders
        .iter()
        .map(|folder| Record::open(folder))
        .collect::<Outcome<Vec<_>>>()?;
    let directory = gguf::open(path)?;
    let model = qwen4::bind(&directory)?;
    let (device, files) = (Device::open()?, ModelFiles::open(&directory)?);
    if device.name() != HARDWARE {
        return Err(format!(
            "The timing is for {HARDWARE}, and this is {}",
            device.name()
        )
        .into());
    }
    let weights = Weights::load(&device, &files, &Layout::new(&model.trunk))?;
    let (tensors, output) = (matrices(&model.trunk), model.trunk.output);
    let shape = Shape::of(output);
    // SAFETY: no command uses the weights yet.
    let stored = device
        .buffer_of::<u8>(&unsafe { weights.view(output)?.read(0, shape.bytes()) })?
        .whole();
    let (start, threads) = (
        Instant::now(),
        std::thread::available_parallelism().map_or(1, usize::from),
    );
    // SAFETY: as above.
    unsafe { arrange::arrange(shape.format, shape.inputs, stored.bytes_mut(), threads)? };
    println!(
        "# {} bytes arranged in {:.2} s",
        shape.bytes(),
        start.elapsed().as_secs_f64()
    );
    let (start, matrix) = (Instant::now(), weights.view(output)?.clone());
    // SAFETY: as above.
    unsafe { parts::prepare(&device, &matrix, shape.inputs)? };
    println!("# split in {:.2} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    // SAFETY: as above.
    let head = unsafe { Head::new(&device, &matrix, shape, MOST_ROWS, false)? };
    println!(
        "# norms and kernels in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    let others: Vec<_> = tensors
        .iter()
        .copied()
        .filter(|tensor| tensor.name != output.name)
        .collect();
    // SAFETY: as above.
    unsafe { prepare(&weights, &others)? };
    let compiled = PASSES.map(|rows| choices(shape, rows));
    let mut kernels = HashMap::new();
    for (&rows, own) in PASSES.iter().zip(&compiled) {
        for &choice in own.iter().chain([&usual(shape, rows)]) {
            kernels.insert(
                (choice, rows),
                Kernel::new(&device, shape, choice, rows, false)?,
            );
        }
    }

    let (mut before, mut bytes) = (Vec::new(), 0);
    for tensor in others.iter().rev() {
        if bytes >= BEFORE {
            break;
        }
        before.push((Shape::of(tensor), weights.view(tensor)?.clone()));
        bytes += tensor.bytes as usize;
    }
    before.reverse();
    println!(
        "# {} products over {bytes} bytes before the head",
        before.len()
    );
    let shapes: Vec<_> = before.iter().map(|(shape, _)| (*shape, false)).collect();
    let inputs = shapes
        .iter()
        .map(|(shape, _)| shape.inputs)
        .max()
        .unwrap_or(WIDTH);
    let outputs = shapes
        .iter()
        .map(|(shape, _)| shape.outputs)
        .max()
        .unwrap_or(WIDTH);
    let mut state = 1_u64;
    let noise: Vec<f32> = (0..MOST_ROWS * inputs)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect();
    let mut bench = Bench {
        products: DenseProducts::new(&device, &shapes)?,
        noise: device.buffer_of(&noise)?.whole(),
        spare: device
            .buffer(MOST_ROWS * outputs * size_of::<f32>())?
            .whole(),
        tiles: stored,
        selection: Selection::new(&device, shape.outputs, MOST_ROWS)?,
        scores: device
            .buffer(MOST_ROWS * shape.outputs * size_of::<f32>())?
            .whole(),
        read: device.library(READ, &[])?.pipeline("read_span", 256)?,
        hidden: (0..TURNS)
            .map(|_| {
                Ok([
                    device.buffer(MOST_ROWS * WIDTH * size_of::<f32>())?.whole(),
                    device.buffer(MOST_ROWS * WIDTH * size_of::<u16>())?.whole(),
                ])
            })
            .collect::<io::Result<_>>()?,
        best: device
            .buffer(Selection::bytes(MOST_KEPT, MOST_ROWS))?
            .whole(),
        before,
        shape,
        matrix,
        kernels,
        head,
        device,
    };

    let windows = |records: &[Record], rows, count: usize, shift| -> Vec<(usize, usize)> {
        let own: Vec<_> = records
            .iter()
            .map(|record| record.windows(rows, count.div_ceil(records.len()), shift))
            .collect();
        // The records take turns.
        (0..own.iter().map(Vec::len).max().unwrap_or(0))
            .flat_map(|at| {
                own.iter()
                    .enumerate()
                    .filter_map(move |(record, own)| own.get(at).map(|&first| (record, first)))
            })
            .collect()
    };
    for rows in PASSES {
        let own = windows(&records, rows, 4 * count, 0.25);
        bench.check(&mut records, &own, rows)?;
    }

    println!(
        "kind\trows\trecord\tarm\tadded_ms\tp10\tp90\tmost\tagainst_tiles\tp10\tp90\tmost\tslower"
    );
    for (rows, choices) in PASSES.into_iter().zip(compiled) {
        // The first windows compare the choices of the product, and the others the whole head.
        let own = windows(&records, rows, count / 4, 0.0);
        let arms: Vec<_> = [Arm::Nothing, Arm::Tiles, Arm::Again]
            .into_iter()
            .chain(choices.into_iter().map(Arm::Product))
            .collect();
        let times = bench.rounds(&mut records, &own, &arms, rows)?;
        print(
            "screen",
            rows,
            "all",
            &arms,
            &times.iter().collect::<Vec<_>>(),
        );

        let own = windows(&records, rows, count, 0.5);
        let arms = [
            Arm::Nothing,
            Arm::Tiles,
            Arm::Again,
            Arm::Head,
            Arm::TilesMany,
            Arm::HeadMany,
            Arm::Every,
            Arm::Product(Choice::estimating(shape, rows, rounds(rows))),
            Arm::Product(usual(shape, rows).bits(Bits::Apart)),
            Arm::Read,
            Arm::ReadHigh,
        ];
        let times = bench.rounds(&mut records, &own, &arms, rows)?;
        print(
            "time",
            rows,
            "all",
            &arms,
            &times.iter().collect::<Vec<_>>(),
        );
        for (at, record) in records.iter().enumerate() {
            let times: Vec<_> = times
                .iter()
                .zip(&own)
                .filter(|(_, (record, _))| *record == at)
                .map(|(times, _)| times)
                .collect();
            if !times.is_empty() {
                print("time", rows, &record.name, &arms[..4], &times);
            }
        }
    }
    println!("# footprint {}", footprint()?);
    Ok(())
}
