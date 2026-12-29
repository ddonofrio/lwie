use super::splash::Splash;
use lwie_qwen4_metal::decode::{from_bf16, to_bf16};
use lwie_qwen4_metal::metal::{Command, Device, Running, View, HARDWARE};
use lwie_qwen4_metal::prompt::attention::Ends;
use lwie_qwen4_metal::prompt::recurrent::{PromptState, StateForm, StateRows, Tuning};
use lwie_qwen4_metal::recurrent::{Recurrent, Weights};
use std::cell::RefCell;
use std::error::Error;
use std::io;

/// Values of a head, and the heads.
pub const HEAD: usize = 128;
pub const HEADS: usize = 32;
pub const KEY_HEADS: usize = 16;
pub const KEYS: usize = KEY_HEADS * HEAD;
pub const VALUES: usize = HEADS * HEAD;
/// Raw queries, keys and values, then the gates of the output.
const PROJECTED: usize = 2 * KEYS + 2 * VALUES;
/// Bytes of the tape before the rows of a chunk: it holds the last three raw rows.
const TAPE_BYTES: usize = 32 * (2 * KEYS + VALUES) * size_of::<f32>();
/// Recurrent blocks of the model, and chunks of a prompt of 4,096 tokens.
const MODEL_BLOCKS: usize = 30;
const PROMPT_ROWS: usize = 4096;
/// The most that the output rows of two forms may differ, as the root mean square of the
/// difference over that of the rows. Splash rounds the keys, the values and the exponent
/// of each decay to BF16.
const LIMIT: f64 = 0.02;

/// The products of a chunk and the weights of the step, all of them BF16 values.
pub struct Rows {
    pub count: usize,
    pub projected: Vec<f32>,
    pub gates: Vec<f32>,
    pub convolution: Vec<f32>,
    pub a: Vec<f32>,
    pub bias: Vec<f32>,
    pub norm: Vec<f32>,
}

impl Rows {
    /// Neighbours are alike, so that a key reads much of what the ones before it wrote,
    /// and the decays go from near one to fast ones.
    fn new(count: usize) -> Self {
        let near = |seed: usize, count: usize, base: f32, scale: f32| -> Vec<f32> {
            noise(seed, count)
                .map(|value| from_bf16(to_bf16(base + scale * value)))
                .collect()
        };
        let mut projected = near(0, count * PROJECTED, 0.0, 1.0);
        for at in PROJECTED..projected.len() {
            projected[at] = from_bf16(to_bf16(
                0.8 * projected[at - PROJECTED] + 0.6 * projected[at],
            ));
        }
        Self {
            count,
            projected,
            gates: near(1, count * 2 * HEADS, 0.0, 2.0),
            convolution: near(2, 4 * (2 * KEYS + VALUES), 0.2, 0.5),
            a: near(3, HEADS, -0.5, 0.4),
            bias: near(4, HEADS, -4.0, 4.0),
            norm: near(5, HEAD, 1.0, 0.25),
        }
    }
}

/// Values from -1 to 1.
fn noise(seed: usize, count: usize) -> impl Iterator<Item = f32> {
    let mut state = (seed as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (0..count).map(move |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1 << 23) as f32 - 1.0
    })
}

/// One of the engine's forms, with its memory.
struct Own {
    kernels: PromptState,
    rows: usize,
    weights: Weights,
    projected: View,
    gates: View,
    /// The queries with the keys, the values, the factors and the solved blocks.
    between: [View; 4],
    output: View,
}

impl Own {
    fn new(device: &Device, form: StateForm, tuning: Tuning, rows: &Rows) -> io::Result<Self> {
        let made = |values: &[f32]| device.buffer_of(values).map(|buffer| buffer.whole());
        let view = |bytes: usize| device.buffer(bytes.max(4)).map(|buffer| buffer.whole());
        let [pairs, values, factors, solved] = PromptState::bytes(form, rows.count);
        Ok(Self {
            kernels: PromptState::tuned(device, form, tuning)?,
            rows: rows.count,
            weights: Weights {
                convolution: made(&rows.convolution)?,
                a: made(&rows.a)?,
                bias: made(&rows.bias)?,
                norm: made(&rows.norm)?,
            },
            projected: if form.rounds() {
                let rounded: Vec<u16> =
                    rows.projected.iter().map(|&value| to_bf16(value)).collect();
                device.buffer_of(&rounded)?.whole()
            } else {
                made(&rows.projected)?
            },
            gates: made(&rows.gates)?,
            between: [view(pairs)?, view(values)?, view(factors)?, view(solved)?],
            output: view(rows.count * VALUES * 2)?,
        })
    }

    fn encode(
        &self,
        command: &mut Command,
        memory: &Memory,
        fresh: bool,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let [pairs, values, factors, solved] = &self.between;
        let last = if fresh {
            [u32::from(u8::MAX); 3]
        } else {
            [0, 1, 2]
        };
        self.kernels.encode(
            command,
            &StateRows {
                state: &memory.state,
                tape: &memory.tape,
                weights: &self.weights,
                projected: &self.projected,
                gates: &self.gates,
                pairs,
                values,
                factors,
                solved,
                output: &self.output,
            },
            &[self.rows as u32, fresh.into(), last[0], last[1], last[2]],
            self.rows,
            &[],
            ends,
        )
    }
}

enum Form {
    Own(Box<Own>),
    Splash(Box<Splash>),
}

impl Form {
    fn encode(
        &self,
        command: &mut Command,
        memory: &Memory,
        fresh: bool,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        match self {
            Self::Own(own) => own.encode(command, memory, fresh, ends),
            Self::Splash(splash) => splash.encode(command, &memory.state, ends),
        }
    }

    fn output(&self) -> &View {
        match self {
            Self::Own(own) => &own.output,
            Self::Splash(splash) => &splash.output,
        }
    }
}

/// The state of a recurrent block, empty at first.
struct Memory {
    state: View,
    tape: View,
}

impl Memory {
    fn new(device: &Device) -> io::Result<Self> {
        let empty = |bytes: usize| {
            device
                .buffer_of(&vec![0u8; bytes])
                .map(|buffer| buffer.whole())
        };
        Ok(Self {
            state: empty(Recurrent::STATE_BYTES)?,
            tape: empty(TAPE_BYTES)?,
        })
    }
}

/// The options after `--`.
fn option<'a>(arguments: &'a [String], name: &str) -> Result<Option<&'a str>, String> {
    let Some(place) = arguments.iter().position(|argument| argument == name) else {
        return Ok(None);
    };
    arguments
        .get(place + 1)
        .map(|value| Some(value.as_str()))
        .ok_or_else(|| format!("{name} needs a value"))
}

fn number(arguments: &[String], name: &str, default: usize) -> Result<usize, String> {
    option(arguments, name)?.map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| format!("{name} takes a number, not {value}"))
    })
}

/// The milliseconds of each stage of the chain, or of the whole in one command.
fn time(
    device: &Device,
    form: &Form,
    memories: &[Memory],
    apart: bool,
) -> io::Result<Vec<(&'static str, f64)>> {
    let sent: RefCell<Vec<(&'static str, Running)>> = RefCell::default();
    let ends = |command: &mut Command, stage: &'static str| {
        if apart {
            let stage = stage.trim_start_matches("recurrent step, ");
            let done = std::mem::replace(command, device.command()?);
            sent.borrow_mut().push((stage, done.commit()));
        }
        Ok(())
    };
    let mut command = device.command()?;
    let encoded = memories
        .iter()
        .try_for_each(|memory| form.encode(&mut command, memory, false, &ends));
    let mut sent = sent.into_inner();
    if !apart {
        sent.push(("whole", command.commit()));
    }
    let mut stages: Vec<(&'static str, f64)> = Vec::new();
    // A command can start before the one ahead of it has ended.
    let mut end = f64::NEG_INFINITY;
    for (stage, running) in sent {
        let times = running.wait()?;
        let spent = (times.end - times.start.max(end)).max(0.0) * 1e3;
        end = end.max(times.end);
        match stages.iter_mut().find(|(known, _)| *known == stage) {
            Some((_, sum)) => *sum += spent,
            None => stages.push((stage, spent)),
        }
    }
    encoded.map(|()| stages)
}

/// The output rows of a chunk over an empty state.
fn outputs(device: &Device, form: &Form, rows: usize) -> io::Result<Vec<f32>> {
    let memory = Memory::new(device)?;
    let mut command = device.command()?;
    form.encode(&mut command, &memory, true, &|_, _| Ok(()))?;
    command.commit().wait()?;
    // SAFETY: the command has ended.
    Ok(unsafe { form.output().read::<u16>(0, rows * VALUES) }
        .into_iter()
        .map(from_bf16)
        .collect())
}

/// The root mean square of the difference over that of the expected values.
fn away(expected: &[f32], found: &[f32]) -> f64 {
    let (mut difference, mut size) = (0.0, 0.0);
    for (&expected, &found) in expected.iter().zip(found) {
        difference += f64::from(expected - found).powi(2);
        size += f64::from(expected).powi(2);
    }
    (difference / size).sqrt()
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    const KNOWN: [&str; 5] = ["--splash", "--forms", "--rows", "--blocks", "--rounds"];
    if let Some(unknown) = arguments
        .iter()
        .step_by(2)
        .find(|name| !KNOWN.contains(&name.as_str()))
    {
        return Err(format!("Unknown option {unknown}. Options: {}", KNOWN.join(", ")).into());
    }
    let library = option(&arguments, "--splash")?;
    let names = option(&arguments, "--forms")?.unwrap_or(if library.is_some() {
        "sums,blocks,rounded,splash"
    } else {
        "sums,blocks,rounded"
    });
    let (count, blocks, rounds) = (
        number(&arguments, "--rows", 2048)?,
        number(&arguments, "--blocks", 30)?,
        number(&arguments, "--rounds", 8)?,
    );
    if count < 32 || !count.is_multiple_of(16) || blocks == 0 || rounds == 0 {
        return Err(
            "Pass at least 32 rows, a multiple of 16, and at least one block and one round".into(),
        );
    }
    let device = Device::open()?;
    if device.name() != HARDWARE {
        return Err(format!("{} has no matrix units", device.name()).into());
    }

    let rows = Rows::new(count);
    let forms = names.split(',').map(|name| {
        let tuned = |form, tuning| Ok::<_, Box<dyn Error>>(Form::Own(Box::new(Own::new(&device, form, tuning, &rows)?)));
        let own = |form| tuned(form, Tuning::USUAL);
        let form = match name {
            "rows" => own(StateForm::Rows)?,
            "sums" => own(StateForm::Sums)?,
            "pairs" => own(StateForm::Pairs)?,
            "blocks" => own(StateForm::Blocks)?,
            "rounded" => own(StateForm::Rounded)?,
            "joined" => own(StateForm::Joined)?,
            "splash" => Form::Splash(Box::new(Splash::new(&device, library.ok_or("Pass --splash with the path of splash.metallib")?, &rows)?)),
            other if other.starts_with("rounded-") => {
                let mut tuning = Tuning::USUAL;
                for part in other.split('-').skip(1) {
                    match part {
                        "fast" => tuning.fast = true,
                        "first" => tuning.first = true,
                        "stale" => tuning.fresh = 1 << 20,
                        "1" | "2" | "4" | "8" => tuning.walk = part.parse()?,
                        _ => return Err(format!("`rounded` takes -fast, -first, -stale, and -1, -2, -4 or -8, not -{part}").into()),
                    }
                }
                tuned(StateForm::Rounded, tuning)?
            }
            _ => return Err(format!("Unknown form {name}. There are rows, sums, pairs, blocks, rounded, joined and splash").into()),
        };
        Ok((name, form))
    }).collect::<Result<Vec<_>, Box<dyn Error>>>()?;

    // A kernel that does other work has no time to compare.
    let expected = outputs(&device, &forms[0].1, count)?;
    for (name, form) in &forms[1..] {
        let distance = away(&expected, &outputs(&device, form, count)?);
        println!(
            "# the output rows of {name} are {distance:.1e} from those of {}",
            forms[0].0
        );
        if distance.is_nan() || distance > LIMIT {
            return Err(format!("{name} gives other rows").into());
        }
    }

    let memories = (0..blocks)
        .map(|_| Memory::new(&device))
        .collect::<io::Result<Vec<_>>>()?;
    let scale = (PROMPT_ROWS * MODEL_BLOCKS) as f64 / (count * blocks) as f64;
    for apart in [false, true] {
        let mut found: Vec<Vec<(&str, Vec<f64>)>> = vec![Vec::new(); forms.len()];
        // The first round compiles and fills the caches.
        for round in 0..=rounds {
            let mut order: Vec<_> = (0..forms.len()).collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for index in order {
                let stages = time(&device, &forms[index].1, &memories, apart)?;
                if round == 0 {
                    found[index] = stages
                        .iter()
                        .map(|&(stage, _)| (stage, Vec::new()))
                        .collect();
                    continue;
                }
                for ((_, times), (_, spent)) in found[index].iter_mut().zip(stages) {
                    times.push(spent);
                }
            }
        }
        println!("form\tstage\tmedian ms\tleast\tmost\tms of a prompt of {PROMPT_ROWS} tokens");
        for ((name, _), stages) in forms.iter().zip(&mut found) {
            for (stage, times) in stages {
                times.sort_by(f64::total_cmp);
                let median = (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.0;
                println!(
                    "{name}\t{stage}\t{median:.2}\t{:.2}\t{:.2}\t{:.1}",
                    times[0],
                    times[times.len() - 1],
                    median * scale
                );
            }
        }
    }
    Ok(())
}
