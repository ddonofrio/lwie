use crate::profile;
use lwie_qwen4_metal::dense::Layout;
use lwie_qwen4_metal::draft::{Draft, Folder, Sizes};
use lwie_qwen4_metal::engine::{self, Engine};
use lwie_qwen4_metal::memory::{Limits, Parts, Plan, EXPERT_BYTES};
use lwie_qwen4_metal::metal::{energy, footprint, Device};
use lwie_qwen4_metal::model::Model;
use lwie_qwen4_metal::output::{penalties::Penalties, sampler::Settings, Scored};
use lwie_qwen4_metal::speculation::{
    read_prompt, Costs, Counts, Cycle as Recording, DFlash, Draws, Engine as Cycle, Generation,
    Guesser, Guesses, Joined, Nothing, Reply, Seeded, Shape, Share, Span, Spent, LONGEST, ROWS,
    SHORTEST,
};
use lwie_qwen4_metal::{gguf, prompt, qwen4};
use serde_json::{json, Value};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

type Outcome<T> = Result<T, Box<dyn Error>>;

/// Tokens that the store leaves room for.
const CONTEXT: u64 = 4096;

/// Cycles at the start of a reply that no figure counts, as in `splash-profile.md`.
const FIRST: usize = 64;

#[derive(Debug, Clone)]
struct Arm {
    name: String,
    cut: f64,
    children: usize,
    /// The most rows of a pass.
    rows: usize,
    lookup: Option<usize>,
    /// Copies from the start, before the text shows that it repeats.
    always: bool,
    repeatable: bool,
    /// Judges sampled guesses by the chances that fit temperature 0.
    unplaced: bool,
    /// Draws from the draft's own odds.
    sharp: bool,
    /// Checks every row that a tree has.
    wide: bool,
    profiled: bool,
    /// Leaves out the small reads of `--awake`.
    quiet: bool,
    /// The draft guesses from a leading range of the head and a list.
    listing: bool,
    /// It guesses from Splash's ranges. Without either, the temperature decides.
    ranging: bool,
}

impl Arm {
    fn read(name: &str) -> Outcome<Self> {
        let plain = name.trim_end_matches(['a', 'k', 'l', 'p', 'q', 'r', 's', 'w', 'z']);
        let has = |mark| name[plain.len()..].contains(mark);
        let (drawn, lookup) = plain
            .split_once('+')
            .map_or((plain, None), |(drawn, lookup)| (drawn, Some(lookup)));
        let (cut, children) = drawn
            .split_once('x')
            .ok_or_else(|| format!("{name} is no arm such as 0.95x4+3"))?;
        let (children, rows) = children
            .split_once('x')
            .map_or((children, None), |(children, rows)| (children, Some(rows)));
        let arm = Self {
            name: name.into(),
            cut: cut.parse()?,
            children: children.parse()?,
            rows: rows.map_or(Ok(ROWS), str::parse)?,
            lookup: lookup.map(str::parse).transpose()?,
            always: has('a'),
            repeatable: has('r'),
            unplaced: has('z'),
            sharp: has('s'),
            wide: has('w'),
            profiled: has('p'),
            listing: has('l'),
            ranging: has('k'),
            quiet: has('q'),
        };
        if !(arm.cut > 0.0 && arm.cut <= 1.0)
            || arm.children == 0
            || !(1..=ROWS).contains(&arm.rows)
        {
            return Err(format!(
                "{name} needs a cut above 0 and up to 1, a child, and 1 to {ROWS} rows"
            )
            .into());
        }
        if arm
            .lookup
            .is_some_and(|length| !(SHORTEST..=LONGEST).contains(&length))
        {
            return Err(format!("{name} needs a match of {SHORTEST} to {LONGEST} tokens").into());
        }
        if arm.listing && arm.ranging {
            return Err(format!("{name}: a draft guesses from a list or from the ranges").into());
        }
        Ok(arm)
    }
}

struct Options(Vec<String>);

impl Options {
    fn text(&self, name: &str) -> Outcome<Option<&str>> {
        let Some(at) = self.0.iter().position(|own| own == name) else {
            return Ok(None);
        };
        Ok(Some(
            self.0
                .get(at + 1)
                .ok_or_else(|| format!("{name} needs a value"))?,
        ))
    }

    fn number<T: std::str::FromStr>(&self, name: &str) -> Outcome<Option<T>>
    where
        T::Err: Error + 'static,
    {
        Ok(self.text(name)?.map(str::parse).transpose()?)
    }

    /// Refuses a misspelled option, which would otherwise measure the default.
    fn validate(&self) -> Outcome<()> {
        const NAMES: [&str; 17] = [
            "--temperature",
            "--seed",
            "--arms",
            "--visits",
            "--slots",
            "--image-reserve",
            "--row",
            "--rate",
            "--stops",
            "--prompts",
            "--check",
            "--registers",
            "--replays",
            "--uses",
            "--learn",
            "--awake",
            "--repeat",
        ];
        let mut place = 0;
        while let Some(name) = self.0.get(place) {
            if !NAMES.contains(&name.as_str()) {
                return Err(format!("Unknown option {name}").into());
            }
            place += if ["--check", "--registers", "--learn"].contains(&name.as_str()) {
                1
            } else {
                2
            };
        }
        Ok(())
    }
}

/// A pass that the loop chose. `plain_step score` can replay it over another text.
struct Pass {
    /// For each row the one it follows, or -1 for the first.
    parents: Vec<i64>,
    /// The rows whose tokens joined the text.
    kept: Vec<usize>,
    missing: u64,
    /// The rows that the pass was encoded for.
    size: usize,
    /// The whole cycle, from the start of its draft to the start of the next one.
    milliseconds: f64,
}

/// An engine of the loop that notes its passes.
struct Recorded<E> {
    engine: E,
    size: usize,
    began: Instant,
    passes: Vec<Pass>,
}

impl<E: Cycle> Recorded<E> {
    /// Ends a cycle.
    fn note(&mut self, kept: &[usize]) {
        let now = Instant::now();
        if let Some(pass) = self.passes.last_mut() {
            pass.kept = kept.to_vec();
            pass.milliseconds = (now - self.began).as_secs_f64() * 1e3;
        }
        self.began = now;
    }
}

impl<E: Cycle> Cycle for Recorded<E> {
    fn begin(&mut self) -> io::Result<()> {
        self.engine.begin()
    }

    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        self.note(kept);
        self.engine.draft(text, kept)
    }

    fn prepare(&mut self, size: usize) -> io::Result<()> {
        self.size = size;
        self.engine.prepare(size)
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        self.engine.guesses()
    }

    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()> {
        let parents_or_first = parents
            .iter()
            .map(|parent| parent.map_or(-1, |row| row as i64))
            .collect();
        self.passes.push(Pass {
            parents: parents_or_first,
            kept: Vec::new(),
            missing: 0,
            size: self.size,
            milliseconds: 0.0,
        });
        self.engine.verify(tokens, parents)
    }

    fn finish(&mut self) -> io::Result<u64> {
        let missing = self.engine.finish()?;
        self.passes.last_mut().expect("a pass was started").missing = missing;
        Ok(missing)
    }

    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        self.engine.odds(row)
    }

    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        self.note(kept);
        self.engine.settle(kept)
    }
}

/// What every reply of a run shares.
struct Setting {
    sampler: Settings,
    /// Of the text that a reply already has. The draft does not know them.
    penalties: Penalties,
    seed: u64,
    count: usize,
    costs: Costs,
    stops: Vec<u32>,
    /// How to read a prompt, or none for plain steps.
    options: Option<prompt::Options>,
}

struct Done {
    text: Vec<u32>,
    counts: Counts,
    spent: Spent,
    passes: Vec<Pass>,
    /// Empty without a profile.
    cycles: Vec<Recording>,
    prompt: f64,
    seconds: f64,
}

pub fn main() -> Outcome<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, folder, sequences, count, rest @ ..] = arguments.as_slice() else {
        return Err("Pass the first file of the model, the draft or `none`, a file of sequences and a count of tokens".into());
    };
    let options = Options(rest.to_vec());
    options.validate()?;
    let mut prompts = fs::read_to_string(sequences)?
        .lines()
        .map(|line| line.split_whitespace().map(str::parse).collect())
        .collect::<Result<Vec<Vec<u32>>, _>>()?;
    if prompts.is_empty() || prompts.iter().any(Vec::is_empty) {
        return Err("Every sequence needs a token".into());
    }
    if let Some(list) = options.text("--prompts")? {
        let lengths = list
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        if lengths.len() != prompts.len()
            || lengths
                .iter()
                .zip(&prompts)
                .any(|(&length, prompt)| length == 0 || length > prompt.len())
        {
            return Err("--prompts needs a length within each sequence".into());
        }
        prompts
            .iter_mut()
            .zip(lengths)
            .for_each(|(prompt, length)| prompt.truncate(length));
    }
    let named = |name: &str| options.0.iter().any(|option| option == name);
    let (check, registers) = (named("--check"), named("--registers"));
    let setting = Setting {
        sampler: Settings {
            temperature: options.number("--temperature")?.unwrap_or(1.0),
            ..Settings::LAUNCH
        },
        penalties: Penalties {
            repetition: options.number("--repeat")?.unwrap_or(1.0),
            ..Penalties::NONE
        },
        seed: options.number("--seed")?.unwrap_or_else(fresh_seed),
        count: count.parse()?,
        costs: Costs {
            rate: options.number("--rate")?.unwrap_or(Costs::MEASURED.rate),
            ..options
                .number("--row")?
                .map_or(Costs::MEASURED, |row| Costs::line(row, 0.0))
        },
        stops: options.text("--stops")?.map_or(Ok(Vec::new()), |list| {
            list.split(',').map(str::parse).collect()
        })?,
        // The prompt pass has only the kernels of the matrix units.
        options: (!registers).then(prompt::Options::default),
    };
    if setting.count == 0 {
        return Err("A reply needs a token".into());
    }
    if check && setting.sampler.temperature != 0.0 {
        return Err("--check needs --temperature 0".into());
    }
    if check && setting.penalties != Penalties::NONE {
        return Err("--check compares with plain steps, which take no --repeat".into());
    }
    if named("--learn") && options.text("--uses")?.is_none() {
        return Err("--learn needs --uses, the file that it writes".into());
    }
    let arms = options
        .text("--arms")?
        .unwrap_or("1x4")
        .split(',')
        .map(Arm::read)
        .collect::<Outcome<Vec<_>>>()?;
    let visits: usize = options.number("--visits")?.unwrap_or(1);
    let measured = FIRST..FIRST + options.number("--replays")?.unwrap_or(128);

    let start = Instant::now();
    let folder = if folder == "none" {
        None
    } else {
        Some(Folder::open(Path::new(folder))?)
    };
    let directory = gguf::open(Path::new(path))?;
    let streams = ["--stream-embedding", "--stream-draft"].map(named);
    let mut parts =
        Parts::planned(Layout::with(&qwen4::bind(&directory)?.trunk, streams[0]).total());
    parts.draft = folder
        .as_ref()
        .map_or(0, |folder| Sizes::of_plan(folder, streams[1]));
    let plan = plan(
        parts,
        options.number("--image-reserve")?,
        options.number("--slots")?,
        streams,
    )?;
    let mut model = Model::load(directory, plan)?;
    if let Some(folder) = &folder {
        model.add_draft(folder)?;
    }
    let (device, mut draft) = (model.device.clone(), model.draft.take());
    let mut settings = engine::Settings {
        registers,
        uses: options.text("--uses")?.map(PathBuf::from),
        ..Default::default()
    };
    if let Some(every) = options.number("--awake")? {
        settings.awake = (every > 0).then(|| Duration::from_micros(every));
    }
    let awake = settings.awake;
    let mut engine = Engine::load(model, CONTEXT, settings)?;
    eprintln!(
        "Loaded in {:.1} s: {} expert slots, {:?}, {} bytes left for images",
        start.elapsed().as_secs_f64(),
        engine.slots(),
        engine.experts().mechanism(),
        plan.limits.image_reserve,
    );

    if let Some(start) = engine.uses_at_start() {
        eprintln!(
            "The file of uses named {} experts{}",
            start.experts,
            start
                .refused
                .as_ref()
                .map_or(String::new(), |why| format!(": {why}"))
        );
    }

    for (index, prompt) in prompts.iter().enumerate() {
        let mut profiles = Vec::new();
        for visit in 0..visits {
            // Every second visit goes back, so a drift of the machine cancels.
            let order: Vec<_> = if visit % 2 == 0 {
                arms.iter().collect()
            } else {
                arms.iter().rev().collect()
            };
            let seed = setting.seed.wrapping_add(visit as u64);
            for arm in order {
                let before = engine.counters();
                engine.set_awake(awake.filter(|_| !arm.quiet))?;
                let (began, joules) = (SystemTime::now(), energy()?);
                let done = match &mut draft {
                    Some(draft) => reply(
                        &device,
                        &mut engine,
                        guesser(draft, arm, setting.sampler.temperature),
                        prompt,
                        arm,
                        &setting,
                        seed,
                    )?,
                    None => reply(&device, &mut engine, Nothing, prompt, arm, &setting, seed)?,
                };
                let (joules, ended) = (energy()? - joules, SystemTime::now());
                eprintln!("The process took {joules:.3} J for the reply");
                let experts = format!("{before:?} to {:?}", engine.counters());
                if named("--learn") {
                    let start = Instant::now();
                    engine.end_reply()?;
                    eprintln!(
                        "Gave the uses of the reply away in {:.3} ms",
                        start.elapsed().as_secs_f64() * 1e3
                    );
                }
                let checked = if check {
                    Some(compare(&mut engine, &done.text, prompt.len())?)
                } else {
                    None
                };
                let own = json!({ "prompt": index, "visit": visit, "seed": seed, "arm": arm.name, "registers": registers, "experts": experts, "footprint": footprint()?,
                    "joules": joules, "began": epoch(began)?, "ended": epoch(ended)? });
                println!("{}", line(own, &done, prompt.len(), checked));
                eprintln!(
                    "prompt {index}, visit {visit}, {}: {:.1} tokens/s, {:.2} tokens and {:.2} ms a cycle", arm.name,
                    done.counts.tokens as f64 / done.seconds, per(&done.counts, done.counts.tokens as f64),
                    per(&done.counts, done.seconds * 1e3),
                );
                if arm.profiled {
                    profiles.push((visit, arm, done.cycles));
                }
            }
        }
        // They bring experts of this text into memory, so they come after every reply.
        for (visit, arm, cycles) in profiles {
            let replayed = match &mut draft {
                Some(draft) => profile::replay(
                    &device,
                    &mut engine,
                    guesser(draft, arm, setting.sampler.temperature),
                    prompt,
                    &cycles,
                    measured.clone(),
                    arm.wide,
                )?,
                None => profile::replay(
                    &device,
                    &mut engine,
                    Nothing,
                    prompt,
                    &cycles,
                    measured.clone(),
                    arm.wide,
                )?,
            };
            println!(
                "{}",
                json!({ "prompt": index, "visit": visit, "arm": arm.name, "replays": replayed })
            );
        }
    }
    eprintln!(
        "Footprint {} bytes, buffers {} bytes",
        footprint()?,
        device.buffers()
    );
    Ok(())
}

/// Seconds since 1970, to find a reply in the log of `system_power.py`.
fn epoch(time: SystemTime) -> Outcome<f64> {
    Ok(time.duration_since(SystemTime::UNIX_EPOCH)?.as_secs_f64())
}

/// A number that no other run has: the standard library keys each hasher at random.
/// 53 bits, so that a program that keeps numbers as doubles gives the same seed back.
fn fresh_seed() -> u64 {
    RandomState::new().build_hasher().finish() >> 11
}

fn per(counts: &Counts, value: f64) -> f64 {
    value / counts.cycles.max(1) as f64
}

/// The plan, with the reserve for images moved until the store has `slots`.
fn plan(
    parts: Parts,
    reserve: Option<u64>,
    slots: Option<u64>,
    [stream_embedding, stream_draft]: [bool; 2],
) -> Outcome<Plan> {
    let mut limits = Limits {
        stream_embedding,
        stream_draft,
        ..Limits::default()
    };
    limits.image_reserve = reserve.unwrap_or(limits.image_reserve);
    let first = Plan::new(limits, parts)?;
    let Some(slots) = slots else { return Ok(first) };
    let mut found = first;
    // The plan can stop at fewer slots than there is room for, so one move is not always enough.
    for _ in 0..2 {
        let own = found.slots(CONTEXT);
        limits.image_reserve = if slots <= own {
            limits.image_reserve + (own - slots) * EXPERT_BYTES
        } else {
            limits
                .image_reserve
                .checked_sub((slots - own) * EXPERT_BYTES)
                .ok_or("The memory ceiling does not hold these slots")?
        };
        found = Plan::new(limits, parts)?;
    }
    if found.slots(CONTEXT) != slots {
        return Err(format!(
            "The plan gives {} slots in place of {slots}",
            found.slots(CONTEXT)
        )
        .into());
    }
    Ok(found)
}

fn guesser<'a>(draft: &'a mut Draft, arm: &Arm, temperature: f64) -> DFlash<'a> {
    match (arm.listing, arm.ranging) {
        (true, _) => DFlash::with_list(draft),
        (_, true) => DFlash::with_ranges(draft),
        _ => DFlash::new(draft, temperature),
    }
}

fn reply(
    device: &Device,
    engine: &mut Engine,
    mut guesser: impl Guesser,
    prompt: &[u32],
    arm: &Arm,
    setting: &Setting,
    seed: u64,
) -> Outcome<Done> {
    let mut draws = Seeded::new(seed);
    let start = Instant::now();
    let mut session = engine.session()?;
    engine.penalize(&mut session, setting.penalties, prompt)?;
    let best = read_prompt(
        device,
        engine,
        &mut session,
        &mut guesser,
        prompt,
        setting.options.as_ref(),
        &[],
    )?;
    let odds = setting.sampler.odds(&best)?;
    let first = odds[draws.pick(&odds.iter().map(|share| share.odds).collect::<Vec<_>>())].id;
    let prompted = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let usual = Shape::new(setting.sampler.temperature);
    let shape = Shape {
        cut: arm.cut,
        children: arm.children,
        rows: arm.rows,
        lookup: arm.lookup,
        trust: if arm.always { 0.0 } else { usual.trust },
        by_place: !arm.unplaced,
        flat: if arm.sharp { 1.0 } else { usual.flat },
        ..usual
    };
    // Rows that cost nothing are all worth their time.
    let costs = if arm.wide {
        Costs::line(0.0, setting.costs.rate)
    } else {
        setting.costs
    };
    let asked = Reply {
        shape,
        costs,
        repeatable: arm.repeatable || arm.wide,
        tokens: setting.count - 1,
        stops: setting.stops.clone(),
    };
    let mut joined = Joined::new(device, engine, &mut session, guesser, setting.sampler)?;
    if arm.profiled {
        joined.record();
    }
    let joined = Recorded {
        engine: joined,
        size: 0,
        began: Instant::now(),
        passes: Vec::with_capacity(setting.count),
    };
    let mut generation = Generation::start(joined, [prompt, &[first]].concat(), asked, draws)?;
    while generation.next_tokens()?.is_some() {}
    let seconds = start.elapsed().as_secs_f64();
    let (
        Recorded {
            engine: joined,
            passes,
            ..
        },
        text,
        counts,
    ) = generation.end()?;
    Ok(Done {
        text,
        counts,
        spent: joined.spent(),
        passes,
        cycles: joined.cycles(),
        prompt: prompted,
        seconds,
    })
}

/// The reply beside plain steps that read it. `differing` has the positions where they
/// take another token, with the scores that they give to both.
///
/// A tree sums in another order than plain steps, so its last bits differ and a token
/// that is nearly tied can change. `control` shows how much that alone does: plain
/// steps that write the recurrent state after every token sum in a third order. Its
/// scores are also those of the first plain steps.
fn compare(engine: &mut Engine, text: &[u32], prompt: usize) -> Outcome<Value> {
    let form = engine.form;
    engine.form.scored = Scored::All;
    let mut session = engine.session()?;
    let (mut plain, mut differing) = (Vec::with_capacity(text.len()), Vec::new());
    for (position, pair) in (1..).zip(text.windows(2)) {
        let best = engine.step(&mut session, pair[0])?.best;
        if position >= prompt && best[0].id != pair[1] {
            differing.push(json!({
                "position": position, "plain": best[0].id, "plain_score": best[0].score,
                "reply": pair[1], "reply_score": engine.scores()[pair[1] as usize],
            }));
        }
        plain.push(best);
    }

    engine.form.patience = 0;
    let mut session = engine.session()?;
    let (mut control, mut shift) = (Vec::new(), 0.0_f32);
    for (position, (&token, plain)) in (1..).zip(text.iter().zip(&plain)) {
        let best = engine.step(&mut session, token)?.best[0];
        if position < prompt {
            continue;
        }
        if best.id != plain[0].id {
            // The plain steps keep the best scores only.
            let score = plain
                .iter()
                .find(|one| one.id == best.id)
                .map(|one| one.score);
            control.push(json!({
                "position": position, "plain": plain[0].id, "plain_score": plain[0].score, "control": best.id, "control_score": score,
            }));
        }
        let scores = engine.scores();
        shift = plain
            .iter()
            .map(|one| (scores[one.id as usize] - one.score).abs())
            .fold(shift, f32::max);
    }
    engine.form = form;
    Ok(
        json!({ "differing": differing, "control": { "differing": control, "largest_shift": shift } }),
    )
}

/// A recorded cycle. Its times are in milliseconds from its start.
fn timeline(cycle: &Recording) -> Value {
    let from = cycle.span.0;
    let time = |at: f64| ((at - from) * 1e6).round() / 1e3;
    let spans = |spans: &[Span]| {
        spans
            .iter()
            .map(|span| [time(span.0), time(span.1)])
            .collect::<Vec<_>>()
    };
    json!({
        "time": time(cycle.span.1), "rows": cycle.tokens.len(), "kept": cycle.kept.len(),
        "missing": cycle.missing, "waits": cycle.waits, "lost": cycle.lost, "fetch": cycle.fetch * 1e3,
        "draft": spans(&cycle.draft), "pass": spans(&cycle.pass), "served": spans(&cycle.served),
        "host": cycle.host.iter().map(|(doing, span)| json!([doing.name(), time(span.0), time(span.1)])).collect::<Vec<_>>(),
    })
}

fn line(mut own: Value, done: &Done, prompt: usize, checked: Option<Value>) -> Value {
    let Done { counts, spent, .. } = done;
    let more = json!({
        "prompt_tokens": prompt, "prompt_seconds": done.prompt,
        // Without the first token, which the prompt gives.
        "seconds": done.seconds, "tokens_per_second": counts.tokens as f64 / done.seconds,
        "cycles": counts.cycles, "tokens": counts.tokens, "rows": counts.rows, "pass_rows": counts.pass_rows,
        "kept": counts.kept, "matches": counts.matches, "copied": counts.copied, "missing_experts": counts.missing_experts,
        "draft_ms": per(counts, spent.draft * 1e3), "pass_ms": per(counts, spent.passes * 1e3),
        "encode_ms": per(counts, spent.encode * 1e3), "fetch_ms": per(counts, spent.fetch * 1e3),
        "device_ms": per(counts, spent.device * 1e3), "repeated": spent.repeated,
        "passes": done.passes.iter()
            .map(|pass| json!({
                "parents": pass.parents, "kept": pass.kept, "missing": pass.missing, "size": pass.size, "cycle_ms": pass.milliseconds,
            })).collect::<Vec<_>>(),
        "timeline": done.cycles.iter().map(timeline).collect::<Vec<_>>(),
        "reply": done.text[prompt..], "check": checked,
    });
    let own_map = own.as_object_mut().expect("an object");
    own_map.extend(more.as_object().expect("an object").clone());
    own
}
