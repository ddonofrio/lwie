use crate::trees::{pass, Kind};
use lwie_qwen4_metal::dense::Layout;
use lwie_qwen4_metal::draft::{Draft, Folder, Request, Sizes, Vocabulary};
use lwie_qwen4_metal::engine::{Engine, Placing, Session, Settings};
use lwie_qwen4_metal::memory::{Limits, Parts, Plan, SHORT_SAVING};
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::model::Model;
use lwie_qwen4_metal::qwen4::{self, LAYERS};
use lwie_qwen4_metal::gguf;
use std::{error::Error, fs, io, path::Path};

/// Tokens that the store leaves room for.
const CONTEXT: u64 = 4096;
/// Tokens that join the draft's window in a cycle.
const JOINED: usize = 3;
/// Rows of the block: as many as the tokens that a cycle gives, 2.7 to 3.1 on average.
const ROWS: [usize; 4] = [1, 2, 3, 5];
/// Passes that no figure counts.
const FIRST: usize = 10;

/// The block and where it stands. The first arm is the draft alone.
struct Arm {
    name: &'static str,
    block: bool,
    draft: bool,
    placing: Placing,
}

const fn arm(name: &'static str, block: bool, draft: bool, placing: Placing) -> Arm {
    Arm { name, block, draft, placing }
}

const ARMS: [Arm; 9] = [
    arm("draft", false, true, Placing::Before),
    arm("draft again", false, true, Placing::Before),
    arm("block", true, false, Placing::Before),
    arm("block, draft", true, true, Placing::Before),
    arm("draft, block", true, true, Placing::After),
    arm("shared from 0", true, true, Placing::Spread { from: 0, stride: 1 }),
    arm("shared from 4", true, true, Placing::Spread { from: 4, stride: 1 }),
    arm("shared, every 2nd", true, true, Placing::Spread { from: 4, stride: 2 }),
    arm("shared, every 4th", true, true, Placing::Spread { from: 4, stride: 4 }),
];

fn number(arguments: &[String], name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    let Some(at) = arguments.iter().position(|argument| argument == name) else { return Ok(default) };
    Ok(arguments.get(at + 1).ok_or_else(|| format!("{name} needs a value"))?.parse()?)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 { values[middle] } else { (values[middle - 1] + values[middle]) / 2.0 }
}

fn keep(engine: &Engine, session: &mut Session, kept: &[usize]) -> io::Result<()> {
    let mut command = engine.device().command()?;
    // SAFETY: the command ends here, before another pass.
    unsafe { engine.keep(&mut command, session, kept)? };
    command.commit().wait().map(|_| ())
}

fn read(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> io::Result<Vec<Vec<u32>>> {
    let mut best = Vec::with_capacity(tokens.len());
    for part in tokens.chunks(8) {
        let parents: Vec<_> = (0..part.len()).map(|row| row.checked_sub(1)).collect();
        let stepped = engine.verify(session, part, &parents)?;
        best.extend(stepped.best.iter().map(|row| row.iter().map(|one| one.id).collect()));
        keep(engine, session, &(0..part.len()).collect::<Vec<_>>())?;
    }
    Ok(best)
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, folder, sequences, rest @ ..] = arguments.as_slice() else {
        return Err("Pass the first file of the model, the folder of the draft and a file of sequences".into());
    };
    let line = number(rest, "--line", 0)?;
    let tokens = fs::read_to_string(sequences)?.lines().nth(line).ok_or_else(|| format!("There is no line {line}"))?
        .split_whitespace().map(str::parse).collect::<Result<Vec<u32>, _>>()?;
    let (from, passes) = (number(rest, "--from", 800)?, number(rest, "--passes", 60)?);
    let needed = from + (FIRST + passes) * Kind::Tree.kept(JOINED) + 1;
    if from < JOINED || passes < 2 || needed > tokens.len() {
        return Err(format!("{passes} passes from token {from} need {needed} tokens, and the text has {}", tokens.len()).into());
    }

    let folder = Folder::open(Path::new(folder))?;
    let directory = gguf::open(Path::new(path))?;
    // The memory of a load by the module.
    let limits = Limits { stream_embedding: true, stream_draft: true, short_saving: SHORT_SAVING, ..Limits::default() };
    let mut parts = Parts::planned(Layout::with(&qwen4::bind(&directory)?.trunk, true).total());
    parts.draft = Sizes::of_plan(&folder, true);
    let mut model = Model::load(directory, Plan::new(limits, parts)?)?;
    model.add_draft(&folder)?;
    let mut draft = model.draft.take().ok_or("The model has no draft")?;
    let mut settings = Settings::default();
    settings.experts.scratches = 2 * LAYERS;
    let mut engine = Engine::load(model, CONTEXT, settings)?;
    println!("# {} expert slots, {:?}", engine.slots(), engine.experts().mechanism());
    let mut session = engine.session()?;
    let best = read(&mut engine, &mut session, &tokens[..needed])?;
    drop(session);
    println!("draft\trows\tarm\tdispatches\tbarriers\tmedian ms\tmore than draft, median\tmean\tstandard error");
    // Odd texts take the draft's two forms in the other order.
    for listed in [line % 2 == 0, line % 2 == 1] {
        for rows in ROWS {
            compare(&mut engine, &mut draft, (&tokens, &best), (from, passes), rows, listed)?;
        }
    }
    println!("# Footprint {} bytes", footprint()?);
    Ok(())
}

/// Every pass runs each arm once, from another first arm and in turn forward and
/// backward, so each is compared with the draft of its own pass. The block is another
/// attention block of the trunk in each pass, so its weights come from memory. With
/// `listed` the draft guesses from its list, as when sampling, and without it from
/// Splash's ranges, as at temperature 0.
fn compare(
    engine: &mut Engine, draft: &mut Draft, (tokens, best): (&[u32], &[Vec<u32>]), (from, passes): (usize, usize), rows: usize, listed: bool,
) -> io::Result<()> {
    let (mut session, mut spare) = (engine.session()?, engine.session()?);
    read(engine, &mut session, &tokens[..from])?;
    let blocks = engine.attention_blocks();
    let mut times = vec![Vec::with_capacity(passes); ARMS.len()];
    let mut counts = [(0, 0); ARMS.len()];
    let (mut followed, mut whole) = (None, Vec::with_capacity(passes));
    for index in 0..FIRST + passes {
        let own = pass(Kind::Tree, tokens, best, session.tokens() as usize, rows);
        // The second time every expert is there.
        engine.verify(&mut session, &own.tokens, &own.parents)?;
        keep(engine, &mut session, &[])?;
        let stepped = engine.verify(&mut session, &own.tokens, &own.parents)?;
        if stepped.reads == 0 {
            let known = session.tokens() as usize;
            let joined: Vec<u32> = (0..JOINED as u32).collect();
            // SAFETY: every command of the draft has ended.
            unsafe { draft.prepare(&Request { token: tokens[known], known, rows: &joined, temperature: 0.0, cut: 1.0 })? };
            let text = &tokens[..=known];
            let span = if listed {
                let list = draft.list();
                list.go_on(text, followed);
                followed = Some(text.len());
                list.offer(stepped.best.iter().flatten().map(|candidate| candidate.id));
                let span = list.span();
                // SAFETY: as above.
                unsafe { draft.prepare_list() };
                span
            } else {
                Vocabulary::of(text).into()
            };
            let captures = session.captures().clone();
            let levels = draft.dispatches(&captures, JOINED, span);
            if index >= FIRST {
                whole.push(stepped.total.as_secs_f64() * 1e3);
            }
            for turn in 0..ARMS.len() {
                let place = if index % 2 == 0 { turn } else { ARMS.len() - 1 - turn };
                let at = (index / 2 + place) % ARMS.len();
                let arm = &ARMS[at];
                let block = arm.block.then(|| blocks[(index + turn) % blocks.len()]);
                let run = if arm.draft { levels.as_slice() } else { &[] };
                let time = engine.beside(&session, &mut spare, block, run, arm.placing)?;
                if index >= FIRST {
                    times[at].push((time.end - time.start) * 1e3);
                }
                counts[at] = (time.dispatches, time.barriers);
            }
        }
        keep(engine, &mut session, &own.kept)?;
    }
    let form = if listed { "list" } else { "ranges" };
    println!("# {form}, {rows} rows: {} of {passes} passes missed no expert", times[0].len());
    if times[0].len() < 2 {
        return Err(io::Error::other("Too few passes found every expert"));
    }
    for ((arm, own), (dispatches, barriers)) in ARMS.iter().zip(&times).zip(counts) {
        let more: Vec<_> = times[0].iter().zip(own).map(|(draft, own)| own - draft).collect();
        let count = more.len() as f64;
        let mean = more.iter().sum::<f64>() / count;
        let error = (more.iter().map(|one| (one - mean).powi(2)).sum::<f64>() / (count - 1.0) / count).sqrt();
        println!("{form}\t{rows}\t{}\t{dispatches}\t{barriers}\t{:.3}\t{:.3}\t{mean:.3}\t{error:.3}", arm.name, median(own.clone()), median(more));
    }
    println!("# {form}, {rows} rows: a pass takes {:.2} ms", median(whole));
    Ok(())
}
