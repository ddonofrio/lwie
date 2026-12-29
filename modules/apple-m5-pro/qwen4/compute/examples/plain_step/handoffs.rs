use super::run::number;
use super::time::{cases, mean, median, Cases, CYCLE};
use lwie_qwen4_metal::engine::{Engine, Form, Session, Stepped};
use lwie_qwen4_metal::metal::{footprint, memory_use, Times, BEAT};
use std::error::Error;
use std::io;
use std::process::Command;
use std::time::Duration;

/// Rows of the larger passes.
const ROWS: usize = 8;

/// What passes, in milliseconds, before a command starts on the device.
struct Handoff {
    /// The device had no command.
    empty: f64,
    /// From the end of the command before until the host committed this one.
    /// Negative if the host was early.
    commit: f64,
    /// From the commit until Metal began to schedule it, and that work.
    queue: f64,
    schedule: f64,
    /// From the end of the scheduling, or of the command before, to the start.
    start: f64,
    runs: f64,
}

impl Handoff {
    /// `before` ends with the last command that ran before `one`, if the step had any.
    fn new(before: Option<f64>, one: &Times) -> Self {
        let ready = before.map_or(one.scheduled, |end| end.max(one.scheduled));
        Self {
            empty: before.map_or(0.0, |end| (one.start - end).max(0.0)) * 1e3,
            commit: before.map_or(0.0, |end| one.committed - end) * 1e3,
            queue: (one.scheduling - one.committed) * 1e3,
            schedule: (one.scheduled - one.scheduling) * 1e3,
            start: (one.start - ready) * 1e3,
            runs: (one.end - one.start) * 1e3,
        }
    }
}

/// The parts of a pass that this program needs.
struct Ran {
    total: f64,
    times: Vec<Times>,
}

impl Ran {
    fn new<Best>(stepped: Stepped<Best>) -> Self {
        Self {
            total: stepped.total.as_secs_f64() * 1e3,
            times: stepped.times,
        }
    }
}

/// The commands of a pass by their place: the first, those that hold a route, and
/// those that the host commits right behind one.
fn sort(passes: &[Ran]) -> [(&'static str, Vec<Handoff>); 3] {
    let mut sorted = [
        ("first", Vec::new()),
        ("served", Vec::new()),
        ("behind", Vec::new()),
    ];
    for pass in passes {
        let mut before = None;
        for (index, one) in pass.times.iter().enumerate() {
            let place = if index == 0 { 0 } else { 2 - (index + 1) % 2 };
            sorted[place].1.push(Handoff::new(before, one));
            before = Some(before.map_or(one.end, |end: f64| end.max(one.end)));
        }
    }
    sorted
}

fn print(round: usize, arm: &str, passes: &[Ran]) {
    let totals: Vec<f64> = passes.iter().map(|pass| pass.total).collect();
    let (total, total_mean) = (median(totals.clone()), mean(totals.into_iter()));
    for (commands, handoffs) in sort(passes) {
        if handoffs.is_empty() {
            continue;
        }
        let of = |part: fn(&Handoff) -> f64| median(handoffs.iter().map(part).collect());
        println!(
            "{round}\t{arm}\t{commands}\t{}\t{total:.3}\t{total_mean:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
            handoffs.len() / passes.len(), of(|one| one.empty), of(|one| one.commit), of(|one| one.queue), of(|one| one.schedule),
            of(|one| one.start), of(|one| one.runs), mean(handoffs.iter().map(|one| one.empty)),
        );
    }
}

fn state(note: &str) -> io::Result<()> {
    println!("# {note}\tfootprint {}\t{:?}", footprint()?, memory_use()?);
    Ok(())
}

/// The processor time that this process has used, as the system prints it.
fn worked() -> io::Result<String> {
    let output = Command::new("ps")
        .args(["-o", "time=", "-p", &std::process::id().to_string()])
        .output()?;
    Ok(String::from_utf8_lossy(&output.stdout).trim().into())
}

/// Memory in use that does not compress.
fn noise(bytes: usize) -> Vec<u64> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..bytes / 8)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect()
}

/// The times of the first steps after a pause.
fn first_steps(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> io::Result<Vec<f64>> {
    tokens
        .iter()
        .take(4)
        .map(|&token| {
            engine
                .step(session, token)
                .map(|step| step.total.as_secs_f64() * 1e3)
        })
        .collect()
}

/// Reads the next `ROWS` tokens in one pass, which stay in the text.
fn chain(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> io::Result<Ran> {
    let parents: Vec<_> = (0..ROWS).map(|row| row.checked_sub(1)).collect();
    let ran = Ran::new(engine.verify(session, tokens, &parents)?);
    let mut command = engine.device().command()?;
    // SAFETY: the command ends before the next pass.
    unsafe { engine.keep(&mut command, session, &(0..ROWS).collect::<Vec<_>>())? };
    command.commit().wait()?;
    Ok(ran)
}

/// Milliseconds between two requests for residency, or zero for none.
const BEATS: [u64; 4] = [500, 1000, 1500, 0];

/// Times each part of the handoff between two commands, with the residency set on
/// the queue and without it, and with its memory kept through pauses or not, for
/// steps that the host serves, for the usual ones and for passes of eight rows.
/// Then it looks at the first steps after a pause, also while something else needs
/// memory.
pub fn run(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let (rounds, pause) = (
        number(arguments, "--rounds", 4)?,
        number(arguments, "--pause", 60)?,
    );
    let squeeze = number(arguments, "--squeeze", 0)?;
    let Cases {
        steps, repeated, ..
    } = cases(texts, number(arguments, "--line", 0)?, 100, arguments)?;
    // The passes of eight rows go on with the same tokens.
    let (start, cycle) = (repeated.len() - steps, &repeated[repeated.len() - CYCLE..]);
    let more: Vec<u32> = cycle.iter().copied().cycle().take(ROWS * steps).collect();
    let usual = Form {
        early: true,
        ..Form::default()
    };
    let host = Form {
        early: false,
        host_step: true,
        ..usual
    };
    let arms = [
        ("host-attached", host, true, false),
        ("host-named", host, false, false),
        ("host-attached-kept", host, true, true),
        ("host-named-kept", host, false, true),
        ("usual-attached", usual, true, false),
        ("usual-named", usual, false, false),
        ("usual-attached-kept", usual, true, true),
        ("usual-named-kept", usual, false, true),
    ];
    if engine.device().attach(false) || !engine.device().attach(true) {
        return Err("This machine has no residency set to take off the queue".into());
    }
    engine.form = usual;
    let before = |engine: &mut Engine| -> io::Result<Session> {
        let mut session = engine.session()?;
        for &token in &repeated[..start] {
            engine.step(&mut session, token)?;
        }
        Ok(session)
    };
    before(engine)?;
    state("start")?;
    println!("round\tarm\tcommands\tof a step\ttotal\ttotal mean\tempty\tcommit\tqueue\tschedule\tstart\truns\tempty mean");
    for round in 0..rounds {
        for turn in 0..arms.len() {
            // Odd rounds go the other way.
            let place = if round % 2 == 0 {
                turn
            } else {
                arms.len() - 1 - turn
            };
            let (name, form, attached, kept) = arms[(round / 2 + place) % arms.len()];
            engine.device().attach(attached);
            engine.device().keep_through_pauses(kept.then_some(BEAT));
            let mut session = before(engine)?;
            engine.form = form;
            let ran = repeated[start..]
                .iter()
                .map(|&token| engine.step(&mut session, token).map(Ran::new))
                .collect::<io::Result<Vec<_>>>();
            let rows = more
                .chunks(ROWS)
                .map(|tokens| chain(engine, &mut session, tokens))
                .collect::<io::Result<Vec<_>>>();
            engine.form = usual;
            print(round, name, &ran?);
            print(round, &format!("{name}-{ROWS}-rows"), &rows?);
            state(&format!("{round}\t{name}"))?;
        }
    }
    // How soon the system takes the memory back once the requests stop.
    engine.device().keep_through_pauses(None);
    for seconds in 0..10 {
        state(&format!("{seconds} s without a command or a request"))?;
        std::thread::sleep(Duration::from_secs(1));
    }
    engine.device().attach(true);
    for milliseconds in BEATS.into_iter().chain(BEATS.into_iter().rev()) {
        let beat = (milliseconds > 0).then(|| Duration::from_millis(milliseconds));
        engine.device().keep_through_pauses(beat);
        let mut session = before(engine)?;
        for seconds in [1, pause] {
            let worked_before = worked()?;
            std::thread::sleep(Duration::from_secs(seconds as u64));
            let worked = format!("{worked_before} to {}", worked()?);
            let first = first_steps(engine, &mut session, &repeated[start..])?;
            state(&format!("{seconds} s of pause, a request every {milliseconds} ms\tprocessor {worked}\tsteps after it {first:.3?}"))?;
        }
    }
    // This one can make swap grow, so it comes last.
    for milliseconds in BEATS {
        if squeeze == 0 {
            break;
        }
        engine
            .device()
            .keep_through_pauses((milliseconds > 0).then(|| Duration::from_millis(milliseconds)));
        let mut session = before(engine)?;
        let other = noise(squeeze << 30);
        std::thread::sleep(Duration::from_secs(10));
        state(&format!(
            "{squeeze} GiB in use beside the model, a request every {milliseconds} ms"
        ))?;
        let first = first_steps(engine, &mut session, &repeated[start..])?;
        state(&format!("the same\tsteps after 10 s {first:.3?}"))?;
        drop(std::hint::black_box(other));
        std::thread::sleep(Duration::from_secs(5));
        let first = first_steps(engine, &mut session, &repeated[start + 4..])?;
        state(&format!("given back for 5 s\tsteps after it {first:.3?}"))?;
    }
    engine.device().keep_through_pauses(Some(BEAT));
    Ok(())
}
