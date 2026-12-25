use super::forms::chosen;
use super::time::{keep, median, read, Text, FIRST};
use super::trees::{pass, Kind};
use lwie_qwen4_metal::engine::{Engine, Form};
use lwie_qwen4_metal::expert_step::{ExpertStep, Form as Products, Options};
use std::error::Error;

/// Times of one pass, in milliseconds.
#[derive(Clone, Copy)]
struct Times {
    device: f64,
    total: f64,
}

/// Times trees whose dispatches start on what the ones before them have finished.
/// Every form runs the same passes, one after the other, with every expert in memory.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arms: Vec<_> = chosen(arguments, Form::default())?.into_iter().map(|(name, form)| (name, form, None)).collect();
    times(engine, text, arguments, &arms, &mut [])
}

/// Times the forms of the expert products in whole passes.
pub fn experts(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let usual = Products::default();
    let three = Products { narrow: true, wide: true, rounded: true, ..usual };
    let forms = [
        ("again", usual), ("narrow", Products { narrow: true, ..usual }), ("wide", Products { wide: true, ..usual }),
        ("narrow-wide", Products { narrow: true, wide: true, ..usual }), ("narrow-wide-rounded", three),
        ("with-lean", Products { lean: true, ..three }), ("with-ahead", Products { ahead: true, ..three }),
        ("with-both", Products { lean: true, ahead: true, ..three }),
    ];
    let mut steps = forms.iter().map(|&(_, form)| ExpertStep::new(engine.device(), &Options { form, ..Options::default() })).collect::<Result<Vec<_>, _>>()?;
    let mut arms = vec![("one", Form::default(), None)];
    arms.extend(forms.iter().enumerate().map(|(at, (name, _))| (*name, Form::default(), Some(at))));
    times(engine, text, arguments, &arms, &mut steps)
}

/// A name, the form of the engine and the expert step to use in place of its own.
type Arm = (&'static str, Form, Option<usize>);

fn times(engine: &mut Engine, text: &Text, arguments: &[String], arms: &[Arm], steps: &mut [ExpertStep]) -> Result<(), Box<dyn Error>> {
    let sizes = arguments.iter().position(|argument| argument == "--rows").map(|at| {
        arguments.get(at + 1).ok_or("--rows needs sizes")?.split(',').map(|size| Ok(size.parse()?)).collect::<Result<Vec<usize>, Box<dyn Error>>>()
    }).transpose()?.unwrap_or_else(|| vec![1, 2, 4, 8]);
    println!("rows\tarm\tpasses\tdevice\ttotal\tless device\tlower quarter\tupper quarter\tfirst half\tsecond half\tless total\trepeated");
    for rows in sizes {
        compare(engine, text, rows, arms, steps)?;
    }
    Ok(())
}

/// The differences are those from the first arm in the same pass, and the figures
/// their medians. A pass in which an arm reads an expert or runs again does not count.
fn compare(engine: &mut Engine, text: &Text, rows: usize, arms: &[Arm], steps: &mut [ExpertStep]) -> Result<(), Box<dyn Error>> {
    engine.form = Form::default();
    let mut session = engine.session()?;
    read(engine, &mut session, &text.tokens[..text.from])?;
    let mut found: Vec<Vec<Times>> = vec![Vec::new(); arms.len()];
    let mut repeated = vec![0; arms.len()];
    for index in 0..FIRST + text.passes {
        let own = pass(Kind::Tree, &text.tokens, &text.best, session.tokens() as usize, rows);
        // Brings the experts, and writes the recurrent state if it is time to.
        engine.form = Form::default();
        engine.verify(&mut session, &own.tokens, &own.parents)?;
        let mut times = vec![None; arms.len()];
        for turn in 0..arms.len() {
            // Each arm starts as often as the others, and follows either neighbour.
            let place = if index % 2 == 0 { turn } else { arms.len() - 1 - turn };
            let arm = (place + index / 2) % arms.len();
            keep(engine, &mut session, &[])?;
            engine.form = arms[arm].1;
            let step = arms[arm].2;
            if let Some(step) = step {
                engine.exchange_experts(&mut steps[step]);
            }
            let stepped = engine.verify(&mut session, &own.tokens, &own.parents);
            if let Some(step) = step {
                engine.exchange_experts(&mut steps[step]);
            }
            let stepped = stepped?;
            repeated[arm] += usize::from(stepped.repeated);
            if stepped.reads == 0 && !stepped.repeated {
                let device = stepped.times[stepped.times.len() - 1].end - stepped.times[0].start;
                times[arm] = Some(Times { device: 1e3 * device, total: 1e3 * stepped.total.as_secs_f64() });
            }
        }
        if let (true, Some(times)) = (index >= FIRST, times.into_iter().collect::<Option<Vec<_>>>()) {
            for (found, times) in found.iter_mut().zip(times) {
                found.push(times);
            }
        }
        keep(engine, &mut session, &own.kept)?;
    }
    engine.form = Form::default();
    if found[0].len() < 4 {
        return Err(format!("Only {} passes of {rows} rows had every expert in memory", found[0].len()).into());
    }
    for (arm, (name, ..)) in arms.iter().enumerate() {
        let less = |part: fn(&Times) -> f64| found[0].iter().zip(&found[arm]).map(|(first, own)| part(first) - part(own)).collect::<Vec<_>>();
        let device = less(|times| times.device);
        let (first, second) = device.split_at(device.len() / 2);
        let mut sorted = device.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        println!(
            "{rows}\t{name}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}",
            device.len(), median(found[arm].iter().map(|times| times.device).collect()), median(found[arm].iter().map(|times| times.total).collect()),
            median(device.clone()), sorted[sorted.len() / 4], sorted[sorted.len() * 3 / 4], median(first.to_vec()), median(second.to_vec()),
            median(less(|times| times.total)), repeated[arm],
        );
    }
    Ok(())
}
