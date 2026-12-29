use super::prompt::arm;
use super::replay::{chains, choices, replay, Pass, Shape};
use super::run::{number, option};
use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::dense_product::MOST_ROWS;
use lwie_qwen4_metal::engine::{Engine, Session};
use lwie_qwen4_metal::output::Scored;
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::reference::DRAFT_BLOCKS;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;
use std::time::Instant;

const WIDTH: usize = 2048;

fn write(file: &mut BufWriter<File>, values: &[f32]) -> io::Result<()> {
    values
        .iter()
        .try_for_each(|value| file.write_all(&value.to_le_bytes()))
}

/// The rows that a dump has for each token, in its files.
fn names() -> Vec<String> {
    DRAFT_BLOCKS
        .iter()
        .map(|block| format!("block-{block}.f32"))
        .chain(["hidden.f32".into()])
        .collect()
}

/// Writes the layout of `reference::record`: a record scores the token after a
/// prefix, from the end of the prompt on.
pub fn run(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let folder = Path::new(arguments.first().ok_or("Pass a new folder")?);
    let prompts: Vec<usize> = option(arguments, "--prompts")?
        .ok_or("Pass --prompts, the length of the prompt of each text")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if prompts.len() != texts.len() || prompts.contains(&0) {
        return Err(format!("{} prompts do not fit {} texts", prompts.len(), texts.len()).into());
    }
    let size = number(arguments, "--rows", 1)?;
    if !(1..=MOST_ROWS).contains(&size) {
        return Err(format!("A pass has 1 to {MOST_ROWS} rows").into());
    }
    let recorded = option(arguments, "--passes")?
        .map(|path| -> Result<_, Box<dyn Error>> {
            let likely = option(arguments, "--choices")?
                .ok_or("Pass --choices, which `fidelity.py choices` writes")?;
            Ok((
                Shape::read_all(&fs::read_to_string(path)?, texts.len())?,
                fs::read_to_string(likely)?,
            ))
        })
        .transpose()?;
    let chunks = arguments.iter().any(|argument| argument == "--chunks");
    let after = arguments
        .iter()
        .any(|argument| argument == "--after-prompt");
    if after
        && (chunks
            || recorded.is_some()
            || arguments.iter().any(|argument| argument == "--against"))
    {
        return Err("--after-prompt goes without --chunks, --passes and --against".into());
    }
    let plans = texts
        .iter()
        .zip(&prompts)
        .enumerate()
        .map(|(index, (text, &prompt))| match &recorded {
            None if after && prompt >= text.len() => Err(format!("Text {index} has no reply")),
            // The first pass reads the last token of the prompt, as a reply does.
            None if after => Ok(chains(&text[prompt - 1..], size)),
            None => Ok(chains(text, size)),
            Some(_) if prompt >= text.len() => Err(format!("Text {index} has no reply")),
            Some((shapes, likely)) => Ok(replay(
                text,
                prompt,
                &shapes[index],
                &choices(likely, index, prompt, text.len())?,
            )),
        })
        .collect::<Result<Vec<_>, String>>()?;
    fs::create_dir(folder)?;
    let file = |name: &str| File::create_new(folder.join(name)).map(BufWriter::new);
    let (mut sequences, mut records, mut logits) = (
        file("sequences.txt")?,
        file("records.txt")?,
        file("logits.f32")?,
    );
    let mut rows = names()
        .iter()
        .map(|name| file(name))
        .collect::<io::Result<Vec<_>>>()?;
    let options = arm(option(arguments, "--arm")?.unwrap_or("best"))?;
    let options = match chunks {
        true => Options {
            window: texts.iter().map(Vec::len).max().unwrap_or(1),
            ..options
        },
        false => options,
    };
    engine.form.scored = Scored::All;
    let mut repeated = 0;
    // Scored positions by the rows of their pass.
    let mut scored = [0; MOST_ROWS + 1];
    for (index, ((text, &prompt), plan)) in texts.iter().zip(&prompts).zip(&plans).enumerate() {
        writeln!(
            sequences,
            "{}",
            text.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        )?;
        let start = Instant::now();
        let mut session = engine.session()?;
        if chunks {
            let mut failed: io::Result<()> = Ok(());
            let hidden = rows.len() - 1;
            let mut see = |row: usize, values: &[f32], scores: &[f32]| {
                let mut keep = || {
                    write(&mut rows[hidden], values)?;
                    if (prompt..text.len()).contains(&(row + 1)) {
                        writeln!(records, "{index} {}", row + 1)?;
                        write(&mut logits, scores)?;
                    }
                    Ok(())
                };
                if failed.is_ok() {
                    failed = keep();
                }
            };
            let read = engine.score_prompt(&mut session, text, &options, 0, &mut see)?;
            failed?;
            let window = read.window.ok_or("The engine captures no rows")?;
            for (capture, file) in rows[..hidden].iter_mut().enumerate() {
                for position in 0..text.len() {
                    // SAFETY: the prompt has ended.
                    write(file, &unsafe {
                        window.read::<f32>((position * hidden + capture) * WIDTH, WIDTH)
                    })?;
                }
            }
            eprintln!(
                "Text {index}: {} tokens in {:.1} s",
                text.len(),
                start.elapsed().as_secs_f64()
            );
            continue;
        }
        let mut prefix = 0;
        if after && prompt > 1 {
            engine.prompt(&mut session, &text[..prompt - 1], &options)?;
            prefix = prompt - 1;
        }
        for Pass {
            tokens,
            parents,
            kept,
        } in plan
        {
            // The place of the first captured row.
            let first = if tokens.len() == 1 {
                repeated += usize::from(engine.step(&mut session, tokens[0])?.repeated);
                Session::place(prefix as u32)
            } else {
                repeated += usize::from(engine.verify(&mut session, tokens, parents)?.repeated);
                let mut command = engine.device().command()?;
                // SAFETY: the command ends here, before another pass.
                unsafe { engine.keep(&mut command, &mut session, kept)? };
                command.commit().wait()?;
                0
            };
            for &row in kept {
                let width = DRAFT_BLOCKS.len() * WIDTH;
                // SAFETY: the pass has ended.
                let captured: Vec<f32> =
                    unsafe { session.captures().read((first + row) * width, width) };
                for (file, row) in rows.iter_mut().zip(
                    captured
                        .chunks(WIDTH)
                        .chain([engine.hidden_after(row).as_slice()]),
                ) {
                    write(file, row)?;
                }
                prefix += 1;
                if prefix >= prompt && prefix < text.len() {
                    scored[tokens.len()] += 1;
                    writeln!(records, "{index} {prefix}")?;
                    write(&mut logits, &engine.scores_after(row))?;
                }
            }
        }
        eprintln!(
            "Text {index}: {} tokens in {:.1} s",
            text.len(),
            start.elapsed().as_secs_f64()
        );
    }
    for file in rows
        .iter_mut()
        .chain([&mut sequences, &mut records, &mut logits])
    {
        file.flush()?;
    }
    println!("{repeated} passes ran twice because an expert came too late");
    println!("rows of the pass\tscored positions");
    for (rows, count) in scored.iter().enumerate().filter(|(_, &count)| count > 0) {
        println!("{rows}\t{count}");
    }
    if let Some(other) = option(arguments, "--against")? {
        compare(folder, Path::new(other), texts)?;
    }
    Ok(())
}

/// Prints how far the rows of each text are from those of another dump.
fn compare(folder: &Path, other: &Path, texts: &[Vec<u32>]) -> Result<(), Box<dyn Error>> {
    if fs::read(folder.join("sequences.txt"))? != fs::read(other.join("sequences.txt"))? {
        return Err(format!("{} holds other sequences", other.display()).into());
    }
    println!("rows\ttext\tmedian error\tlargest error\tat token\tfirst above 5%");
    for name in names() {
        let [mut own, mut expected] =
            [folder, other].map(|folder| File::open(folder.join(&name)).map(BufReader::new));
        for (index, text) in texts.iter().enumerate() {
            let mut errors = Vec::with_capacity(text.len());
            for _ in text {
                let [own, expected] = [&mut own, &mut expected].map(|file| match file {
                    Ok(file) => row(file),
                    Err(error) => Err(io::Error::new(error.kind(), format!("{name}: {error}"))),
                });
                errors.push(difference(&expected?, &own?).mean);
            }
            let first = errors
                .iter()
                .position(|&error| error > 0.05)
                .map_or("none".into(), |at| at.to_string());
            let worst = (0..errors.len())
                .max_by(|&a, &b| errors[a].total_cmp(&errors[b]))
                .expect("a text has a token");
            let largest = errors[worst];
            errors.sort_unstable_by(f64::total_cmp);
            println!(
                "{name}\t{index}\t{:.2e}\t{largest:.2e}\t{worst}\t{first}",
                errors[errors.len() / 2]
            );
        }
        if own?.read(&mut [0])? + expected?.read(&mut [0])? != 0 {
            return Err(format!("{name} has more rows than the texts").into());
        }
    }
    Ok(())
}

fn row(file: &mut BufReader<File>) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0; WIDTH * size_of::<f32>()];
    file.read_exact(&mut bytes)
        .map_err(|error| match error.kind() {
            ErrorKind::UnexpectedEof => {
                io::Error::new(error.kind(), "A dump has fewer rows than the texts")
            }
            _ => error,
        })?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|value| f32::from_le_bytes(*value))
        .collect())
}
