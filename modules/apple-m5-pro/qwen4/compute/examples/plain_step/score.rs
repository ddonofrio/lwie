use super::run::option;
use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::engine::{Engine, Session};
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::reference::DRAFT_BLOCKS;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;
use std::time::Instant;

const WIDTH: usize = 2048;

fn write(file: &mut BufWriter<File>, values: &[f32]) -> io::Result<()> {
    values.iter().try_for_each(|value| file.write_all(&value.to_le_bytes()))
}

/// The rows that a dump has for each token, in its files.
fn names() -> Vec<String> {
    DRAFT_BLOCKS.iter().map(|block| format!("block-{block}.f32")).chain(["hidden.f32".into()]).collect()
}

/// Writes the layout of `reference::record`: a record scores the token after a
/// prefix, from the end of the prompt on.
pub fn run(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let folder = Path::new(arguments.first().ok_or("Pass a new folder")?);
    let prompts: Vec<usize> = option(arguments, "--prompts")?.ok_or("Pass --prompts, the length of the prompt of each text")?
        .split(',').map(str::parse).collect::<Result<_, _>>()?;
    if prompts.len() != texts.len() || prompts.contains(&0) {
        return Err(format!("{} prompts do not fit {} texts", prompts.len(), texts.len()).into());
    }
    fs::create_dir(folder)?;
    let file = |name: &str| File::create_new(folder.join(name)).map(BufWriter::new);
    let (mut sequences, mut records, mut logits) = (file("sequences.txt")?, file("records.txt")?, file("logits.f32")?);
    let mut rows = names().iter().map(|name| file(name)).collect::<io::Result<Vec<_>>>()?;
    let chunks = arguments.iter().any(|argument| argument == "--chunks");
    let options = Options { window: texts.iter().map(Vec::len).max().unwrap_or(1), ..Options::default() };
    let mut repeated = 0;
    for (index, (text, &prompt)) in texts.iter().zip(&prompts).enumerate() {
        writeln!(sequences, "{}", text.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))?;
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
                    write(file, &unsafe { window.read::<f32>((position * hidden + capture) * WIDTH, WIDTH) })?;
                }
            }
            eprintln!("Text {index}: {} tokens in {:.1} s", text.len(), start.elapsed().as_secs_f64());
            continue;
        }
        for (position, &token) in text.iter().enumerate() {
            let stepped = engine.step(&mut session, token)?;
            repeated += usize::from(stepped.repeated);
            let first = Session::place(position as u32) * DRAFT_BLOCKS.len() * WIDTH;
            // SAFETY: the step has ended.
            let captured: Vec<f32> = unsafe { session.captures().read(first, DRAFT_BLOCKS.len() * WIDTH) };
            for (file, row) in rows.iter_mut().zip(captured.chunks(WIDTH).chain([engine.hidden().as_slice()])) {
                write(file, row)?;
            }
            let prefix = position + 1;
            if prefix >= prompt && prefix < text.len() {
                writeln!(records, "{index} {prefix}")?;
                write(&mut logits, &engine.scores())?;
            }
        }
        eprintln!("Text {index}: {} tokens in {:.1} s", text.len(), start.elapsed().as_secs_f64());
    }
    for file in rows.iter_mut().chain([&mut sequences, &mut records, &mut logits]) {
        file.flush()?;
    }
    println!("{repeated} steps ran twice because an expert came too late");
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
        let [mut own, mut expected] = [folder, other].map(|folder| File::open(folder.join(&name)).map(BufReader::new));
        for (index, text) in texts.iter().enumerate() {
            let mut errors = Vec::with_capacity(text.len());
            for _ in text {
                let [own, expected] = [&mut own, &mut expected].map(|file| match file {
                    Ok(file) => row(file),
                    Err(error) => Err(io::Error::new(error.kind(), format!("{name}: {error}"))),
                });
                errors.push(difference(&expected?, &own?).mean);
            }
            let first = errors.iter().position(|&error| error > 0.05).map_or("none".into(), |at| at.to_string());
            let worst = (0..errors.len()).max_by(|&a, &b| errors[a].total_cmp(&errors[b])).expect("a text has a token");
            let largest = errors[worst];
            errors.sort_unstable_by(f64::total_cmp);
            println!("{name}\t{index}\t{:.2e}\t{largest:.2e}\t{worst}\t{first}", errors[errors.len() / 2]);
        }
        if own?.read(&mut [0])? + expected?.read(&mut [0])? != 0 {
            return Err(format!("{name} has more rows than the texts").into());
        }
    }
    Ok(())
}

fn row(file: &mut BufReader<File>) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0; WIDTH * size_of::<f32>()];
    file.read_exact(&mut bytes).map_err(|error| match error.kind() {
        ErrorKind::UnexpectedEof => io::Error::new(error.kind(), "A dump has fewer rows than the texts"),
        _ => error,
    })?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|value| f32::from_le_bytes(*value)).collect())
}
