#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use super::quantiles;
use super::summary;
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::Directory;
use lwie_qwen4_metal::ngram::store::{Reads, RowStore, Window, TOKEN_BYTES};
use lwie_qwen4_metal::qwen4::{Ngram, Trunk, EXPERTS};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use std::time::Duration;
use std::{error::Error, fs, io, path::Path, thread, time::Instant};

/// Fetches of each arm and size.
const ROUNDS: usize = 200;
/// Tokens of the vocabulary that text uses.
const VOCABULARY: u64 = 248_000;

fn timed(store: &mut RowStore, windows: &[Window], output: &mut [u8]) -> io::Result<(f64, usize)> {
    let start = Instant::now();
    let fetched = store.fetch(windows, &mut output[..windows.len() * TOKEN_BYTES])?;
    Ok((start.elapsed().as_secs_f64() * 1e6, fetched.read))
}

/// Times fetches of tokens that no arm has read before, and then the same ones
/// again. The arms take turns, in an order that turns around each round.
pub fn reads(directory: &Directory, ngram: &Ngram<'_>) -> Result<(), Box<dyn Error>> {
    let mut arms: Vec<_> = [8, 16, 32, 48, 64]
        .map(|readers| Reads {
            readers,
            block: 4096,
            file_cache: false,
            sorted: true,
        })
        .into();
    // In the order of the tokens.
    arms.extend([48, 64].map(|readers| Reads {
        readers,
        block: 4096,
        file_cache: false,
        sorted: false,
    }));
    arms.extend([1, 16_384].map(|block| Reads {
        readers: 32,
        block,
        file_cache: false,
        sorted: true,
    }));
    arms.push(Reads {
        readers: 32,
        block: 1,
        file_cache: true,
        sorted: true,
    });
    // Random tokens from the clock, so that a second run reads other rows.
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as u64
        | 1;
    let mut token = || {
        // Xorshift.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % VOCABULARY) as u32
    };
    println!("Microseconds of a fetch: median, 95th percentile and largest of {ROUNDS}.");
    println!("Cold reads all 16 rows of each token. Again asks a new store for the same rows.");
    println!("Warm finds them in the store's cache.\n");
    println!(
        "{:>7} {:>7} {:>6} {:>6} {:>7}   {:<29}   {:<29}   {:<29}",
        "readers", "block", "cache", "sorted", "tokens", "cold", "again", "warm"
    );
    let mut output = vec![0; 8192 * TOKEN_BYTES];
    for (tokens, rounds) in [
        (1, ROUNDS),
        (4, ROUNDS),
        (8, ROUNDS),
        (16, ROUNDS),
        (2048, 5),
        (8192, 5),
    ] {
        let open = || {
            arms.iter()
                .map(|&arm| RowStore::open(directory, ngram, 64 << 20, arm))
                .collect::<io::Result<Vec<_>>>()
        };
        let (mut stores, mut others) = (open()?, open()?);
        let mut times = vec![[const { Vec::new() }; 3]; arms.len()];
        for round in 0..rounds {
            for turn in 0..arms.len() {
                let arm = if round % 2 == 0 {
                    turn
                } else {
                    arms.len() - 1 - turn
                };
                let windows: Vec<_> = (0..tokens)
                    .map(|_| Window::START.then(token()).then(token()).then(token()))
                    .collect();
                times[arm][0].push(timed(&mut stores[arm], &windows, &mut output)?.0);
                times[arm][1].push(timed(&mut others[arm], &windows, &mut output)?.0);
                let (time, read) = timed(&mut stores[arm], &windows, &mut output)?;
                assert_eq!(read, 0, "the cache holds the last fetch");
                times[arm][2].push(time);
            }
        }
        for (arm, [cold, again, warm]) in arms.iter().zip(times) {
            let cache = if arm.file_cache { "yes" } else { "no" };
            let sorted = if arm.sorted { "yes" } else { "no" };
            println!(
                "{:>7} {:>7} {cache:>6} {sorted:>6} {tokens:>7}   {}   {}   {}",
                arm.readers,
                arm.block,
                summary(cold),
                summary(again),
                summary(warm)
            );
        }
    }
    Ok(())
}

/// Times fetches for fresh random tokens, few as in a reply and a chunk of a prompt, and counts the bytes that this
/// process read from the disk. Rows that the system still holds in its file cache cost
/// none, and are faster. `filled` GB of memory in use leave that cache little room, as
/// the engine does.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn chunks(
    directory: &Directory,
    ngram: &Ngram<'_>,
    filled: usize,
) -> Result<(), Box<dyn Error>> {
    const TOKENS: usize = 2048;
    const ROUNDS: usize = 8;
    let arms =
        [(16, 4096), (32, 4096), (48, 4096), (96, 4096), (48, 16_384)].map(|(readers, block)| {
            Reads {
                readers,
                block,
                file_cache: false,
                sorted: true,
            }
        });
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as u64
        | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let held: Vec<u64> = (0..(filled << 30) / 8).map(|_| next()).collect();
    let mut stores = arms
        .iter()
        .map(|&arm| RowStore::open(directory, ngram, 32 << 20, arm))
        .collect::<io::Result<Vec<_>>>()?;
    let mut output = vec![0; TOKENS * TOKEN_BYTES];
    // A reply reads for a few tokens and then runs a pass, so the SSD rests between two fetches.
    println!("filled GB\ttokens\tpause ms\treaders\tblock\tmedian ms\t95th percentile\tlargest\tMB from the disk\tMB asked for at least");
    for (tokens, pause, rounds) in [
        (1, 0, 200),
        (4, 0, 200),
        (8, 0, 200),
        (16, 0, 200),
        (1, 15, 100),
        (4, 15, 100),
        (8, 15, 100),
        (16, 15, 100),
        (TOKENS, 0, ROUNDS),
    ] {
        let mut found = vec![(Vec::new(), 0, 0); arms.len()];
        for round in 0..rounds {
            for turn in 0..arms.len() {
                let arm = if round % 2 == 0 {
                    turn
                } else {
                    arms.len() - 1 - turn
                };
                let windows: Vec<_> = (0..tokens)
                    .map(|_| {
                        (0..3).fold(Window::START, |window, _| {
                            window.then((next() % VOCABULARY) as u32)
                        })
                    })
                    .collect();
                thread::sleep(Duration::from_millis(pause));
                let before = disk_reads()?;
                let (time, groups) = timed(&mut stores[arm], &windows, &mut output)?;
                let (times, disk, asked) = &mut found[arm];
                times.push(time / 1e3);
                *disk += disk_reads()? - before;
                *asked += groups * 8 * arms[arm].block;
            }
        }
        for (arm, (times, disk, asked)) in arms.iter().zip(found) {
            let [middle, high, most] = quantiles(times);
            println!(
                "{filled}\t{tokens}\t{pause}\t{}\t{}\t{middle:.3}\t{high:.3}\t{most:.3}\t{:.2}\t{:.2}",
                arm.readers, arm.block, disk as f64 / 1e6, asked as f64 / 1e6,
            );
        }
    }
    std::hint::black_box(&held);
    Ok(())
}

/// Bytes that this process has read from the disk.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn disk_reads() -> io::Result<u64> {
    // `rusage_info_v2`: a UUID, then 64-bit fields. The disk reads are the 17th of them.
    const VERSION: i32 = 2;
    const FIELDS: usize = 2 + 18;
    const DISK_READS: usize = 2 + 16;
    unsafe extern "C" {
        fn proc_pid_rusage(process: i32, version: i32, usage: *mut u64) -> i32;
    }
    let mut usage = [0; FIELDS];
    // SAFETY: the array has the size of the structure of this version.
    match unsafe { proc_pid_rusage(std::process::id() as i32, VERSION, usage.as_mut_ptr()) } {
        0 => Ok(usage[DISK_READS]),
        _ => Err(io::Error::last_os_error()),
    }
}

/// The same while four threads read the gates of experts, one after another.
pub fn reads_beside_experts(
    directory: &Directory,
    trunk: &Trunk<'_>,
) -> Result<(), Box<dyn Error>> {
    let files = ModelFiles::open(directory)?;
    let (stop, bytes) = (AtomicBool::new(false), AtomicU64::new(0));
    let start = Instant::now();
    thread::scope(|scope| {
        for first in 0..4 {
            let (files, stop, bytes) = (&files, &stop, &bytes);
            scope.spawn(move || {
                let gates = trunk.layers.iter().map(|layer| layer.experts.gate);
                let mut order = (0..EXPERTS)
                    .flat_map(|expert| gates.clone().map(move |gate| (gate, expert)))
                    .skip(first)
                    .step_by(4)
                    .cycle();
                let mut output = vec![0; (trunk.layers[0].experts.gate.bytes / EXPERTS) as usize];
                while !stop.load(Ordering::Relaxed) {
                    let (gate, expert) = order.next().expect("a cycle does not end");
                    files
                        .read(gate, expert * output.len() as u64, &mut output)
                        .expect("the expert is in the file");
                    bytes.fetch_add(output.len() as u64, Ordering::Relaxed);
                }
            });
        }
        let result = reads(directory, &trunk.ngram);
        stop.store(true, Ordering::Relaxed);
        result
    })?;
    println!(
        "\nExperts read beside: {:.2} GB/s",
        bytes.into_inner() as f64 / start.elapsed().as_secs_f64() / 1e9
    );
    Ok(())
}

fn sequences(folder: &Path) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let text = fs::read_to_string(folder.join("sequences.txt"))?;
    Ok(text
        .lines()
        .map(|line| line.split_whitespace().map(str::parse).collect())
        .collect::<Result<_, _>>()?)
}

fn windows(tokens: &[u32]) -> Vec<Window> {
    let mut window = Window::START;
    tokens
        .iter()
        .map(|&token| {
            window = window.then(token);
            window
        })
        .collect()
}

/// Reads each text, and where a sequence of `refused` leaves it,
/// fetches the rest of that sequence as one pass.
pub fn refused(
    directory: &Directory,
    ngram: &Ngram<'_>,
    refused: &Path,
    folders: &[&Path],
) -> Result<(), Box<dyn Error>> {
    let (mut texts, mut names) = (Vec::new(), Vec::new());
    for folder in folders {
        for (line, text) in sequences(folder)?.into_iter().enumerate() {
            texts.push(text);
            names.push(format!("{}, line {}", folder.display(), line + 1));
        }
    }
    let shared = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
    // For each text, where the sequences leave it and their windows from there on.
    let mut branches = vec![Vec::new(); texts.len()];
    for sequence in sequences(refused)? {
        let (text, place) = texts
            .iter()
            .map(|text| shared(text, &sequence))
            .enumerate()
            .max_by_key(|&(_, place)| place)
            .ok_or("Pass at least one text")?;
        if place < sequence.len() {
            branches[text].push((place, windows(&sequence).split_off(place)));
        }
    }
    println!("Rows of refused guesses found in the cache, in percent, and microseconds of their fetch.\n");
    println!(
        "{:>9} {:>7} {:>7}   {:<29}  text",
        "sequences", "tokens", "found", "fetch"
    );
    let mut output = vec![0; 2048 * TOKEN_BYTES];
    for ((text, branches), name) in texts.iter().zip(&mut branches).zip(names) {
        if branches.is_empty() {
            continue;
        }
        branches.sort_by_key(|(place, _)| *place);
        let mut store = RowStore::open(directory, ngram, 208_683_008, Reads::default())?;
        let text = windows(text);
        let (mut at, mut tokens, mut read, mut times) = (0, 0, 0, Vec::new());
        for (place, branch) in branches.iter() {
            for windows in text[at..*place].chunks(2048) {
                timed(&mut store, windows, &mut output)?;
            }
            at = *place;
            let (time, count) = timed(&mut store, branch, &mut output)?;
            (tokens, read) = (tokens + branch.len(), read + count);
            times.push(time);
        }
        let found = 100.0 * (1.0 - read as f64 / (2 * tokens) as f64);
        println!(
            "{:>9} {tokens:>7} {found:>7.1}   {}  {name}",
            branches.len(),
            summary(times)
        );
    }
    Ok(())
}

/// Replays recorded texts, one after another in one store: each prompt in passes
/// of 2,048 tokens and each reply in passes of 1, 4 and 8 accepted tokens.
pub fn texts(
    directory: &Directory,
    ngram: &Ngram<'_>,
    texts: &[(&Path, usize)],
) -> Result<(), Box<dyn Error>> {
    let texts = texts
        .iter()
        .map(|&(folder, prompt)| {
            let tokens = sequences(folder)?.swap_remove(0);
            if prompt == 0 || prompt >= tokens.len() {
                return Err(
                    format!("{} has no reply after {prompt} tokens", folder.display()).into(),
                );
            }
            Ok((folder.display().to_string(), tokens, prompt))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    println!("Rows found in the cache, in percent, and microseconds of a fetch in the reply:");
    println!("median, 95th percentile and largest.\n");
    println!(
        "{:>11} {:>5} {:>7} {:>7}   {:<29}  text",
        "cache", "pass", "prompt", "reply", "fetch"
    );
    let mut output = vec![0; 2048 * TOKEN_BYTES];
    for cache in [2 << 20, 8 << 20, 16 << 20, 24 << 20, 32 << 20, 208_683_008] {
        for pass in [1, 4, 8] {
            let mut store = RowStore::open(directory, ngram, cache, Reads::default())?;
            for (name, tokens, prompt) in &texts {
                let windows = windows(tokens);
                let (prompt, reply) = windows.split_at(*prompt);
                let mut run = |windows: &[Window], pass| -> io::Result<(f64, Vec<f64>)> {
                    let (mut read, mut times) = (0, Vec::new());
                    for windows in windows.chunks(pass) {
                        let (time, count) = timed(&mut store, windows, &mut output)?;
                        read += count;
                        times.push(time);
                    }
                    Ok((
                        100.0 * (1.0 - read as f64 / (2 * windows.len()) as f64),
                        times,
                    ))
                };
                let (in_prompt, _) = run(prompt, 2048)?;
                let (in_reply, times) = run(reply, pass)?;
                println!(
                    "{cache:>11} {pass:>5} {in_prompt:>7.1} {in_reply:>7.1}   {}  {name}",
                    summary(times)
                );
            }
        }
    }
    Ok(())
}
