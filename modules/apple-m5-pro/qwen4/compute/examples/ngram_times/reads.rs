use super::summary;
use lwie_qwen4_metal::gguf::Directory;
use lwie_qwen4_metal::ngram::store::{Reads, RowStore, Window, TOKEN_BYTES};
use lwie_qwen4_metal::qwen4::Ngram;
use std::{error::Error, fs, io, path::Path, time::Instant};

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
    let mut arms = Vec::new();
    for readers in [8, 16, 32] {
        for block in [1, 4096, 16_384] {
            arms.push(Reads { readers, block, file_cache: false });
        }
        arms.push(Reads { readers, block: 1, file_cache: true });
    }
    // Random tokens from the clock, so that a second run reads other rows.
    let mut state = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos() as u64 | 1;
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
    println!("{:>7} {:>7} {:>6} {:>7}   {:<29}   {:<29}   {:<29}", "readers", "block", "cache", "tokens", "cold", "again", "warm");
    let mut output = vec![0; 2048 * TOKEN_BYTES];
    for (tokens, rounds) in [(1, ROUNDS), (4, ROUNDS), (8, ROUNDS), (16, ROUNDS), (2048, 5)] {
        let open = || arms.iter().map(|&arm| RowStore::open(directory, ngram, 64 << 20, arm)).collect::<io::Result<Vec<_>>>();
        let (mut stores, mut others) = (open()?, open()?);
        let mut times = vec![[const { Vec::new() }; 3]; arms.len()];
        for round in 0..rounds {
            for turn in 0..arms.len() {
                let arm = if round % 2 == 0 { turn } else { arms.len() - 1 - turn };
                let windows: Vec<_> = (0..tokens).map(|_| Window::START.then(token()).then(token()).then(token())).collect();
                times[arm][0].push(timed(&mut stores[arm], &windows, &mut output)?.0);
                times[arm][1].push(timed(&mut others[arm], &windows, &mut output)?.0);
                let (time, read) = timed(&mut stores[arm], &windows, &mut output)?;
                assert_eq!(read, 0, "the cache holds the last fetch");
                times[arm][2].push(time);
            }
        }
        for (arm, [cold, again, warm]) in arms.iter().zip(times) {
            let cache = if arm.file_cache { "yes" } else { "no" };
            println!("{:>7} {:>7} {cache:>6} {tokens:>7}   {}   {}   {}", arm.readers, arm.block, summary(cold), summary(again), summary(warm));
        }
    }
    Ok(())
}

/// Replays recorded texts, one after another in one store: each prompt in passes
/// of 2,048 tokens and each reply in passes of 1, 4 and 8 accepted tokens.
pub fn texts(directory: &Directory, ngram: &Ngram<'_>, texts: &[(&Path, usize)]) -> Result<(), Box<dyn Error>> {
    let texts = texts.iter().map(|&(folder, prompt)| {
        let text = fs::read_to_string(folder.join("sequences.txt"))?;
        let tokens = text.lines().next().unwrap_or("").split_whitespace().map(str::parse).collect::<Result<Vec<u32>, _>>()?;
        if prompt == 0 || prompt >= tokens.len() {
            return Err(format!("{} has no reply after {prompt} tokens", folder.display()).into());
        }
        Ok((folder.display().to_string(), tokens, prompt))
    }).collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    println!("Rows found in the cache, in percent, and microseconds of a fetch in the reply:");
    println!("median, 95th percentile and largest.\n");
    println!("{:>11} {:>5} {:>7} {:>7}   {:<29}  text", "cache", "pass", "prompt", "reply", "fetch");
    let mut output = vec![0; 2048 * TOKEN_BYTES];
    for cache in [2 << 20, 8 << 20, 32 << 20, 208_683_008] {
        for pass in [1, 4, 8] {
            let mut store = RowStore::open(directory, ngram, cache, Reads::default())?;
            for (name, tokens, prompt) in &texts {
                let mut window = Window::START;
                let windows: Vec<_> = tokens.iter().map(|&token| { window = window.then(token); window }).collect();
                let (prompt, reply) = windows.split_at(*prompt);
                let mut run = |windows: &[Window], pass| -> io::Result<(f64, Vec<f64>)> {
                    let (mut read, mut times) = (0, Vec::new());
                    for windows in windows.chunks(pass) {
                        let (time, count) = timed(&mut store, windows, &mut output)?;
                        read += count;
                        times.push(time);
                    }
                    Ok((100.0 * (1.0 - read as f64 / (2 * windows.len()) as f64), times))
                };
                let (in_prompt, _) = run(prompt, 2048)?;
                let (in_reply, times) = run(reply, pass)?;
                println!("{cache:>11} {pass:>5} {in_prompt:>7.1} {in_reply:>7.1}   {}  {name}", summary(times));
            }
        }
    }
    Ok(())
}
