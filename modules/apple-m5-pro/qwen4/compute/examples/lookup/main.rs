//! Counts what the guesses copied from a text would have been right about, without
//! the model.
//!
//!     cargo run --release --example lookup -- SEQUENCES PROMPT-TOKENS...
//!
//! SEQUENCES has a line of token IDs for each text, and each number says how many of
//! them are its prompt. Every position of the reply counts, not only those where a
//! cycle would start.

use lwie_qwen4_metal::speculation::{Lookup, ROWS};
use std::{error::Error, fs, time::Instant};

/// The shortest length of each group of matches.
const LENGTHS: [usize; 5] = [3, 4, 6, 8, 16];

#[derive(Default, Clone, Copy)]
struct Group {
    matches: usize,
    /// Matches whose first 1, 2, 4 and 8 copied tokens were all right.
    right: [usize; 4],
    tokens: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, prompts @ ..] = arguments.as_slice() else {
        return Err("Pass a file of sequences and the tokens of each prompt".into());
    };
    let texts = fs::read_to_string(path)?
        .lines()
        .map(|line| line.split_whitespace().map(str::parse).collect())
        .collect::<Result<Vec<Vec<u32>>, _>>()?;
    if texts.len() != prompts.len() {
        return Err(format!("{} texts need as many prompt lengths", texts.len()).into());
    }
    for (text, prompt) in texts.iter().zip(prompts) {
        let prompt: usize = prompt.parse()?;
        let start = Instant::now();
        Lookup::default().read(text);
        let spent = start.elapsed().as_secs_f64() * 1e6;

        let mut lookup = Lookup::default();
        let mut groups = [Group::default(); LENGTHS.len()];
        for known in prompt.max(1)..text.len() {
            let Some(found) = lookup.read(&text[..known]) else {
                continue;
            };
            let copied = found.copy(&text[..known], ROWS - 1);
            let right = copied
                .iter()
                .zip(&text[known..])
                .take_while(|(copied, own)| copied == own)
                .count();
            let group = &mut groups[LENGTHS
                .iter()
                .rposition(|&length| length <= found.length)
                .expect("a match has three tokens")];
            group.matches += 1;
            group.tokens += right;
            (0..4).for_each(|place| group.right[place] += usize::from(right >= 1 << place));
        }
        let reply = (text.len() - prompt) as f64;
        println!(
            "{} tokens, {prompt} of them the prompt. The index took {:.2} us a token.",
            text.len(),
            spent / text.len() as f64
        );
        println!(
            "{:>6} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7}",
            "match", "share %", "1 right", "2", "4", "8", "tokens"
        );
        for (length, group) in LENGTHS
            .iter()
            .zip(groups)
            .filter(|(_, group)| group.matches > 0)
        {
            let part = |count: usize| 100.0 * count as f64 / group.matches as f64;
            let [one, two, four, eight] = group.right.map(part);
            println!(
                "{length:>5}+ {:>8.1} {one:>7.1} {two:>7.1} {four:>7.1} {eight:>7.1} {:>7.2}",
                100.0 * group.matches as f64 / reply,
                group.tokens as f64 / group.matches as f64,
            );
        }
    }
    Ok(())
}
