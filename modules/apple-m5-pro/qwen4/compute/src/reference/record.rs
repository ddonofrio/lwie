//! Writes what runs give, for comparisons and for later work.
//!
//! `sequences.txt`, `records.txt` and `logits.f32` have the layout that Splash's
//! `dev/benchmarks/logit_compare.py` reads. A record is one prefix of a sequence,
//! and its logits score the token after the prefix. The other files hold one row
//! for each token of each sequence, in order. All numbers are little-endian.

use super::{KeyValues, Reference};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// What to record of each sequence.
#[derive(Debug, Clone)]
pub struct Options {
    pub key_values: KeyValues,
    /// The shortest prefix whose logits are recorded and from which a draft begins.
    pub shortest: usize,
    /// Blocks whose output is recorded.
    pub captures: Vec<usize>,
    /// Steps of the prediction block from each prefix. Zero records none.
    pub draft: usize,
    /// Leaves out the files that grow by a megabyte or tens of kilobytes for each
    /// token: `logits.f32`, `residual.f32` and `captures`.
    pub compact: bool,
}

/// Prefixes scored at a time. The scores of one take about 1 MB in the real model.
const PREFIXES: usize = 64;
const BEST: usize = 20;

type Output = BufWriter<File>;

pub struct Recorder<'a> {
    reference: &'a Reference<'a>,
    options: Options,
    sequences: usize,
    text: Output,
    records: Output,
    logits: Option<Output>,
    best: Output,
    experts: Output,
    expert_weights: Output,
    next_experts: Output,
    next_scores: Output,
    hidden: Output,
    residual: Option<Output>,
    captured: Vec<Output>,
    /// The best tokens and the experts of each step of each draft.
    draft: Option<(Output, Output)>,
}

fn write_values(file: &mut Output, values: &[f32]) -> io::Result<()> {
    values
        .iter()
        .try_for_each(|value| file.write_all(&value.to_le_bytes()))
}

fn write_experts(file: &mut Output, experts: &[u32]) -> io::Result<()> {
    experts
        .iter()
        .try_for_each(|&expert| file.write_all(&(expert as u16).to_le_bytes()))
}

/// Turns one row for each block into one for each token.
fn write_routes(
    experts: &mut Output,
    values: &mut Output,
    tokens: usize,
    chosen: &[Vec<u32>],
    scores: &[Vec<f32>],
) -> io::Result<()> {
    for token in 0..tokens {
        for (chosen, scores) in chosen.iter().zip(scores) {
            let used = chosen.len() / tokens;
            write_experts(experts, &chosen[token * used..][..used])?;
            write_values(values, &scores[token * used..][..used])?;
        }
    }
    Ok(())
}

/// The best tokens of a row of scores, each after a tab. The lower ID goes first
/// among equals.
fn best_tokens(scores: &[f32]) -> String {
    let mut order: Vec<_> = (0..scores.len()).collect();
    let best_first = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
    order.select_nth_unstable_by(BEST.min(scores.len()) - 1, best_first);
    order.truncate(BEST);
    order.sort_unstable_by(best_first);
    order.into_iter().fold(String::new(), |mut line, token| {
        write!(line, "\t{token}:{}", scores[token]).expect("writing to a string");
        line
    })
}

impl<'a> Recorder<'a> {
    /// Creates `folder`, which must not exist, so no earlier record is mixed in.
    pub fn create(
        folder: &Path,
        reference: &'a Reference<'a>,
        mut options: Options,
    ) -> io::Result<Self> {
        std::fs::create_dir(folder).map_err(|error| {
            io::Error::new(error.kind(), format!("{}: {error}", folder.display()))
        })?;
        let file = |name: &str| File::create_new(folder.join(name)).map(BufWriter::new);
        options.shortest = options.shortest.max(1);
        if options.compact {
            options.captures.clear();
        }
        let large = |name: &str| (!options.compact).then(|| file(name)).transpose();
        Ok(Self {
            reference,
            sequences: 0,
            text: file("sequences.txt")?,
            records: file("records.txt")?,
            logits: large("logits.f32")?,
            best: file("top20.tsv")?,
            experts: file("experts.u16")?,
            expert_weights: file("expert-weights.f32")?,
            next_experts: file("next-experts.u16")?,
            next_scores: file("next-scores.f32")?,
            hidden: file("hidden.f32")?,
            residual: large("residual.f32")?,
            draft: if options.draft > 0 {
                Some((file("draft-top20.tsv")?, file("draft-experts.u16")?))
            } else {
                None
            },
            captured: options
                .captures
                .iter()
                .map(|block| file(&format!("block-{block}.f32")))
                .collect::<io::Result<_>>()?,
            options,
        })
    }

    /// Runs one sequence and appends its rows.
    pub fn add(&mut self, tokens: &[u32]) -> io::Result<()> {
        let run = self
            .reference
            .run(tokens, self.options.key_values, &self.options.captures)?;
        let ids: Vec<_> = tokens.iter().map(u32::to_string).collect();
        writeln!(self.text, "{}", ids.join(" "))?;

        let width = self.reference.config().width;
        let vocabulary = self.reference.vocabulary();
        // The whole sequence has no next token to score.
        let prefixes: Vec<_> = (self.options.shortest..tokens.len()).collect();
        for prefixes in prefixes.chunks(PREFIXES) {
            let rows = (prefixes[0] - 1) * width..prefixes[prefixes.len() - 1] * width;
            let logits = self.reference.logits(&run.hidden[rows])?;
            if let Some(file) = &mut self.logits {
                write_values(file, &logits)?;
            }
            for (prefix, scores) in prefixes.iter().zip(logits.chunks_exact(vocabulary)) {
                writeln!(self.records, "{} {prefix}", self.sequences)?;
                writeln!(
                    self.best,
                    "{}\t{prefix}{}",
                    self.sequences,
                    best_tokens(scores)
                )?;
            }
        }

        write_routes(
            &mut self.experts,
            &mut self.expert_weights,
            tokens.len(),
            &run.experts,
            &run.expert_weights,
        )?;
        write_routes(
            &mut self.next_experts,
            &mut self.next_scores,
            tokens.len(),
            &run.next_experts,
            &run.next_scores,
        )?;
        write_values(&mut self.hidden, &run.hidden)?;
        if let Some(file) = &mut self.residual {
            write_values(file, &run.residual)?;
        }
        for (file, rows) in self.captured.iter_mut().zip(&run.captures) {
            write_values(file, rows)?;
        }
        self.add_draft(tokens, &run.residual)?;
        self.sequences += 1;
        Ok(())
    }

    /// Appends the drafts of a sequence, by start and then by depth.
    fn add_draft(&mut self, tokens: &[u32], residual: &[f32]) -> io::Result<()> {
        let Some((best, experts)) = &mut self.draft else {
            return Ok(());
        };
        let Options {
            key_values,
            shortest,
            draft,
            ..
        } = self.options;
        let config = self.reference.config();
        let (width, used, vocabulary) = (
            config.width,
            config.experts_used,
            self.reference.vocabulary(),
        );
        // The rows of a depth from `shortest` whose guess the text holds.
        let mut depths = Vec::new();
        for (step, rows) in self
            .reference
            .draft(tokens, residual, key_values, shortest, draft)?
            .iter()
            .enumerate()
        {
            let first = shortest - rows.starts[0];
            let last = (tokens.len() - step)
                .saturating_sub(rows.starts[0])
                .max(first);
            let mut lines = Vec::with_capacity(last - first);
            for hidden in rows.hidden[first * width..last * width].chunks(PREFIXES * width) {
                lines.extend(
                    self.reference
                        .logits(hidden)?
                        .chunks_exact(vocabulary)
                        .map(best_tokens),
                );
            }
            depths.push((lines, rows.experts[first * used..last * used].to_vec()));
        }
        for row in 0..depths.first().map_or(0, |(lines, _)| lines.len()) {
            for (step, (lines, chosen)) in depths.iter().enumerate() {
                let Some(line) = lines.get(row) else { break };
                writeln!(
                    best,
                    "{}\t{}\t{}{line}",
                    self.sequences,
                    shortest + row,
                    step + 1
                )?;
                write_experts(experts, &chosen[row * used..][..used])?;
            }
        }
        Ok(())
    }

    /// Writes what the buffers still hold.
    pub fn finish(mut self) -> io::Result<()> {
        [
            &mut self.text,
            &mut self.records,
            &mut self.best,
            &mut self.experts,
            &mut self.expert_weights,
            &mut self.next_experts,
            &mut self.next_scores,
            &mut self.hidden,
        ]
        .into_iter()
        .chain(&mut self.logits)
        .chain(&mut self.residual)
        .chain(&mut self.captured)
        .chain(
            self.draft
                .iter_mut()
                .flat_map(|(best, experts)| [best, experts]),
        )
        .try_for_each(Write::flush)
    }
}
