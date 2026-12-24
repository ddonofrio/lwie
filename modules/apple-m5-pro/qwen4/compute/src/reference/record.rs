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

/// Prefixes scored at a time. The scores of one take about 1 MB in the real model.
const PREFIXES: usize = 64;
const BEST: usize = 20;

type Output = BufWriter<File>;

pub struct Recorder<'a> {
    reference: &'a Reference<'a>,
    key_values: KeyValues,
    /// The shortest prefix whose logits are recorded.
    shortest: usize,
    captures: Vec<usize>,
    sequences: usize,
    text: Output,
    records: Output,
    logits: Output,
    best: Output,
    experts: Output,
    expert_weights: Output,
    hidden: Output,
    residual: Output,
    captured: Vec<Output>,
}

fn write_values(file: &mut Output, values: &[f32]) -> io::Result<()> {
    values.iter().try_for_each(|value| file.write_all(&value.to_le_bytes()))
}

impl<'a> Recorder<'a> {
    /// Creates `folder`, which must not exist, so no earlier record is mixed in.
    pub fn create(
        folder: &Path,
        reference: &'a Reference<'a>,
        key_values: KeyValues,
        shortest: usize,
        captures: &[usize],
    ) -> io::Result<Self> {
        std::fs::create_dir(folder)
            .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", folder.display())))?;
        let file = |name: &str| File::create_new(folder.join(name)).map(BufWriter::new);
        Ok(Self {
            reference,
            key_values,
            shortest: shortest.max(1),
            captures: captures.to_vec(),
            sequences: 0,
            text: file("sequences.txt")?,
            records: file("records.txt")?,
            logits: file("logits.f32")?,
            best: file("top20.tsv")?,
            experts: file("experts.u16")?,
            expert_weights: file("expert-weights.f32")?,
            hidden: file("hidden.f32")?,
            residual: file("residual.f32")?,
            captured: captures.iter().map(|block| file(&format!("block-{block}.f32"))).collect::<io::Result<_>>()?,
        })
    }

    /// Runs one sequence and appends its rows.
    pub fn add(&mut self, tokens: &[u32]) -> io::Result<()> {
        let run = self.reference.run(tokens, self.key_values, &self.captures)?;
        let ids: Vec<_> = tokens.iter().map(u32::to_string).collect();
        writeln!(self.text, "{}", ids.join(" "))?;

        let width = self.reference.config().width;
        let vocabulary = self.reference.vocabulary();
        // The whole sequence has no next token to score.
        let prefixes: Vec<_> = (self.shortest..tokens.len()).collect();
        for prefixes in prefixes.chunks(PREFIXES) {
            let rows = (prefixes[0] - 1) * width..prefixes[prefixes.len() - 1] * width;
            let logits = self.reference.logits(&run.hidden[rows])?;
            write_values(&mut self.logits, &logits)?;
            for (prefix, scores) in prefixes.iter().zip(logits.chunks_exact(vocabulary)) {
                writeln!(self.records, "{} {prefix}", self.sequences)?;
                let mut order: Vec<_> = (0..vocabulary).collect();
                let best_first = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
                order.select_nth_unstable_by(BEST.min(vocabulary) - 1, best_first);
                order.truncate(BEST);
                order.sort_unstable_by(best_first);
                let mut line = format!("{}\t{prefix}", self.sequences);
                for token in order {
                    write!(line, "\t{token}:{}", scores[token]).expect("writing to a string");
                }
                writeln!(self.best, "{line}")?;
            }
        }

        let used = self.reference.config().experts_used;
        for token in 0..tokens.len() {
            let slots = token * used..(token + 1) * used;
            for (chosen, weights) in run.experts.iter().zip(&run.expert_weights) {
                for &expert in &chosen[slots.clone()] {
                    self.experts.write_all(&(expert as u16).to_le_bytes())?;
                }
                write_values(&mut self.expert_weights, &weights[slots.clone()])?;
            }
        }
        write_values(&mut self.hidden, &run.hidden)?;
        write_values(&mut self.residual, &run.residual)?;
        for (file, rows) in self.captured.iter_mut().zip(&run.captures) {
            write_values(file, rows)?;
        }
        self.sequences += 1;
        Ok(())
    }

    /// Writes what the buffers still hold.
    pub fn finish(mut self) -> io::Result<()> {
        [
            &mut self.text, &mut self.records, &mut self.logits, &mut self.best, &mut self.experts,
            &mut self.expert_weights, &mut self.hidden, &mut self.residual,
        ].into_iter().chain(&mut self.captured).try_for_each(Write::flush)
    }
}
