//! The model's own prediction block, which drafts the tokens after the next one.
//!
//! The block reads a token and the trunk's streams of the token before it, and
//! scores the token after. A draft goes on from the block's own streams.

use super::blocks::{rms_norm, Place, Stored};
use super::opinion::Form;
use super::{invalid, KeyValues, Reference};
use std::io;

/// One depth of the drafts that begin at each of `starts`. Rows follow `starts`.
#[derive(Debug)]
pub struct DraftStep {
    /// The tokens known when each draft begins. At depth 1 the row scores the
    /// token after them.
    pub starts: Vec<usize>,
    /// All the streams after the block. The next depth reads them.
    pub residual: Vec<f32>,
    /// The block's final mix, which the head reads.
    pub hidden: Vec<f32>,
    /// The experts of each row, best first. A place without an expert has `NO_EXPERT`.
    pub experts: Vec<u32>,
    pub expert_weights: Vec<f32>,
}

/// The streams of the token before each one. The first has none and reads zeros.
pub(super) fn streams_before(residual: &[f32], wide: usize) -> Vec<f32> {
    let mut streams = vec![0.0; residual.len()];
    if let Some(rest) = streams.get_mut(wide..) {
        rest.copy_from_slice(&residual[..residual.len() - wide]);
    }
    streams
}

impl Reference<'_> {
    /// Drafts of `depth` steps from each prefix of `tokens`, with `residual` from
    /// the run of the same tokens. A draft is fed the tokens of the text and not
    /// its own guesses, so every row scores a token that the text can hold.
    ///
    /// Depth 1 has a row for every prefix, because later rows attend to it. Deeper
    /// steps begin at `shortest` and end where the text has no token to score.
    pub fn draft(
        &self,
        tokens: &[u32],
        residual: &[f32],
        key_values: KeyValues,
        shortest: usize,
        depth: usize,
    ) -> io::Result<Vec<DraftStep>> {
        let wide = self.config.width * self.config.streams;
        if residual.len() != tokens.len() * wide {
            return Err(invalid(format!(
                "{} residual values do not fit {} tokens",
                residual.len(),
                tokens.len()
            )));
        }
        let mut streams = streams_before(residual, wide);
        let mut starts: Vec<_> = (1..=tokens.len()).collect();
        let mut places: Vec<_> = (0..tokens.len())
            .map(|position| Place {
                position,
                drafted: Vec::new(),
            })
            .collect();
        let mut stored = Stored::default();
        let mut rows = 0;
        let mut steps: Vec<DraftStep> = Vec::with_capacity(depth);
        for step in 0..depth {
            if let Some(last) = steps.last() {
                starts = (shortest.max(1)..tokens.len().saturating_sub(step)).collect();
                let sources = starts.iter().map(|start| start - last.starts[0]);
                streams = sources
                    .clone()
                    .flat_map(|row| &last.residual[row * wide..][..wide])
                    .copied()
                    .collect();
                places = sources
                    .enumerate()
                    .map(|(row, source)| {
                        let Place {
                            position,
                            mut drafted,
                        } = places[source].clone();
                        drafted.push(rows + row);
                        Place {
                            position: position + 1,
                            drafted,
                        }
                    })
                    .collect();
            }
            if starts.is_empty() {
                break;
            }
            rows += places.len();
            steps.push(self.predict(
                tokens,
                &streams,
                &mut stored,
                &places,
                starts.clone(),
                key_values,
                &Form::default(),
                None,
            )?);
        }
        Ok(steps)
    }

    /// Runs the block once over rows that read the tokens of their places. Each
    /// row attends to the positions of `seen`, or to those that the block selects.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict(
        &self,
        tokens: &[u32],
        streams: &[f32],
        stored: &mut Stored,
        places: &[Place],
        starts: Vec<usize>,
        key_values: KeyValues,
        form: &Form,
        seen: Option<Vec<Vec<usize>>>,
    ) -> io::Result<DraftStep> {
        let (block, width) = (&self.prediction, self.config.width);
        let read: Vec<_> = places.iter().map(|place| tokens[place.position]).collect();
        let mut embeddings = self.embeddings(&read)?;
        self.normalize(block.embedding_norm, &mut embeddings)?;
        // One norm covers all the streams of a token, unlike the norms of a mix.
        let norm = self.weights.whole(block.hidden_norm)?;
        let mut hidden = streams.to_vec();
        hidden
            .chunks_exact_mut(norm.len())
            .for_each(|row| rms_norm(row, &norm, self.config.epsilon));
        let joined: Vec<_> = hidden
            .chunks_exact(width)
            .enumerate()
            .flat_map(|(index, stream)| {
                let token = index / self.config.streams;
                [&embeddings[token * width..][..width], stream].concat()
            })
            .collect();
        let mut streams = self.multiply(block.projection, &joined)?;

        let mixed = self.mix(&block.mixer_mix, &streams)?;
        let attention = self.attend(
            &block.attention,
            stored,
            &mixed.output,
            places,
            key_values,
            seen,
        )?;
        self.combine(&mut streams, &mixed, &attention.output);
        let mixed = self.mix(&block.expert_mix, &streams)?;
        let experts = self.route(&block.experts, &mixed.output, form, None, None)?;
        self.combine(&mut streams, &mixed, &experts.output);
        if streams.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "The prediction block gives a non-finite value",
            ));
        }
        Ok(DraftStep {
            starts,
            hidden: self.mix(&block.output_mix, &streams)?.output,
            residual: streams,
            experts: experts.chosen,
            expert_weights: experts.weights,
        })
    }
}
