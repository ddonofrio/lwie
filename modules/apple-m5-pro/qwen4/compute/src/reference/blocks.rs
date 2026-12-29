//! The stages of a block. Every input and output holds one row for each token.

use super::opinion::{round_to_q4, Form};
use super::weights::dot;
use super::{KeyValues, Reference, Weakest};
use crate::gguf::Tensor;
use crate::qwen4::{Attention, Experts, Mix, Mixer, Recurrent};
use std::cmp::Ordering;
use std::io;

/// A mix of the streams into one row, and the weights that add the block's
/// output back to each stream. The final mix has no weights.
#[derive(Debug)]
pub struct Mixed {
    pub output: Vec<f32>,
    pub stream_weights: Vec<f32>,
}

/// Stands in `chosen` where a row runs fewer experts than the model's number.
pub const NO_EXPERT: u32 = u32::MAX;

#[derive(Debug)]
pub struct ExpertsOutput {
    pub output: Vec<f32>,
    /// The routed experts of each token, best first.
    pub chosen: Vec<u32>,
    pub weights: Vec<f32>,
}

/// The keys and values of the rows that an attention block has run. A sequence's
/// own rows come first, at the index of their position, and drafted rows follow.
#[derive(Debug, Default)]
pub struct Stored {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    /// The raw keys of the sparse selection, before the mean over a block.
    indexer_keys: Vec<f32>,
    /// The selection key of each complete block of the sequence's own rows.
    pub block_keys: Vec<f32>,
}

/// Where a row stands. It sees the sequence's own rows before its drafted ones.
#[derive(Debug, Clone)]
pub(super) struct Place {
    pub position: usize,
    /// The stored rows of the last positions up to this one, in order. Empty for
    /// one of the sequence's own rows.
    pub drafted: Vec<usize>,
}

impl Place {
    /// The first position that a drafted row holds.
    fn first_drafted(&self) -> usize {
        self.position + 1 - self.drafted.len()
    }

    /// The stored row of a position.
    fn row(&self, position: usize) -> usize {
        match position.checked_sub(self.first_drafted()) {
            Some(index) => self.drafted[index],
            None => position,
        }
    }
}

#[derive(Debug)]
pub struct AttentionOutput {
    pub output: Vec<f32>,
    /// The gated rows of all heads, which the output matrix multiplies.
    pub gated: Vec<f32>,
    /// The positions that each token attends to, in order.
    pub selected: Vec<Vec<usize>>,
}

/// The recurrent mixer of a block, with the values around its state.
#[derive(Debug)]
pub struct RecurrentOutput {
    /// Raw queries, keys and values, then the output gate, before its sigmoid.
    pub projected: Vec<f32>,
    /// The raw gates of the state: `b` of each value head, then `α`.
    pub beta_alpha: Vec<f32>,
    /// The gated rows that the output matrix reads.
    pub gated: Vec<f32>,
    pub output: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// ln(1 + e^x), without overflow.
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Divides by the root mean square and multiplies by the weights.
pub(super) fn rms_norm(row: &mut [f32], weights: &[f32], epsilon: f32) {
    let scale = 1.0 / (dot(row, row) / row.len() as f32 + epsilon).sqrt();
    for (value, weight) in row.iter_mut().zip(weights) {
        *value = *value * scale * weight;
    }
}

/// Higher values first, and the lower index first among equals.
fn best_first(values: &[f32]) -> impl Fn(&usize, &usize) -> Ordering + '_ {
    |a, b| values[*b].total_cmp(&values[*a]).then(a.cmp(b))
}

pub(super) fn softmax(values: &mut [f32]) {
    let highest = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    values
        .iter_mut()
        .for_each(|value| *value = (*value - highest).exp());
    let sum = values.iter().fold(0.0, |sum, value| sum + value);
    values.iter_mut().for_each(|value| *value /= sum);
}

/// Cosines and sines of one position, for the pairs `(i, i + pairs)` of a head.
struct Rotation(Vec<(f32, f32)>);

impl Rotation {
    /// The angle is computed in f64 and its cosine and sine are rounded to f32.
    fn new(position: usize, dimensions: usize, base: f64) -> Self {
        Self(
            (0..dimensions / 2)
                .map(|pair| {
                    let angle = position as f64 * base.powf(-2.0 * pair as f64 / dimensions as f64);
                    (angle.cos() as f32, angle.sin() as f32)
                })
                .collect(),
        )
    }

    /// Rotates the leading pairs and leaves the rest of the head.
    fn apply(&self, head: &mut [f32]) {
        let (first, rest) = head.split_at_mut(self.0.len());
        for ((x, y), (cos, sin)) in first.iter_mut().zip(rest).zip(&self.0) {
            (*x, *y) = (*x * cos - *y * sin, *x * sin + *y * cos);
        }
    }
}

/// Codes one stored row as Splash does and reads it back.
fn round_to_int8(row: &mut [f32]) {
    let highest = row
        .iter()
        .fold(0.0_f32, |highest, value| highest.max(value.abs()));
    if highest == 0.0 {
        return;
    }
    let scale = highest / 127.0;
    for value in row {
        *value = (*value * 127.0 / highest)
            .round_ties_even()
            .clamp(-127.0, 127.0)
            * scale;
    }
}

/// The nearest BF16 value, the even one from the middle.
fn round_to_bf16(value: &mut f32) {
    let bits = value.to_bits();
    *value = f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000);
}

/// The table rows of the token at `position`: for 2 and then 3 tokens, one row
/// for each head. The window reads the end token before the start of the
/// sequence, and from an end token backwards. The current token does not cut its
/// own window.
pub fn ngram_rows(
    tokens: &[u32],
    position: usize,
    end_token: u32,
    multipliers: &[u64],
    offsets: &[u64],
    sizes: &[u64],
) -> Vec<u64> {
    let mut window = vec![u64::from(end_token); multipliers.len()];
    window[0] = tokens[position].into();
    for back in 1..window.len().min(position + 1) {
        let token = tokens[position - back];
        if token == end_token {
            break;
        }
        window[back] = token.into();
    }
    let products: Vec<_> = window
        .iter()
        .zip(multipliers)
        .map(|(token, by)| token.wrapping_mul(*by))
        .collect();
    let per_size = sizes.len() / (multipliers.len() - 1);
    offsets
        .iter()
        .zip(sizes)
        .enumerate()
        .map(|(head, (offset, size))| {
            let length = head / per_size + 2;
            products[..length]
                .iter()
                .fold(0, |mixed, product| mixed ^ product)
                % size
                + offset
        })
        .collect()
}

impl Reference<'_> {
    pub fn mixer_mix(&self, block: usize, streams: &[f32]) -> io::Result<Mixed> {
        self.mix(&self.trunk.layers[block].mixer_mix, streams)
    }

    pub fn expert_mix(&self, block: usize, streams: &[f32]) -> io::Result<Mixed> {
        self.mix(&self.trunk.layers[block].expert_mix, streams)
    }

    pub(super) fn mix(&self, mix: &Mix, streams: &[f32]) -> io::Result<Mixed> {
        let (width, count) = (self.config.width, self.config.streams);
        let wide = width * count;
        let mut normalized = streams.to_vec();
        self.normalize(mix.norm, &mut normalized)?;

        // Inside a block, `down` holds one more row for each stream.
        let rank = mix.up.dimensions[0] as usize;
        let rows = mix.down.dimensions[1] as usize;
        let down = self.multiply(mix.down, &normalized)?;
        let share = 1.0 / count as f32;
        let (mut low, mut stream_weights) = (Vec::new(), Vec::new());
        for row in down.chunks_exact(rows) {
            low.extend(row[..rank].iter().map(|value| silu(value * share)));
            stream_weights.extend(row[rank..].iter().map(|value| 2.0 * sigmoid(value * share)));
        }
        let gates = self.multiply(mix.up, &low)?;

        let mut output = vec![0.0; streams.len() / count];
        self.weights
            .each(&mut output, width, wide, |token, output| {
                let row = token * wide..(token + 1) * wide;
                for (values, gates) in normalized[row.clone()]
                    .chunks_exact(width)
                    .zip(gates[row].chunks_exact(width))
                {
                    for ((sum, value), gate) in output.iter_mut().zip(values).zip(gates) {
                        *sum += value * sigmoid(*gate);
                    }
                }
                output.iter_mut().for_each(|value| *value *= share);
                Ok(())
            })?;
        Ok(Mixed {
            output,
            stream_weights,
        })
    }

    /// Adds a block's output to each stream with the weights of the mix it read.
    pub fn combine(&self, streams: &mut [f32], mixed: &Mixed, output: &[f32]) {
        let (width, count) = (self.config.width, self.config.streams);
        for (token, stream) in streams.chunks_exact_mut(width).enumerate() {
            let weight = mixed.stream_weights[token];
            for (value, added) in stream.iter_mut().zip(&output[token / count * width..]) {
                *value += added * weight;
            }
        }
    }

    /// Norms each stream of each token apart, with weights for all of them.
    pub(super) fn normalize(&self, weights: &Tensor, streams: &mut [f32]) -> io::Result<()> {
        let weights = self.weights.whole(weights)?;
        for (stream, weights) in streams
            .chunks_exact_mut(self.config.width)
            .zip(weights.chunks_exact(self.config.width).cycle())
        {
            rms_norm(stream, weights, self.config.epsilon);
        }
        Ok(())
    }

    /// Adds the n-gram embedding to the streams before the block that holds it.
    pub fn add_ngrams(&self, tokens: &[u32], streams: &mut [f32]) -> io::Result<()> {
        let ngram = &self.trunk.ngram;
        let (width, count, taps) = (self.config.width, self.config.streams, self.config.taps);
        let wide = width * count;
        let table_width = ngram.table.dimensions[0] as usize;
        let mut embedded = vec![0.0; tokens.len() * self.config.ngram_heads * table_width];
        let mut slots = embedded.chunks_exact_mut(table_width);
        for position in 0..tokens.len() {
            let rows = ngram_rows(
                tokens,
                position,
                self.config.end_token,
                ngram.layer_multipliers,
                ngram.head_offsets,
                ngram.head_vocab_sizes,
            );
            for (row, slot) in rows.into_iter().zip(&mut slots) {
                self.weights.rows(ngram.table, row as usize, slot)?;
            }
        }

        let mut keys = self.multiply(ngram.key, &embedded)?;
        self.normalize(ngram.key_norm, &mut keys)?;
        let values = self.multiply(ngram.value, &embedded)?;
        let mut queries = streams.to_vec();
        self.normalize(ngram.query_norm, &mut queries)?;

        let mut gated = vec![0.0; streams.len()];
        let root = 1.0 / (width as f32).sqrt();
        for (index, gated) in gated.chunks_exact_mut(width).enumerate() {
            let stream = index * width..(index + 1) * width;
            let score = dot(&keys[stream.clone()], &queries[stream]) * root;
            // A zero score has no sign, and its gate is one half.
            let sign = if score == 0.0 { 0.0 } else { score.signum() };
            let gate = sigmoid(sign * score.abs().max(1e-6).sqrt());
            for (gated, value) in gated.iter_mut().zip(&values[index / count * width..]) {
                *gated = value * gate;
            }
        }
        let mut history = gated.clone();
        self.normalize(ngram.convolution_norm, &mut history)?;
        let weights = self.weights.whole(ngram.convolution)?;
        // The taps are as far apart as the longest n-gram.
        let convolved = convolve(&history, wide, &weights, taps, self.config.ngram_size);
        for ((value, gated), convolved) in streams.iter_mut().zip(gated).zip(convolved) {
            *value += gated + silu(convolved);
        }
        Ok(())
    }

    /// The recurrent mixer or the attention of a block.
    pub fn mixer(
        &self,
        block: usize,
        input: &[f32],
        key_values: KeyValues,
    ) -> io::Result<Vec<f32>> {
        match &self.trunk.layers[block].mixer {
            Mixer::Recurrent(tensors) => Ok(self.recur(tensors, input)?.output),
            Mixer::Attention(tensors) => Ok(self.attend_text(tensors, input, key_values)?.0.output),
        }
    }

    /// The attention of a block with what it selected, or none in a recurrent block.
    pub fn attention(
        &self,
        block: usize,
        input: &[f32],
        key_values: KeyValues,
    ) -> io::Result<Option<AttentionOutput>> {
        Ok(self
            .attention_with_stored(block, input, key_values)?
            .map(|(output, _)| output))
    }

    /// As `attention`, with the keys and values that it stored.
    pub fn attention_with_stored(
        &self,
        block: usize,
        input: &[f32],
        key_values: KeyValues,
    ) -> io::Result<Option<(AttentionOutput, Stored)>> {
        match &self.trunk.layers[block].mixer {
            Mixer::Recurrent(_) => Ok(None),
            Mixer::Attention(tensors) => self.attend_text(tensors, input, key_values).map(Some),
        }
    }

    /// The recurrent mixer of a block with the values around its state, or none in
    /// an attention block.
    pub fn recurrent(&self, block: usize, input: &[f32]) -> io::Result<Option<RecurrentOutput>> {
        match &self.trunk.layers[block].mixer {
            Mixer::Recurrent(tensors) => self.recur(tensors, input).map(Some),
            Mixer::Attention(_) => Ok(None),
        }
    }

    fn recur(&self, tensors: &Recurrent, input: &[f32]) -> io::Result<RecurrentOutput> {
        let config = &self.config;
        let (size, heads) = (config.recurrent_head, config.recurrent_value_heads);
        let (keys_width, values_width) = (size * config.recurrent_key_heads, size * heads);
        let channels = 2 * keys_width + values_width;
        let tokens = input.len() / config.width;

        // Rows of queries, keys and values, then of the output gate.
        let projected = self.multiply(tensors.qkv_gate, input)?;
        let projected_width = channels + values_width;
        let raw: Vec<f32> = projected
            .chunks_exact(projected_width)
            .flat_map(|row| &row[..channels])
            .copied()
            .collect();
        let taps = self.weights.whole(tensors.convolution)?;
        let mut mixed = convolve(&raw, channels, &taps, config.taps, 1);
        mixed.iter_mut().for_each(|value| *value = silu(*value));
        for row in mixed.chunks_exact_mut(channels) {
            for head in row[..2 * keys_width].chunks_exact_mut(size) {
                let scale = 1.0 / (dot(head, head) + config.epsilon).sqrt();
                head.iter_mut().for_each(|value| *value *= scale);
            }
        }

        let beta_alpha = self.multiply(tensors.beta_alpha, input)?;
        let (a, bias) = (
            self.weights.whole(tensors.a)?,
            self.weights.whole(tensors.dt_bias)?,
        );
        let norm = self.weights.whole(tensors.norm)?;
        let root = 1.0 / (size as f32).sqrt();
        // Each value head goes through all tokens on its own.
        let mut lines = vec![0.0; tokens * values_width];
        self.weights.each(
            &mut lines,
            tokens * size,
            3 * tokens * size * size,
            |head, line| {
                let mut state = vec![0.0; size * size];
                // The key heads repeat in order over the value heads.
                let key_head = head % config.recurrent_key_heads;
                for (token, output) in line.chunks_exact_mut(size).enumerate() {
                    let row = &mixed[token * channels..][..channels];
                    let query = &row[key_head * size..][..size];
                    let key = &row[keys_width + key_head * size..][..size];
                    let value = &row[2 * keys_width + head * size..][..size];
                    let gates = &beta_alpha[token * 2 * heads..][..2 * heads];
                    let beta = sigmoid(gates[head]);
                    let decay = (softplus(gates[heads + head] + bias[head]) * a[head]).exp();
                    for ((output, value), state) in output
                        .iter_mut()
                        .zip(value)
                        .zip(state.chunks_exact_mut(size))
                    {
                        state.iter_mut().for_each(|state| *state *= decay);
                        let delta = (value - dot(state, key)) * beta;
                        state
                            .iter_mut()
                            .zip(key)
                            .for_each(|(state, key)| *state += delta * key);
                        *output = dot(state, query) * root;
                    }
                    rms_norm(output, &norm, config.epsilon);
                    let gate = &projected[token * projected_width + channels + head * size..];
                    output
                        .iter_mut()
                        .zip(gate)
                        .for_each(|(output, gate)| *output *= sigmoid(*gate));
                }
                Ok(())
            },
        )?;
        let mut gated = Vec::with_capacity(lines.len());
        for token in 0..tokens {
            for line in lines.chunks_exact(tokens * size) {
                gated.extend_from_slice(&line[token * size..][..size]);
            }
        }
        let output = self.multiply(tensors.output, &gated)?;
        Ok(RecurrentOutput {
            projected,
            beta_alpha,
            gated,
            output,
        })
    }

    /// The attention over a sequence from its start.
    fn attend_text(
        &self,
        tensors: &Attention,
        input: &[f32],
        key_values: KeyValues,
    ) -> io::Result<(AttentionOutput, Stored)> {
        let places: Vec<_> = (0..input.len() / self.config.width)
            .map(|position| Place {
                position,
                drafted: Vec::new(),
            })
            .collect();
        let mut stored = Stored::default();
        let output = self.attend(tensors, &mut stored, input, &places, key_values, None)?;
        Ok((output, stored))
    }

    /// Stores the keys and values of the input rows, then attends from each row to
    /// what its place sees, or to the positions of `seen`.
    pub(super) fn attend(
        &self,
        tensors: &Attention,
        stored: &mut Stored,
        input: &[f32],
        places: &[Place],
        key_values: KeyValues,
        seen: Option<Vec<Vec<usize>>>,
    ) -> io::Result<AttentionOutput> {
        let config = &self.config;
        let (heads, size) = (config.heads, config.head);
        let tokens = places.len();
        let end = places
            .iter()
            .map(|place| place.position + 1)
            .max()
            .unwrap_or(0);
        let rotations: Vec<_> = (0..end)
            .map(|position| Rotation::new(position, config.rope_dimensions, config.rope_base))
            .collect();
        let selected = match seen {
            Some(seen) => seen,
            None => self.select(tensors, stored, input, places, &rotations, key_values)?,
        };

        let mut queries = self.multiply(tensors.q, input)?;
        let mut keys = self.multiply(tensors.k, input)?;
        let mut values = self.multiply(tensors.v, input)?;
        let (q_norm, k_norm) = (
            self.weights.whole(tensors.q_norm)?,
            self.weights.whole(tensors.k_norm)?,
        );
        let kv_width = config.kv_heads * size;
        for (token, place) in places.iter().enumerate() {
            let rotation = &rotations[place.position];
            // A head's query, then its output gate.
            for pair in
                queries[token * 2 * heads * size..][..2 * heads * size].chunks_exact_mut(2 * size)
            {
                rms_norm(&mut pair[..size], &q_norm, config.epsilon);
                rotation.apply(&mut pair[..size]);
            }
            for key in keys[token * kv_width..][..kv_width].chunks_exact_mut(size) {
                rms_norm(key, &k_norm, config.epsilon);
                rotation.apply(key);
            }
        }
        if key_values != KeyValues::F32 {
            keys.chunks_exact_mut(size)
                .chain(values.chunks_exact_mut(size))
                .for_each(round_to_int8);
        }
        stored.keys.extend(keys);
        stored.values.extend(values);
        let (keys, values) = (&stored.keys, &stored.values);

        let root = 1.0 / (size as f32).sqrt();
        let shared = heads / config.kv_heads;
        let mut joined = vec![0.0; tokens * heads * size];
        let cost = heads * size * 2 * tokens.min(config.budget);
        self.weights
            .each(&mut joined, heads * size, cost, |token, row| {
                for (head, output) in row.chunks_exact_mut(size).enumerate() {
                    let pair = &queries[(token * heads + head) * 2 * size..][..2 * size];
                    let (query, gate) = pair.split_at(size);
                    let stored = |position| {
                        (places[token].row(position) * config.kv_heads + head / shared) * size
                    };
                    let mut weights: Vec<_> = selected[token]
                        .iter()
                        .map(|&position| dot(query, &keys[stored(position)..][..size]) * root)
                        .collect();
                    softmax(&mut weights);
                    for (weight, &position) in weights.iter().zip(&selected[token]) {
                        for (output, value) in output.iter_mut().zip(&values[stored(position)..]) {
                            *output += weight * value;
                        }
                    }
                    output
                        .iter_mut()
                        .zip(gate)
                        .for_each(|(output, gate)| *output *= sigmoid(*gate));
                }
                Ok(())
            })?;
        Ok(AttentionOutput {
            output: self.multiply(tensors.output, &joined)?,
            gated: joined,
            selected,
        })
    }

    /// The positions that each row attends to: those of its best complete blocks,
    /// and those after its last complete block up to itself.
    fn select(
        &self,
        tensors: &Attention,
        stored: &mut Stored,
        input: &[f32],
        places: &[Place],
        rotations: &[Rotation],
        key_values: KeyValues,
    ) -> io::Result<Vec<Vec<usize>>> {
        let config = &self.config;
        let (heads, size, pool) = (config.indexer_heads, config.indexer_head, config.pool);
        let mut queries = self.multiply(tensors.indexer_q, input)?;
        let norm = self.weights.whole(tensors.indexer_q_norm)?;
        for (row, place) in queries.chunks_exact_mut(heads * size).zip(places) {
            for query in row.chunks_exact_mut(size) {
                rms_norm(query, &norm, config.epsilon);
                rotations[place.position].apply(query);
            }
        }
        stored
            .indexer_keys
            .extend(self.multiply(tensors.indexer_k, input)?);
        let norm = self.weights.whole(tensors.indexer_k_norm)?;
        // One key for each complete block: the mean of its raw keys, then the norm,
        // then the rotation of its first position.
        let block_key = |raw: &[f32], place: &Place, block: usize| {
            let mut key = vec![0.0; size];
            for position in block * pool..(block + 1) * pool {
                let member = &raw[place.row(position) * size..][..size];
                key.iter_mut()
                    .zip(member)
                    .for_each(|(sum, value)| *sum += value);
            }
            key.iter_mut().for_each(|value| *value *= 1.0 / pool as f32);
            rms_norm(&mut key, &norm, config.epsilon);
            rotations[block * pool].apply(&mut key);
            if key_values == KeyValues::Int8Bf16 {
                key.iter_mut().for_each(round_to_bf16);
            }
            key
        };
        for place in places
            .iter()
            .filter(|place| place.drafted.is_empty() && (place.position + 1) % pool == 0)
        {
            stored.block_keys.extend(block_key(
                &stored.indexer_keys,
                place,
                place.position / pool,
            ));
        }

        let root = 1.0 / (size as f32).sqrt();
        Ok(queries
            .chunks_exact(heads * size)
            .zip(places)
            .map(|(row, place)| {
                let complete = (place.position + 1) / pool;
                // The blocks without a drafted row share their keys.
                let own = complete.min(place.first_drafted() / pool);
                let drafted: Vec<f32> = (own..complete)
                    .flat_map(|block| block_key(&stored.indexer_keys, place, block))
                    .collect();
                let keys = stored.block_keys[..own * size]
                    .chunks_exact(size)
                    .chain(drafted.chunks_exact(size));
                let scores: Vec<f32> = keys
                    .map(|key| {
                        row.chunks_exact(size)
                            .fold(0.0, |sum, query| sum + dot(query, key).max(0.0))
                            * root
                    })
                    .collect();
                let mut best: Vec<usize> = (0..complete).collect();
                best.sort_unstable_by(best_first(&scores));
                best.truncate(config.budget / pool);
                best.sort_unstable();
                best.into_iter()
                    .flat_map(|block| block * pool..(block + 1) * pool)
                    .chain(complete * pool..place.position + 1)
                    .collect()
            })
            .collect())
    }

    /// The routed experts and the shared one.
    pub fn experts(&self, block: usize, input: &[f32]) -> io::Result<ExpertsOutput> {
        self.route(
            &self.trunk.layers[block].experts,
            input,
            &Form::default(),
            None,
            None,
        )
    }

    /// The `count` experts that a block's router scores highest for each row, best
    /// first, and their raw scores.
    pub fn best_experts(
        &self,
        block: usize,
        input: &[f32],
        count: usize,
    ) -> io::Result<(Vec<u32>, Vec<f32>)> {
        self.best(&self.trunk.layers[block].experts, input, count)
    }

    fn best(
        &self,
        tensors: &Experts,
        input: &[f32],
        count: usize,
    ) -> io::Result<(Vec<u32>, Vec<f32>)> {
        let all = tensors.router.dimensions[1] as usize;
        let (mut chosen, mut best_scores) = (Vec::new(), Vec::new());
        for scores in self.multiply(tensors.router, input)?.chunks_exact(all) {
            let mut best: Vec<usize> = (0..all).collect();
            best.sort_unstable_by(best_first(scores));
            best.truncate(count);
            best_scores.extend(best.iter().map(|&expert| scores[expert]));
            chosen.extend(best.into_iter().map(|expert| expert as u32));
        }
        Ok((chosen, best_scores))
    }

    /// With `given`, those experts of each token run in place of the ones that `form`
    /// chooses. With `weakest`, the weights of the experts that it leaves out are zero
    /// in the result.
    pub(super) fn route(
        &self,
        tensors: &Experts,
        input: &[f32],
        form: &Form,
        given: Option<&[u32]>,
        weakest: Option<&Weakest>,
    ) -> io::Result<ExpertsOutput> {
        let (width, used, inner) = (
            self.config.width,
            self.config.experts_used,
            self.config.expert_width,
        );
        let tokens = input.len() / width;
        let count = tensors.router.dimensions[1] as usize;

        // A row that runs fewer experts has empty places at the end, of weight 0.
        let (mut chosen, mut weights) = (vec![NO_EXPERT; tokens * used], vec![0.0; tokens * used]);
        for (row, scores) in self
            .multiply(tensors.router, input)?
            .chunks_exact(count)
            .enumerate()
        {
            let slots = row * used..(row + 1) * used;
            if let Some(given) = given {
                chosen[slots.clone()].copy_from_slice(&given[slots.clone()]);
                for slot in slots.clone() {
                    weights[slot] = scores[given[slot] as usize];
                }
                softmax(&mut weights[slots]);
                continue;
            }
            let mut order: Vec<usize> = (0..count).collect();
            order.sort_unstable_by(best_first(scores));
            let (experts, shares) = form.choose(scores, order, used);
            for (slot, (expert, share)) in slots.zip(experts.into_iter().zip(shares)) {
                (chosen[slot], weights[slot]) = (expert as u32, share);
            }
        }
        if let Some(weakest) = weakest {
            weights
                .chunks_exact_mut(used)
                .for_each(|row| weakest.apply(row));
        }

        // Each expert runs once, over the tokens that chose it.
        let mut parts = vec![0.0; tokens * used * width];
        let rounding = if form.coarse {
            round_to_q4
        } else {
            |_: &mut [f32]| {}
        };
        for expert in 0..count {
            let slots: Vec<_> = (0..chosen.len())
                .filter(|&slot| chosen[slot] as usize == expert)
                .collect();
            if slots.is_empty() {
                continue;
            }
            let input: Vec<_> = slots
                .iter()
                .flat_map(|slot| &input[slot / used * width..][..width])
                .copied()
                .collect();
            let mut hidden = self.weights.multiply_rounded(
                tensors.gate,
                expert * inner,
                inner,
                &input,
                rounding,
            )?;
            let up = self.weights.multiply_rounded(
                tensors.up,
                expert * inner,
                inner,
                &input,
                rounding,
            )?;
            hidden
                .iter_mut()
                .zip(up)
                .for_each(|(gate, up)| *gate = silu(*gate) * up);
            let output = self.weights.multiply_rounded(
                tensors.down,
                expert * width,
                width,
                &hidden,
                rounding,
            )?;
            for (slot, output) in slots.into_iter().zip(output.chunks_exact(width)) {
                parts[slot * width..][..width].copy_from_slice(output);
            }
        }

        let mut hidden = self.multiply(tensors.shared_gate, input)?;
        let up = self.multiply(tensors.shared_up, input)?;
        hidden
            .iter_mut()
            .zip(up)
            .for_each(|(gate, up)| *gate = silu(*gate) * up);
        let shared = self.multiply(tensors.shared_down, &hidden)?;
        let shared_gates = self.multiply(tensors.shared_router, input)?;

        // The routed experts are added best first, then the shared one.
        let mut output = vec![0.0; input.len()];
        for (token, output) in output.chunks_exact_mut(width).enumerate() {
            for slot in token * used..(token + 1) * used {
                for (sum, value) in output.iter_mut().zip(&parts[slot * width..]) {
                    *sum += value * weights[slot];
                }
            }
            let gate = sigmoid(shared_gates[token]);
            for (sum, value) in output.iter_mut().zip(&shared[token * width..]) {
                *sum += value * gate;
            }
        }
        Ok(ExpertsOutput {
            output,
            chosen,
            weights,
        })
    }
}

/// A causal convolution of each channel on its own. The first tap of a channel
/// multiplies the oldest row, and rows before the sequence are zero.
fn convolve(
    rows: &[f32],
    channels: usize,
    weights: &[f32],
    taps: usize,
    distance: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; rows.len()];
    for (token, output) in output.chunks_exact_mut(channels).enumerate() {
        for tap in 0..taps {
            let Some(source) = token.checked_sub((taps - 1 - tap) * distance) else {
                continue;
            };
            for (channel, (sum, value)) in output
                .iter_mut()
                .zip(&rows[source * channels..])
                .enumerate()
            {
                *sum += weights[channel * taps + tap] * value;
            }
        }
    }
    output
}
