//! Sampling with the model authors' recommended parameters, from the exact
//! top candidates the GPU selects.
//!
//! The chain and its arithmetic are llama.cpp's (`common/sampling.cpp` and
//! `src/llama-sampler.cpp` at tag b13368), in its default order: penalties,
//! top-k, top-p, min-p, temperature, then the draw. Temperature comes last,
//! so top-p and min-p judge the untempered scores. Every stage after top-k
//! reads only the k survivors, so the k highest scores, exact, are all the
//! chain needs; penalties, which come first, can only lower a score (they
//! are refused otherwise), so `k` plus the number of distinct penalized IDs
//! (at most `penalty_last_n`) candidates always hold the penalized top k.
//!
//! The draw at a position uses a number that is a function of the seed and
//! of the position alone, never of a shared stream: the token sampled at a
//! position depends only on that position's scores, the IDs before it and
//! the seed, so a speculative pass that checks a proposal against it
//! returns exactly what plain sampled steps return.
use std::{collections::HashMap, io};

/// The most candidates the GPU selection returns.
pub const MAX_CANDIDATES: usize = 128;
/// The longest window a penalty may look back over.
pub const MAX_PENALTY_WINDOW: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// 0 (or below) picks the highest score.
    pub temperature: f32,
    /// At least 1; the chain needs a top-k for exact selection.
    pub top_k: usize,
    /// 1 disables it.
    pub top_p: f32,
    /// 0 disables it.
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// 1 disables it.
    pub repeat_penalty: f32,
    /// IDs looked back over by the penalties, prompt included.
    pub penalty_last_n: usize,
    pub seed: u64,
}

fn invalid(message: impl Into<String>) -> io::Error { io::Error::new(io::ErrorKind::InvalidInput, message.into()) }

impl Params {
    /// The recommended parameters of Tesslate/OmniCoder-9B's model card
    /// (temperature 0.6, top-p 0.95, top-k 20, presence penalty 0), which
    /// are also Qwen/Qwen3.5-9B's for thinking on precise coding tasks
    /// (with min-p 0 and repetition penalty 1). Penalties stay off.
    pub fn recommended(seed: u64) -> Self {
        Self { temperature: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0,
            frequency_penalty: 0.0, repeat_penalty: 1.0, penalty_last_n: 64, seed }
    }

    pub fn penalized(&self) -> bool {
        self.penalty_last_n > 0
            && (self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repeat_penalty != 1.0)
    }

    /// Candidates the selection must return for the chain to be exact.
    pub fn candidates(&self) -> usize {
        self.top_k + if self.penalized() { self.penalty_last_n } else { 0 }
    }

    /// Seeds of the decode step's first selection: four, as greedy selection
    /// takes, when [`partial_survivors`] can often settle the chain from
    /// them; all the candidates when it never can.
    pub fn first_seeds(&self) -> usize {
        if self.penalized() || self.top_p >= 1.0 { self.candidates() } else { self.candidates().min(4) }
    }

    pub fn validate(&self) -> io::Result<()> {
        let finite = [self.temperature, self.top_p, self.min_p, self.presence_penalty, self.frequency_penalty,
            self.repeat_penalty].iter().all(|v| v.is_finite());
        if !finite { return Err(invalid("Sampling parameters must be finite")); }
        if self.top_k == 0 { return Err(invalid("top_k must be at least 1")); }
        if self.penalized() && self.penalty_last_n > MAX_PENALTY_WINDOW {
            return Err(invalid(format!("penalty_last_n must be at most {MAX_PENALTY_WINDOW}")));
        }
        if self.presence_penalty < 0.0 || self.frequency_penalty < 0.0 || self.repeat_penalty < 1.0 {
            return Err(invalid("Penalties may only lower scores: presence and frequency >= 0, repeat >= 1"));
        }
        if self.candidates() > MAX_CANDIDATES {
            return Err(invalid(format!("top_k plus the penalty window must be at most {MAX_CANDIDATES}")));
        }
        Ok(())
    }

    /// `recommended`, `greedy`, or `key=value` pairs separated by commas over
    /// the recommended ones: temp, top_k, top_p, min_p, presence, frequency,
    /// repeat, last_n, seed (e.g. `recommended,seed=7` or `temp=1,top_k=40`).
    pub fn parse(text: &str) -> io::Result<Self> {
        let mut params = Self::recommended(0);
        for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match item {
                "recommended" => { params = Self { seed: params.seed, ..Self::recommended(0) }; continue; }
                "greedy" => { params.temperature = 0.0; params.top_k = 1; continue; }
                _ => {}
            }
            let (key, value) = item.split_once('=').ok_or_else(|| invalid(format!("Unknown sampling setting {item}")))?;
            let float = || value.parse::<f32>().map_err(|_| invalid(format!("Bad value for {key}")));
            let count = || value.parse::<usize>().map_err(|_| invalid(format!("Bad value for {key}")));
            match key {
                "temp" | "temperature" => params.temperature = float()?,
                "top_k" => params.top_k = count()?,
                "top_p" => params.top_p = float()?,
                "min_p" => params.min_p = float()?,
                "presence" | "presence_penalty" => params.presence_penalty = float()?,
                "frequency" | "frequency_penalty" => params.frequency_penalty = float()?,
                "repeat" | "repeat_penalty" => params.repeat_penalty = float()?,
                "last_n" | "penalty_last_n" => params.penalty_last_n = count()?,
                "seed" => params.seed = value.parse().map_err(|_| invalid("Bad value for seed"))?,
                _ => return Err(invalid(format!("Unknown sampling setting {key}"))),
            }
        }
        params.validate()?;
        Ok(params)
    }
}

/// A candidate: token ID and score.
pub type Candidate = (u32, f32);

/// Order by score, highest first, ties to the smaller ID (the GPU
/// arg-max's rule); NaNs last.
fn order(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    match (a.1.is_nan(), b.1.is_nan()) {
        (false, false) => b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)),
        (x, y) => x.cmp(&y).then(a.0.cmp(&b.0)),
    }
}

/// The `n` best candidates of `scores`, given as (ID, score), in the
/// sampler's order. NaN scores are dropped.
pub fn top(mut scores: Vec<Candidate>, n: usize) -> Vec<Candidate> {
    scores.retain(|c| !c.1.is_nan());
    let n = n.min(scores.len());
    if n == 0 { return Vec::new(); }
    if n < scores.len() { scores.select_nth_unstable_by(n - 1, order); scores.truncate(n); }
    scores.sort_unstable_by(order);
    scores
}

/// The uniform number in [0, 1) of position `position` under `seed`:
/// SplitMix64 of the seed mixed with the position, 53 bits.
pub fn uniform(seed: u64, position: u64) -> f64 {
    fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    (mix(seed ^ mix(position)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Counts of each ID in the last `penalty_last_n` IDs of `history`.
fn window(params: &Params, history: &[u32]) -> HashMap<u32, i32> {
    let mut counts = HashMap::new();
    for &id in &history[history.len().saturating_sub(params.penalty_last_n)..] { *counts.entry(id).or_insert(0) += 1; }
    counts
}

/// llama.cpp's penalty arithmetic on one score.
fn penalize(params: &Params, logit: f32, count: i32) -> f32 {
    let mut l = if logit <= 0.0 { logit * params.repeat_penalty } else { logit / params.repeat_penalty };
    l -= count as f32 * params.frequency_penalty + if count > 0 { params.presence_penalty } else { 0.0 };
    l
}

/// The chain up to the draw on `candidates` (the exact best, in the
/// sampler's order, at least `params.candidates()` of them unless the
/// vocabulary is smaller): the survivors with their final logits, best first.
fn survivors(params: &Params, candidates: &[Candidate], history: &[u32]) -> Vec<Candidate> {
    let mut cur: Vec<Candidate> = candidates.to_vec();
    if params.penalized() {
        let counts = window(params, history);
        for c in &mut cur {
            if let Some(&n) = counts.get(&c.0) { c.1 = penalize(params, c.1, n); }
        }
        cur.sort_by(order);
    }
    cur.truncate(params.top_k);
    if cur.is_empty() { return cur; }
    if params.top_p < 1.0 {
        // llama_sampler_softmax_impl then the cumulative walk, in f32.
        let max = cur[0].1;
        let mut sum = 0.0f32;
        let mut p: Vec<f32> = cur.iter().map(|c| { let e = (c.1 - max).exp(); sum += e; e }).collect();
        for v in &mut p { *v /= sum; }
        let mut cum = 0.0f32;
        let mut last = cur.len();
        for (i, v) in p.iter().enumerate() {
            cum += v;
            if cum >= params.top_p { last = i + 1; break; }
        }
        cur.truncate(last);
    }
    after_top_p(params, cur)
}

/// The stages after top-p: min-p and temperature.
fn after_top_p(params: &Params, mut cur: Vec<Candidate>) -> Vec<Candidate> {
    if cur.is_empty() { return cur; }
    if params.min_p > 0.0 {
        let floor = cur[0].1 + params.min_p.ln();
        let keep = 1 + cur[1..].iter().take_while(|c| c.1 >= floor).count();
        cur.truncate(keep);
    }
    if params.temperature <= 0.0 {
        cur.truncate(1);
    } else {
        for c in &mut cur { c.1 /= params.temperature; }
    }
    cur
}

/// Relative margin by which a top-p decision from bounds must clear the
/// threshold, far above the rounding of the chain's f32 sums.
const MARGIN: f64 = 1e-4;

/// The survivors of the chain when only `known` is known: the exact
/// candidates at or above `below`, in the sampler's order, every other
/// score being below `below`. `Some` only when every value the unknown
/// scores could take gives the same survivors (the same top-p cut, with a
/// margin), which are then those of [`distribution`] over the true best
/// candidates; `None` when the chain needs more candidates. Without
/// penalties only.
pub fn partial_survivors(params: &Params, known: &[Candidate], below: f32) -> Option<Vec<Candidate>> {
    if params.penalized() || known.is_empty() { return None; }
    if known.len() >= params.top_k { return Some(survivors(params, known, &[])); }
    if params.top_p >= 1.0 || !below.is_finite() { return None; }
    let max = f64::from(known[0].1);
    let e: Vec<f64> = known.iter().map(|c| (f64::from(c.1) - max).exp()).collect();
    let lo: f64 = e.iter().sum();
    let hi = lo + (params.top_k - known.len()) as f64 * (f64::from(below) - max).exp();
    let p = f64::from(params.top_p);
    let mut cum = 0.0;
    for (i, v) in e.iter().enumerate() {
        cum += v;
        // Stops here whatever the unknown scores are.
        if cum / hi >= p * (1.0 + MARGIN) { return Some(after_top_p(params, known[..=i].to_vec())); }
        // Might stop here or later: undecided.
        if cum / lo >= p * (1.0 - MARGIN) { return None; }
    }
    None
}

/// Which tokens can follow, for a reply that has to keep to a format.
pub trait Rule: Send {
    /// The tokens that can come after `reply`, a bit for each, the lowest of the first word
    /// for token 0, or `None` for all of them. `reply` is any beginning of the reply, and one
    /// that breaks the rule itself has no token.
    fn admitted(&mut self, reply: &[u32]) -> io::Result<Option<Vec<u32>>>;
}

/// The token at `position` where only those of `admitted` can come, as [`choose`] draws it
/// from the scores without the others. `known` holds the exact candidates at or above
/// `below`, in the sampler's order, or every token when `below` is `None`. `None` when the
/// chain needs more candidates, or when none is admitted.
pub fn choose_admitted(
    params: &Params,
    known: &[Candidate],
    below: Option<f32>,
    admitted: &[u32],
    history: &[u32],
    position: u64,
) -> Option<u32> {
    let kept: Vec<Candidate> = known
        .iter()
        .copied()
        .filter(|c| {
            admitted
                .get(c.0 as usize / 32)
                .is_some_and(|w| w >> (c.0 % 32) & 1 == 1)
        })
        .collect();
    let needed = params.candidates();
    match below {
        Some(_) if kept.len() >= needed => (),
        Some(below) => return draw(params, &partial_survivors(params, &kept, below)?, position),
        None => (),
    }
    choose(params, &kept[..kept.len().min(needed)], history, position)
}

/// The tokens after each of `inputs`, the IDs that a pass read, under a rule. `choose` gives
/// that of a position, or `None` where nothing can come, as after the end of a reply. The
/// verdict goes no further than the first proposal that differs, and a caller no further
/// than the end, so the positions after either repeat the last token.
pub fn held_pass(inputs: &[u32], mut choose: impl FnMut(usize) -> io::Result<Option<u32>>) -> io::Result<Vec<u32>> {
    let mut tokens: Vec<u32> = Vec::with_capacity(inputs.len());
    for i in 0..inputs.len() {
        if i > 0 && tokens[i - 1] != inputs[i] { break; }
        match choose(i)? {
            Some(id) => tokens.push(id),
            None if i > 0 => break,
            None => return Err(io::Error::other("The rule of the reply admits no token")),
        }
    }
    let last = tokens.last().copied().unwrap_or_default();
    tokens.resize(inputs.len(), last);
    Ok(tokens)
}

/// The probability of each surviving ID, best first, as the draw sees them.
pub fn distribution(params: &Params, candidates: &[Candidate], history: &[u32]) -> Vec<(u32, f64)> {
    let cur = survivors(params, candidates, history);
    if cur.len() == 1 { return vec![(cur[0].0, 1.0)]; }
    let max = cur.first().map_or(0.0, |c| c.1);
    let p: Vec<f32> = cur.iter().map(|c| (c.1 - max).exp()).collect();
    let sum: f64 = p.iter().map(|&v| f64::from(v)).sum();
    cur.iter().zip(p).map(|(c, v)| (c.0, f64::from(v) / sum)).collect()
}

/// The token at `position` (the number of IDs before it): llama.cpp's draw,
/// the first survivor at which the running sum of probabilities reaches the
/// position's uniform number. `history` holds the IDs before it.
pub fn choose(params: &Params, candidates: &[Candidate], history: &[u32], position: u64) -> Option<u32> {
    draw(params, &survivors(params, candidates, history), position)
}

/// The draw of [`choose`] over the chain's survivors.
pub fn draw(params: &Params, cur: &[Candidate], position: u64) -> Option<u32> {
    if cur.len() <= 1 { return cur.first().map(|c| c.0); }
    let max = cur[0].1;
    let p: Vec<f32> = cur.iter().map(|c| (c.1 - max).exp()).collect();
    let sum: f64 = p.iter().map(|&v| f64::from(v)).sum();
    let target = sum * uniform(params.seed, position);
    let mut run = 0.0f64;
    for (c, v) in cur.iter().zip(&p) {
        run += f64::from(*v);
        if run >= target { return Some(c.0); }
    }
    cur.last().map(|c| c.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain implementation of the chain over a whole score vector, written
    /// stage by stage from llama.cpp's definitions without the candidate list.
    fn reference(params: &Params, scores: &[f32], history: &[u32]) -> Vec<(u32, f64)> {
        let mut logits = scores.to_vec();
        if params.penalized() {
            let start = history.len().saturating_sub(params.penalty_last_n);
            for (id, l) in logits.iter_mut().enumerate() {
                let n = history[start..].iter().filter(|&&h| h as usize == id).count() as i32;
                if n > 0 {
                    *l = if *l <= 0.0 { *l * params.repeat_penalty } else { *l / params.repeat_penalty };
                    *l -= n as f32 * params.frequency_penalty + params.presence_penalty;
                }
            }
        }
        let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
        ids.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap().then(a.cmp(&b)));
        ids.truncate(params.top_k);
        let mut kept: Vec<(u32, f32)> = ids.iter().map(|&i| (i, logits[i as usize])).collect();
        if params.top_p < 1.0 {
            let max = kept[0].1;
            let e: Vec<f32> = kept.iter().map(|k| (k.1 - max).exp()).collect();
            let total: f32 = e.iter().sum();
            let mut cum = 0.0f32;
            let mut n = kept.len();
            for (i, v) in e.iter().enumerate() {
                cum += v / total;
                if cum >= params.top_p { n = i + 1; break; }
            }
            kept.truncate(n);
        }
        if params.min_p > 0.0 {
            let floor = kept[0].1 + params.min_p.ln();
            let mut n = 1;
            while n < kept.len() && kept[n].1 >= floor { n += 1; }
            kept.truncate(n);
        }
        if params.temperature <= 0.0 { return vec![(kept[0].0, 1.0)]; }
        if kept.len() == 1 { return vec![(kept[0].0, 1.0)]; }
        let scaled: Vec<f32> = kept.iter().map(|k| k.1 / params.temperature).collect();
        let e: Vec<f32> = scaled.iter().map(|&s| (s - scaled[0]).exp()).collect();
        let total: f64 = e.iter().map(|&v| f64::from(v)).sum();
        kept.iter().zip(e).map(|(k, v)| (k.0, f64::from(v) / total)).collect()
    }

    /// Deterministic synthetic scores: a few high ones over a broad body,
    /// with repeated values to exercise ties.
    fn scores(seed: u64, n: usize) -> Vec<f32> {
        (0..n).map(|i| {
            let u = uniform(seed, i as u64);
            let base = (u * 20.0 - 10.0) as f32;
            if i % 97 == 0 { base + 8.0 } else if i % 131 == 0 { 3.25 } else { base }
        }).collect()
    }

    fn candidates(scores: &[f32], n: usize) -> Vec<Candidate> {
        top(scores.iter().enumerate().map(|(i, &s)| (i as u32, s)).collect(), n)
    }

    fn settings() -> Vec<Params> {
        let r = Params::recommended(1);
        vec![
            r,
            Params { temperature: 1.0, top_p: 0.8, top_k: 20, ..r },
            Params { temperature: 0.7, top_p: 1.0, top_k: 40, min_p: 0.05, ..r },
            Params { temperature: 1.0, top_p: 0.95, top_k: 64, presence_penalty: 1.5, ..r },
            Params { temperature: 0.8, top_p: 0.9, top_k: 30, frequency_penalty: 0.4, repeat_penalty: 1.1, penalty_last_n: 32, ..r },
            Params { temperature: 2.0, top_p: 0.5, top_k: 5, min_p: 0.2, presence_penalty: 2.0, ..r },
        ]
    }

    #[test]
    fn the_candidate_chain_has_the_distribution_of_the_whole_vector_chain() {
        for case in 0..40u64 {
            let s = scores(case, 5000);
            // History with IDs among the best ones, so that penalties move the top k.
            let best = candidates(&s, 200);
            let history: Vec<u32> = (0..80).map(|i| best[(i * 7 + case as usize) % 200].0).collect();
            for params in settings() {
                params.validate().unwrap();
                let fast = distribution(&params, &candidates(&s, params.candidates()), &history);
                let plain = reference(&params, &s, &history);
                assert_eq!(fast.len(), plain.len(), "case {case} {params:?}");
                for (a, b) in fast.iter().zip(&plain) {
                    assert_eq!(a.0, b.0, "case {case} {params:?}");
                    assert!((a.1 - b.1).abs() <= 1e-12, "case {case} {params:?}: {} {}", a.1, b.1);
                }
                let total: f64 = fast.iter().map(|p| p.1).sum();
                assert!((total - 1.0).abs() < 1e-9);
            }
        }
    }

    /// Whatever a rule admits, the token is the one that the whole vector
    /// without the other scores gives, from few candidates or from all.
    #[test]
    fn an_admitted_token_is_that_of_the_masked_vector() {
        let (mut early, mut late) = (0, 0);
        for case in 0..40u64 {
            let s = scores(case, 5000);
            let best = candidates(&s, 200);
            let history: Vec<u32> = (0..80)
                .map(|i| best[(i * 7 + case as usize) % 200].0)
                .collect();
            for part in [1.0, 0.3, 0.004] {
                let mut admitted = vec![0u32; 5000usize.div_ceil(32)];
                for id in 0..5000u32 {
                    if uniform(case + 9, u64::from(id)) < part || id == 7 {
                        admitted[id as usize / 32] |= 1 << (id % 32);
                    }
                }
                let masked: Vec<Candidate> = s
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u32, v))
                    .filter(|c| admitted[c.0 as usize / 32] >> (c.0 % 32) & 1 == 1)
                    .collect();
                let greedy = Params {
                    temperature: 0.0,
                    top_k: 1,
                    top_p: 1.0,
                    ..Params::recommended(1)
                };
                for params in settings().into_iter().chain([greedy]) {
                    let expected = choose(
                        &params,
                        &top(masked.clone(), params.candidates()),
                        &history,
                        case,
                    );
                    for n in [4, 20, 128] {
                        let known = candidates(&s, n);
                        let found = choose_admitted(
                            &params,
                            &known,
                            Some(known[n - 1].1),
                            &admitted,
                            &history,
                            case,
                        );
                        if found.is_some() {
                            assert_eq!(found, expected, "case {case} {params:?}");
                            early += 1;
                        } else {
                            late += 1;
                        }
                    }
                    let every = candidates(&s, 5000);
                    assert_eq!(
                        choose_admitted(&params, &every, None, &admitted, &history, case),
                        expected
                    );
                }
            }
            assert_eq!(
                choose_admitted(
                    &Params::recommended(1),
                    &candidates(&s, 5000),
                    None,
                    &[0; 157],
                    &history,
                    case
                ),
                None
            );
        }
        assert!(early > 0 && late > 0, "{early} {late}");
    }

    /// A draft can guess the end of a reply, after which a rule admits nothing.
    #[test]
    fn a_held_pass_stops_at_a_difference_or_the_end() {
        let chosen = [Some(5), Some(9), None, Some(7)];
        let mut asked = 0;
        let mut pass = |inputs: &[u32]| {
            asked = 0;
            let tokens = held_pass(inputs, |i| { asked = i + 1; Ok(chosen[i]) }).unwrap();
            (tokens, asked)
        };
        assert_eq!(pass(&[1, 5, 9, 3]), (vec![5, 9, 9, 9], 3));
        assert_eq!(pass(&[1, 5, 8, 3]), (vec![5, 9, 9, 9], 2));
        assert_eq!(pass(&[1]), (vec![5], 1));
        assert!(held_pass(&[1, 2], |_| Ok(None)).is_err());
    }

    #[test]
    fn penalties_need_the_wider_candidate_list() {
        // A penalized token at the top pushes the 21st one into the top 20.
        let r = Params { presence_penalty: 50.0, ..Params::recommended(3) };
        let s = scores(9, 3000);
        let best = candidates(&s, 64);
        let history: Vec<u32> = best[..10].iter().map(|c| c.0).collect();
        let narrow = distribution(&r, &candidates(&s, r.top_k), &history);
        let wide = distribution(&r, &candidates(&s, r.candidates()), &history);
        assert_eq!(wide, reference(&r, &s, &history).iter().copied().collect::<Vec<_>>());
        assert_ne!(narrow, wide);
    }

    #[test]
    fn partial_knowledge_settles_the_chain_only_when_the_full_chain_agrees() {
        let mut settled = 0;
        let mut total = 0;
        for case in 0..300u64 {
            // Sharper and flatter score shapes.
            let mut s = scores(case + 500, 3000);
            let lead = (case % 7) as f32 * 1.5;
            s[(case as usize * 13) % 3000] += lead;
            for params in [Params::recommended(1), Params { top_p: 0.8, temperature: 0.7, ..Params::recommended(1) },
                           Params { min_p: 0.1, ..Params::recommended(1) }] {
                let full = candidates(&s, params.candidates());
                for m in [1, 2, 4, 8] {
                    // What the decode step's first selection knows: the best m, and that the rest are below.
                    let known = &full[..m];
                    let below = full[m].1;
                    total += 1;
                    if let Some(cur) = partial_survivors(&params, known, below) {
                        settled += 1;
                        assert_eq!(cur, survivors(&params, &full, &[]), "case {case} m {m}");
                    }
                }
            }
        }
        println!("settled {settled} of {total}");
        assert!(settled > 0 && settled < total);
    }

    #[test]
    fn temperature_zero_or_top_k_one_is_the_greedy_choice() {
        for case in 0..50u64 {
            let s = scores(case + 100, 4000);
            let greedy = crate::output::reference_greedy(&s).unwrap();
            for params in [Params { temperature: 0.0, ..Params::recommended(case) },
                           Params { top_k: 1, ..Params::recommended(case) }] {
                let c = candidates(&s, params.candidates());
                for position in 0..20 { assert_eq!(choose(&params, &c, &[], position), Some(greedy)); }
            }
        }
    }

    #[test]
    fn the_draw_follows_the_distribution() {
        // The draw is the inverse cumulative distribution at the uniform number.
        let params = Params::recommended(11);
        let s = scores(5, 3000);
        let c = candidates(&s, params.candidates());
        let dist = distribution(&params, &c, &[]);
        let mut hits = HashMap::new();
        let n = 200_000u64;
        for position in 0..n { *hits.entry(choose(&params, &c, &[], position).unwrap()).or_insert(0u64) += 1; }
        for (id, p) in dist {
            let seen = hits.get(&id).copied().unwrap_or(0) as f64 / n as f64;
            assert!((seen - p).abs() < 5.0 * (p * (1.0 - p) / n as f64).sqrt() + 1e-4, "{id}: {seen} vs {p}");
        }
    }

    #[test]
    fn the_uniform_number_depends_on_seed_and_position_only() {
        assert_eq!(uniform(7, 123), uniform(7, 123));
        assert_ne!(uniform(7, 123), uniform(7, 124));
        assert_ne!(uniform(7, 123), uniform(8, 123));
        assert!((0..10_000).all(|p| (0.0..1.0).contains(&uniform(42, p))));
    }

    #[test]
    fn parameters_parse_and_refuse_what_the_selection_cannot_serve() {
        assert_eq!(Params::parse("recommended,seed=9").unwrap(), Params::recommended(9));
        let p = Params::parse("temp=1,top_k=40,top_p=1,presence=1.5").unwrap();
        assert_eq!((p.temperature, p.top_k, p.presence_penalty, p.candidates()), (1.0, 40, 1.5, 104));
        assert!(Params::parse("top_k=0").is_err());
        assert!(Params::parse("top_k=100,presence=1").is_err());
        assert!(Params::parse("presence=-1").is_err());
        assert!(Params::parse("last_n=200,presence=1").is_err());
        assert!(Params::parse("bogus=1").is_err());
    }
}
