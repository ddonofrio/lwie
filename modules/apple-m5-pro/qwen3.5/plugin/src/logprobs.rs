//! Uncertainty of single tokens, from the raw scores of the whole vocabulary.
//!
//! A `run` request asks with `logprobs`, `top_logprobs` and `lwie_prompt_logprobs`.
//! [`Asked::read`] gives `None` for every other request, which then builds nothing here.
//! For one that asks, [`Records`] turns a row of raw scores per token into the fields
//! `logprobs`, `prompt_logprobs` and `sampling` of the result.
//!
//! A row holds one score per token ID, as the model gave it: before a rule, the penalties,
//! top-k, top-p, min-p and the temperature. Log-probabilities and entropies are natural, in
//! nats, and computed in `f64`.
use crate::tools::{find, partial, OPEN, THINK_END};
use lwie_module_api::{Fault, Result};
use serde_json::{json, Value};
use std::cmp::Ordering;

/// The feature that a module with these records lists in `describe`.
pub const TOKEN_SCORES: &str = "token-scores";

/// The most alternatives of a generated token.
const MOST_TOP: u64 = 20;

/// What a request wants to know about its tokens. At least one part is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked {
    /// The alternatives listed per generated token, or `None` without records of them.
    pub generated: Option<usize>,
    /// Whether the tokens of the prompt get records.
    pub prompt: bool,
}

impl Asked {
    /// Read the fields of a `run` request. `None` when it asks for nothing.
    pub fn read(req: &Value) -> Result<Option<Self>> {
        let flag = |name: &str| match &req[name] {
            Value::Null => Ok(false),
            Value::Bool(asked) => Ok(*asked),
            _ => Err(Fault::invalid(format!("Set {name} to true or false"))),
        };
        let (generated, prompt) = (flag("logprobs")?, flag("lwie_prompt_logprobs")?);
        if !generated && !prompt {
            return Ok(None);
        }
        let top = match &req["top_logprobs"] {
            Value::Null => Some(0),
            top => top.as_u64().filter(|&n| generated && n <= MOST_TOP),
        };
        let top =
            top.ok_or_else(|| Fault::invalid("Set top_logprobs from 0 to 20, with logprobs true"))?;
        Ok(Some(Self {
            generated: generated.then_some(top as usize),
            prompt,
        }))
    }
}

/// The distribution of one position, as seen from the token that came there.
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub logprob: f64,
    /// 1 for the favourite.
    pub rank: usize,
    /// In nats, over the whole vocabulary.
    pub entropy: f64,
    /// The log-probability of the first token minus that of the second.
    pub margin: f64,
    /// The best IDs with their log-probabilities, best first.
    pub top: Vec<(u32, f64)>,
}

/// The sampler's order: the higher score first, and the smaller ID of two equal ones. The
/// scores are finite.
fn order(row: &[f32], a: u32, b: u32) -> Ordering {
    let score = |id: u32| row[id as usize];
    let scores = score(b).partial_cmp(&score(a));
    scores.unwrap_or(Ordering::Equal).then(a.cmp(&b))
}

/// Judge the token `id` by the scores of its position, and list the best `top` tokens.
///
/// Every score must be finite. A row with NaN or an infinity is an error and not a
/// distribution: the pruned selection writes minus infinity for a token that it did not
/// score, so such a row would give wrong values for the whole position.
pub fn stats(row: &[f32], id: u32, top: usize) -> Result<Stats> {
    if row.len() < 2 || id as usize >= row.len() {
        return Err(Fault::internal(format!(
            "A row of {} scores says nothing about token {id}",
            row.len()
        )));
    }
    if let Some(at) = row.iter().position(|score| !score.is_finite()) {
        return Err(Fault::internal(format!(
            "The score of token {at} is not finite"
        )));
    }
    let mut best: Vec<u32> = (0..row.len() as u32).collect();
    let listed = top.max(2).min(best.len());
    if listed < best.len() {
        best.select_nth_unstable_by(listed - 1, |&a, &b| order(row, a, b));
        best.truncate(listed);
    }
    best.sort_unstable_by(|&a, &b| order(row, a, b));
    // Relative to the highest score, so that no exponential overflows.
    let highest = f64::from(row[best[0] as usize]);
    let below = |id: u32| f64::from(row[id as usize]) - highest;
    let (mut sum, mut weighted) = (0., 0.);
    for id in 0..row.len() as u32 {
        let e = below(id).exp();
        sum += e;
        weighted -= e * below(id);
    }
    let total = sum.ln();
    let ahead = (0..row.len() as u32).filter(|&other| order(row, other, id).is_lt());
    Ok(Stats {
        logprob: below(id) - total,
        rank: 1 + ahead.count(),
        entropy: total + weighted / sum,
        margin: below(best[0]) - below(best[1]),
        top: best
            .iter()
            .take(top)
            .map(|&id| (id, below(id) - total))
            .collect(),
    })
}

/// The part of a reply that a generated token belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Thinking,
    Text,
    ToolCall,
    End,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Self::Thinking => "thinking",
            Self::Text => "text",
            Self::ToolCall => "tool_call",
            Self::End => "end",
        }
    }
}

/// Follows a reply as [`Calls`](crate::tools::Calls) does: the reasoning lasts through
/// `</think>`, and everything from the first `<tool_call>` after it belongs to the calls,
/// also what stands between two of them. A mark that comes in several tokens counts from
/// the one that completes it.
pub struct Phases {
    thinking: bool,
    calls: bool,
    calling: bool,
    /// The end of the text that can still begin a mark.
    held: Vec<u8>,
}

impl Phases {
    /// `thinking` says that the reply starts inside the reasoning, and `calls` that the
    /// request declares tools, without which `<tool_call>` is text.
    pub fn new(thinking: bool, calls: bool) -> Self {
        Self {
            thinking,
            calls,
            calling: false,
            held: Vec::new(),
        }
    }

    /// The phase of the next token. `end` marks the token that ends the reply.
    pub fn token(&mut self, bytes: &[u8], end: bool) -> Phase {
        if end {
            return Phase::End;
        }
        if self.calling {
            return Phase::ToolCall;
        }
        if !self.thinking && !self.calls {
            return Phase::Text;
        }
        self.held.extend_from_slice(bytes);
        let thought = self.thinking;
        if self.thinking {
            if !self.passed(THINK_END) {
                return Phase::Thinking;
            }
            self.thinking = false;
        }
        self.calling = self.calls && self.passed(OPEN);
        if self.calling {
            Phase::ToolCall
        } else if thought {
            Phase::Thinking
        } else {
            Phase::Text
        }
    }

    /// Whether the text holds `mark`. Drops the text up to its end, or what cannot begin it.
    fn passed(&mut self, mark: &[u8]) -> bool {
        let at = find(&self.held, mark);
        let done = match at {
            Some(at) => at + mark.len(),
            None => self.held.len() - partial(&self.held, mark),
        };
        self.held.drain(..done);
        at.is_some()
    }
}

/// The records of one request, in the shape of the result.
pub struct Records {
    asked: Asked,
    phases: Phases,
    generated: Vec<Value>,
    ids: Vec<u32>,
    bytes: Vec<Vec<u8>>,
    logprob: Vec<f64>,
    rank: Vec<usize>,
    entropy: Vec<f64>,
    margin: Vec<f64>,
}

impl Records {
    pub fn new(asked: Asked, phases: Phases) -> Self {
        Self {
            asked,
            phases,
            generated: Vec::new(),
            ids: Vec::new(),
            bytes: Vec::new(),
            logprob: Vec::new(),
            rank: Vec::new(),
            entropy: Vec::new(),
            margin: Vec::new(),
        }
    }

    /// Record the next token of the prompt. The first call describes position 1, because
    /// nothing comes before position 0. `row` holds the scores after the token before `id`,
    /// and `bytes` are those of `id`.
    pub fn read(&mut self, row: &[f32], id: u32, bytes: Vec<u8>) -> Result<()> {
        let seen = stats(row, id, 0)?;
        self.ids.push(id);
        self.bytes.push(bytes);
        self.logprob.push(seen.logprob);
        self.rank.push(seen.rank);
        self.entropy.push(seen.entropy);
        self.margin.push(seen.margin);
        Ok(())
    }

    /// Record a generated token at its absolute `position`. Call it for each token in
    /// order, with `end` for the one that ends the reply. `row` holds the scores that `id`
    /// was chosen from. `decode` gives the bytes of any ID, those of its name for a special
    /// token and none for an ID without a spelling.
    pub fn wrote(
        &mut self,
        row: &[f32],
        position: usize,
        id: u32,
        end: bool,
        mut decode: impl FnMut(u32) -> Vec<u8>,
    ) -> Result<()> {
        let Some(top) = self.asked.generated else {
            return Ok(());
        };
        let seen = stats(row, id, top)?;
        let bytes = decode(id);
        let phase = self.phases.token(&bytes, end).name();
        let mut record = json!({"id":id,"position":position,"bytes":bytes,"logprob":seen.logprob,
            "rank":seen.rank,"entropy":seen.entropy,"margin":seen.margin,"phase":phase});
        if top > 0 {
            let entry = |(id, logprob)| json!({"id":id,"bytes":decode(id),"logprob":logprob});
            record["top"] = seen.top.into_iter().map(entry).collect();
        }
        self.generated.push(record);
        Ok(())
    }

    /// Add the records to the `result` of the request. `generation` holds its settings, all
    /// of which go into `sampling`: the penalties change the draw as the temperature does.
    /// `rule` says whether a declared output held the reply.
    pub fn finish(self, result: &mut Value, generation: &Value, rule: bool) {
        if self.asked.generated.is_some() {
            result["logprobs"] = json!(self.generated);
        }
        if self.asked.prompt {
            result["prompt_logprobs"] = json!({"first_position":1,"ids":self.ids,"bytes":self.bytes,
                "logprob":self.logprob,"rank":self.rank,"entropy":self.entropy,"margin":self.margin});
        }
        result["sampling"] = generation.clone();
        result["sampling"]["rule"] = json!(rule);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::Calls;

    /// The definitions written out: probabilities, then their logarithms, and a full sort.
    fn plain(row: &[f32], id: u32, top: usize) -> Stats {
        let highest = row.iter().copied().fold(f32::MIN, f32::max);
        let e: Vec<f64> = row
            .iter()
            .map(|&x| (f64::from(x) - f64::from(highest)).exp())
            .collect();
        let sum: f64 = e.iter().sum();
        let p: Vec<f64> = e.iter().map(|e| e / sum).collect();
        let mut sorted: Vec<u32> = (0..row.len() as u32).collect();
        // A stable sort leaves equal scores in the order of their IDs.
        sorted.sort_by(|&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap());
        let log = |id: u32| p[id as usize].ln();
        Stats {
            logprob: log(id),
            rank: 1 + sorted.iter().position(|&other| other == id).unwrap(),
            entropy: -p
                .iter()
                .filter(|&&p| p > 0.)
                .map(|p| p * p.ln())
                .sum::<f64>(),
            margin: log(sorted[0]) - log(sorted[1]),
            top: sorted.iter().take(top).map(|&id| (id, log(id))).collect(),
        }
    }
    #[track_caller]
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.), "{a} {b}");
    }
    #[track_caller]
    fn same(row: &[f32], id: u32, top: usize) {
        let (seen, expected) = (stats(row, id, top).unwrap(), plain(row, id, top));
        assert_eq!(seen.rank, expected.rank);
        close(seen.logprob, expected.logprob);
        close(seen.entropy, expected.entropy);
        close(seen.margin, expected.margin);
        let ids = |s: &Stats| s.top.iter().map(|t| t.0).collect::<Vec<_>>();
        assert_eq!(ids(&seen), ids(&expected));
        for (a, b) in seen.top.iter().zip(&expected.top) {
            close(a.1, b.1);
        }
    }
    /// Scores from -20 to 20 in steps of `1 / parts`, so that a coarse step gives ties.
    fn random(count: usize, seed: u64, parts: f32) -> Vec<f32> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u32 << 24) as f32
        };
        (0..count)
            .map(|_| ((next() * 40. - 20.) * parts).round() / parts)
            .collect()
    }

    #[test]
    fn a_small_row_gives_the_values_of_a_hand_calculation() {
        // Probabilities 1/2, 1/8, 1/4 and 1/8.
        let row = [4f32, 1., 2., 1.].map(f32::ln).map(|x| x + 100.);
        let two = std::f64::consts::LN_2;
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-5, "{a} {b}");
        for (id, bits, rank) in [(0, 1., 1), (2, 2., 2), (1, 3., 3), (3, 3., 4)] {
            let seen = stats(&row, id, 3).unwrap();
            assert_eq!(seen.rank, rank);
            near(seen.logprob, -bits * two);
            near(seen.entropy, 1.75 * two);
            near(seen.margin, two);
            assert_eq!([seen.top[0].0, seen.top[1].0, seen.top[2].0], [0, 2, 1]);
            near(seen.top[2].1, -3. * two);
        }
        assert!(stats(&row, 0, 0).unwrap().top.is_empty());
        assert_eq!(stats(&row, 0, 20).unwrap().top.len(), 4);
    }

    #[test]
    fn ties_go_to_the_smaller_id() {
        let seen = stats(&[0., 3., 3., -0.0, 3.], 4, 5).unwrap();
        assert_eq!((seen.rank, seen.margin), (3, 0.));
        let ids: Vec<u32> = seen.top.iter().map(|t| t.0).collect();
        assert_eq!(ids, [1, 2, 4, 0, 3]);
        // Zero and minus zero are the same score, whichever comes first.
        assert_eq!(stats(&[-0.0, 0.], 0, 0).unwrap().rank, 1);
        assert_eq!(stats(&[0.5; 8], 7, 0).unwrap().rank, 8);
        close(stats(&[0.5; 8], 7, 0).unwrap().entropy, 8f64.ln());
    }

    #[test]
    fn random_rows_match_the_plain_calculation() {
        for seed in 0..200 {
            let count = 2 + seed as usize * 7;
            let row = random(count, seed, if seed % 2 == 0 { 1. } else { 4096. });
            for top in [0, 1, 2, 20] {
                same(&row, (seed as u32 * 31) % count as u32, top);
            }
        }
    }

    #[test]
    fn a_whole_vocabulary_matches_and_sums_to_one() {
        const VOCABULARY: usize = 248_320;
        let row = random(VOCABULARY, 9, 512.);
        for id in [0, 1234, VOCABULARY as u32 - 1] {
            same(&row, id, 20);
        }
        let all = stats(&row, 0, VOCABULARY).unwrap().top;
        assert_eq!(all.len(), VOCABULARY);
        let sum: f64 = all.iter().map(|t| t.1.exp()).sum();
        assert!((sum - 1.).abs() < 1e-9, "{sum}");
    }

    #[test]
    fn extreme_scores_stay_finite() {
        let seen = stats(&[3e38, -3e38, 0.], 1, 3).unwrap();
        assert!(seen.logprob.is_finite() && seen.logprob < -5e38);
        assert_eq!((seen.rank, seen.entropy, seen.top[0].1), (3, 0., 0.));
    }

    #[test]
    fn a_row_that_is_no_distribution_is_an_error() {
        for wrong in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = stats(&[1., wrong, 0.], 0, 0).unwrap_err();
            assert!(error.message.contains("token 1 is not finite"));
        }
        assert!(stats(&[1., 2.], 2, 0).is_err());
        assert!(stats(&[1.], 0, 0).is_err());
        assert!(stats(&[], 0, 0).is_err());
    }

    #[test]
    fn a_request_asks_only_with_true() {
        for silent in [
            json!({}),
            json!({"logprobs":null,"lwie_prompt_logprobs":null}),
            json!({"logprobs":false,"lwie_prompt_logprobs":false,"top_logprobs":3}),
        ] {
            assert_eq!(Asked::read(&silent), Ok(None), "{silent}");
        }
        for (request, generated, prompt) in [
            (json!({"logprobs":true}), Some(0), false),
            (json!({"logprobs":true,"top_logprobs":20}), Some(20), false),
            (json!({"lwie_prompt_logprobs":true}), None, true),
            (
                json!({"logprobs":true,"top_logprobs":1,"lwie_prompt_logprobs":true}),
                Some(1),
                true,
            ),
        ] {
            let asked = Asked { generated, prompt };
            assert_eq!(Asked::read(&request), Ok(Some(asked)), "{request}");
        }
        for wrong in [
            json!({"logprobs":1}),
            json!({"lwie_prompt_logprobs":"yes"}),
            json!({"logprobs":true,"top_logprobs":21}),
            json!({"logprobs":true,"top_logprobs":-1}),
            json!({"lwie_prompt_logprobs":true,"top_logprobs":2}),
        ] {
            assert!(Asked::read(&wrong).is_err(), "{wrong}");
        }
    }

    /// Two calls after reasoning that names a call, each mark a token of its own.
    const SCRIPT: [Option<&str>; 13] = [
        Some("Plan "),
        Some("<tool_call>"),
        Some(" it"),
        Some("</think>"),
        Some("\n\nGo."),
        Some("<tool_call>"),
        Some("\n<function=f>\n</function>\n"),
        Some("</tool_call>"),
        Some("\n"),
        Some("<tool_call>"),
        Some("\n<function=f>\n</function>\n"),
        Some("</tool_call>"),
        None,
    ];

    #[test]
    fn each_token_gets_the_phase_that_the_reply_is_in() {
        let names = [Phase::Thinking, Phase::Text, Phase::ToolCall, Phase::End].map(Phase::name);
        assert_eq!(names, ["thinking", "text", "tool_call", "end"]);
        let run = |thinking, calls| {
            let mut phases = Phases::new(thinking, calls);
            let tag = |t: &Option<&str>| phases.token(t.unwrap_or("").as_bytes(), t.is_none());
            SCRIPT.iter().map(tag).collect::<Vec<_>>()
        };
        use Phase::{End, Text, Thinking, ToolCall};
        let parts = |parts: &[(Phase, usize)]| {
            let each = parts.iter().flat_map(|&(p, n)| std::iter::repeat_n(p, n));
            each.collect::<Vec<_>>()
        };
        assert_eq!(
            run(true, true),
            parts(&[(Thinking, 4), (Text, 1), (ToolCall, 7), (End, 1)])
        );
        assert_eq!(
            run(true, false),
            parts(&[(Thinking, 4), (Text, 8), (End, 1)])
        );
        assert_eq!(
            run(false, true),
            parts(&[(Text, 1), (ToolCall, 11), (End, 1)])
        );
        assert_eq!(run(false, false), parts(&[(Text, 12), (End, 1)]));
    }

    #[test]
    fn a_mark_counts_from_the_token_that_completes_it() {
        let text = "a <tool_call> b</think>\n\nGo <toy>.<tool_call>\n<function=f>\n</function>\n</tool_call>\nz";
        let thought = text.find("</think>").unwrap() + "</think>".len();
        let call = thought + text[thought..].find("<tool_call>").unwrap();
        let opened = call + "<tool_call>".len();
        let tools = json!([{"type":"function","function":{"name":"f"}}]);
        for size in 1..=text.len() {
            let mut phases = Phases::new(true, true);
            let mut calls = Calls::new(&tools, true, false).unwrap();
            let mut shown = Vec::new();
            let mut end = 0;
            for piece in text.as_bytes().chunks(size) {
                let start = end;
                end += piece.len();
                let expected = if end >= opened {
                    Phase::ToolCall
                } else if start < thought {
                    Phase::Thinking
                } else {
                    Phase::Text
                };
                assert_eq!(phases.token(piece, false), expected, "{size} {start}");
                shown.extend(calls.push(piece));
            }
            // The parser of the calls withholds the text from the same mark on.
            assert_eq!(shown, &text.as_bytes()[..call], "{size}");
        }
    }

    #[test]
    fn records_have_the_shape_of_the_result() {
        let row = [2f32, 1., 0.];
        let spell = |id: u32| vec![b'a' + id as u8, 0xc3];
        let generation = json!({"temperature":0.6,"top_k":20,"top_p":0.95,"min_p":0.0,"seed":3,
            "max_tokens":9,"repeat_penalty":1.0});
        let sampling = json!({"temperature":0.6,"top_k":20,"top_p":0.95,"min_p":0.0,"seed":3,
            "max_tokens":9,"repeat_penalty":1.0,"rule":true});
        let run = |request: Value| {
            let asked = Asked::read(&request).unwrap().unwrap();
            let mut records = Records::new(asked, Phases::new(true, false));
            if asked.prompt {
                records.read(&row, 2, spell(2)).unwrap();
                records.read(&row, 0, spell(0)).unwrap();
            }
            records.wrote(&row, 3, 1, false, spell).unwrap();
            records.wrote(&row, 4, 0, true, spell).unwrap();
            let mut result = json!({"finish_reason":"stop"});
            records.finish(&mut result, &generation, true);
            assert_eq!(result["finish_reason"], "stop");
            assert_eq!(result["sampling"], sampling);
            result
        };
        let (first, second) = (stats(&row, 0, 2).unwrap(), stats(&row, 1, 2).unwrap());
        let third = stats(&row, 2, 0).unwrap();
        let (entropy, margin) = (first.entropy, first.margin);
        let top = json!([{"id":0,"bytes":[97,195],"logprob":first.logprob},
            {"id":1,"bytes":[98,195],"logprob":second.logprob}]);
        let mut expected = json!([
            {"id":1,"position":3,"bytes":[98,195],"logprob":second.logprob,"rank":2,
                "entropy":entropy,"margin":margin,"phase":"thinking","top":top},
            {"id":0,"position":4,"bytes":[97,195],"logprob":first.logprob,"rank":1,
                "entropy":entropy,"margin":margin,"phase":"end","top":top}]);
        let result = run(json!({"logprobs":true,"top_logprobs":2}));
        assert_eq!(result["logprobs"], expected);
        assert!(result.get("prompt_logprobs").is_none());

        for record in expected.as_array_mut().unwrap() {
            record.as_object_mut().unwrap().remove("top");
        }
        let result = run(json!({"logprobs":true,"lwie_prompt_logprobs":true}));
        assert_eq!(result["logprobs"], expected);
        let columns = json!({"first_position":1,"ids":[2,0],"bytes":[[99,195],[97,195]],
            "logprob":[third.logprob,first.logprob],"rank":[3,1],
            "entropy":[entropy,entropy],"margin":[margin,margin]});
        assert_eq!(result["prompt_logprobs"], columns);

        let result = run(json!({"lwie_prompt_logprobs":true}));
        assert!(result.get("logprobs").is_none());
        assert_eq!(result["prompt_logprobs"], columns);
    }
}
