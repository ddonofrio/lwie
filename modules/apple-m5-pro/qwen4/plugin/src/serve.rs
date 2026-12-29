//! Runs a request on an engine: sampling, prompt, budget, delivery and result.

use crate::delivery::Delivery;
use crate::prompt::{repeated, Effort, Prompt};
use compute::output::penalties::Penalties;
use compute::output::Rule;
use compute::prefix::take_tokens;
use compute::tokenizer::{self, Tokenizer};
use lwie_grammar::{calls::Schema, Marks, Outline, Vocabulary};
use lwie_module_api::{output_budget, Fault, Result};
use serde_json::{json, Value};
use std::{fs::File, io, io::Read, sync::OnceLock, time::Instant};

/// How the tokens of a reply are chosen. The head applies the temperature, min_p, top_k
/// and top_p in that order (`../../head.md`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// 0 takes the best token.
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
    /// Over the prompt and the whole reply. They change the scores before the rest.
    pub penalties: Penalties,
    /// Seeds the draws of the reply. A request without a seed gets a random one.
    pub seed: u64,
    /// Someone chose the seed, so the same request has to give the same reply. Without
    /// that the engine may follow its own timings.
    pub repeatable: bool,
}

impl Sampling {
    /// Reads the generation settings. The host has checked their ranges.
    pub fn read(settings: &Value, repeatable: bool) -> Result<Self> {
        Self::with(settings, repeatable, fresh_seed)
    }

    /// Checks the generation settings. Nothing is generated, so no seed is drawn.
    pub fn check(settings: &Value) -> Result<()> {
        Self::with(settings, false, || Ok(0)).map(drop)
    }

    /// `draw` gives the seed where the settings have none.
    fn with(
        settings: &Value,
        repeatable: bool,
        draw: impl FnOnce() -> Result<u64>,
    ) -> Result<Self> {
        let number = |name: &str| {
            settings[name]
                .as_f64()
                .ok_or_else(|| Fault::invalid(format!("Set {name} to a number")))
        };
        let count = |name: &str| {
            settings[name]
                .as_u64()
                .ok_or_else(|| Fault::invalid(format!("Set {name} to a whole number")))
        };
        let penalties = Penalties {
            presence: number("presence_penalty")?,
            frequency: number("frequency_penalty")?,
            repetition: number("repeat_penalty")?,
        };
        penalties.validate().map_err(Fault::invalid)?;
        Ok(Self {
            temperature: number("temperature")?,
            top_k: count("top_k")? as usize,
            top_p: number("top_p")?,
            min_p: number("min_p")?,
            penalties,
            seed: match &settings["seed"] {
                Value::Null => draw()?,
                _ => count("seed")?,
            },
            repeatable,
        })
    }
}

/// The bits of a drawn seed. A client that keeps numbers as doubles, as JavaScript does,
/// returns such a seed unchanged.
const SEED_BITS: u32 = 53;

/// A seed from the random source of the system.
fn fresh_seed() -> Result<u64> {
    let mut bytes = [0; 8];
    File::open("/dev/urandom")
        .and_then(|mut source| source.read_exact(&mut bytes))
        .map_err(|e| Fault::internal(format!("Random seed: {e}")))?;
    Ok(u64::from_le_bytes(bytes) >> (u64::BITS - SEED_BITS))
}

/// Compiles what requests declare about their replies. The tokens in the form that this needs
/// take memory, so the first such request prepares them.
#[derive(Default)]
pub struct Grammars(OnceLock<std::result::Result<Vocabulary, String>>);

/// The rule of one reply, as the engine asks it.
pub struct Held(lwie_grammar::Rule);

impl Rule for Held {
    fn admitted(&mut self, reply: &[u32]) -> io::Result<Option<Vec<u32>>> {
        self.0.admitted(reply).map_err(io::Error::other)
    }
}

impl Grammars {
    /// The rule that `request` asks for, if it leaves its reply less than free.
    pub fn rule(&self, tokenizer: &Tokenizer, request: &Value) -> Result<Option<Held>> {
        if !request["messages"].is_array() {
            return Ok(None);
        }
        let Some(outline) = Outline::read(request).map_err(Fault::invalid)? else {
            return Ok(None);
        };
        let thinking = Effort::read(request).map_err(Fault::invalid)? != Effort::Off;
        let vocabulary = self.0.get_or_init(|| {
            let marks = Marks {
                think_end: tokenizer::THINK_END,
                tool_call: tokenizer::TOOL_CALL,
                tool_call_end: tokenizer::TOOL_CALL_END,
                ends: vec![tokenizer::IM_END, tokenizer::END_OF_TEXT],
                calls_in_reasoning: true,
            };
            Vocabulary::new(tokenizer.count(), marks, |id| {
                let bytes = tokenizer.bytes(id).unwrap_or_default().to_vec();
                if id < tokenizer::END_OF_TEXT {
                    Ok(bytes)
                } else {
                    Err(bytes)
                }
            })
        });
        let vocabulary = vocabulary.as_ref().map_err(Fault::internal)?;
        let rule = vocabulary.rule(&outline, thinking);
        Ok(Some(Held(rule.map_err(Fault::invalid)?)))
    }
}

/// What generates tokens after a prompt.
pub trait Engine {
    /// Tokens that the context can reach.
    fn capacity(&self) -> usize;

    /// The tokens that a prompt without a seed can go on from: the last prompt and what the
    /// engine read of its reply. None if it reuses nothing.
    fn text(&self) -> &[u32];

    /// Reads `prompt` and gives the tokens of the reply to `deliver` in order, the first
    /// one as soon as it is known, until `deliver` returns false. That happens at `budget`
    /// tokens at the latest. Returns the fields that the engine adds to the result, such as
    /// `speculation` or `cached_tokens`. `stable` has the positions up to which later prompts
    /// probably repeat this one, the most probable first. `lasts` gives how many tokens of the
    /// prompt and its reply the next prompt can repeat, so `text` ends there if it can.
    /// Each token of the reply is one that `rule` admits after those before it.
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        prompt: &[u32],
        stable: &[usize],
        sampling: &Sampling,
        budget: usize,
        rule: Option<&mut dyn Rule>,
        deliver: &mut dyn FnMut(u32) -> bool,
        lasts: &dyn Fn(&[u32]) -> usize,
    ) -> Result<Value>;
}

/// The tokens of a request's prompt, and the positions that later prompts probably repeat.
fn encode(tokenizer: &Tokenizer, request: &Value) -> Result<(Vec<u32>, Vec<usize>)> {
    match request["prompt"].as_str() {
        Some(text) => {
            let mut encoded = Vec::new();
            tokenizer.encode(text, &mut encoded);
            Ok((encoded, Vec::new()))
        }
        None => Ok(Prompt::render(request)
            .map_err(Fault::invalid)?
            .encode(tokenizer)),
    }
}

/// How many tokens the prompt of `request` has.
pub fn count(tokenizer: &Tokenizer, request: &Value) -> Result<usize> {
    encode(tokenizer, request).map(|(ids, _)| ids.len())
}

/// Runs `request`, or `ids` as its prompt when there are any.
pub fn run(
    engine: &mut dyn Engine,
    tokenizer: &Tokenizer,
    grammars: &Grammars,
    request: &Value,
    ids: &[u32],
    sink: &mut dyn FnMut(u32, &[u8]) -> bool,
) -> Result<Value> {
    let sampling = Sampling::read(&request["generation"], request["seeded"] == true)?;
    let requested = request["generation"]["max_tokens"]
        .as_u64()
        .filter(|&most| most > 0);
    let requested =
        requested.ok_or_else(|| Fault::invalid("Set max_tokens to a positive integer"))?;

    let start = Instant::now();
    let (mut encoded, mut stable) = (Vec::new(), Vec::new());
    let mut schema = None;
    let mut thinking = false;
    let mut rule = None;
    if ids.is_empty() {
        (encoded, stable) = encode(tokenizer, request)?;
        if !request["prompt"].is_string() {
            schema = Schema::new(&request["tools"]);
            thinking = Effort::read(request).map_err(Fault::invalid)? != Effort::Off;
            rule = grammars.rule(tokenizer, request)?;
        }
    } else if let Some(id) = ids.iter().find(|&&id| id as usize >= tokenizer.count()) {
        return Err(Fault::invalid(format!(
            "Token {id} is outside the vocabulary of {} tokens",
            tokenizer.count()
        )));
    }
    // A client sends the last reply back as text. With the tokens that the model wrote, the
    // prompt goes on from it. A request with a seed keeps its own, and so does one that
    // would outgrow the context.
    if !sampling.repeatable {
        let (own, places) = (encoded.clone(), stable.clone());
        let text = |id| tokenizer.text(id);
        if take_tokens(engine.text(), &mut encoded, &mut stable, text)
            && encoded.len() > engine.capacity()
        {
            (encoded, stable) = (own, places);
        }
    }
    let prompt = if ids.is_empty() { &encoded } else { ids };
    let prepared = start.elapsed();

    let budget = output_budget(engine.capacity(), prompt.len(), requested as usize)?;
    // The host tells the reasoning from the answer by this mark.
    let mut mark = thinking && request["mark_reasoning"] == true;
    let mut marked = |id: u32, bytes: &[u8]| {
        if std::mem::take(&mut mark) {
            sink(id, &[b"<think>", bytes].concat())
        } else {
            sink(id, bytes)
        }
    };
    let mut delivery = Delivery::new(
        tokenizer,
        budget,
        schema,
        rule.is_some(),
        thinking,
        &mut marked,
    );
    let mut deliver = |id| delivery.token(id);
    // Only the chat template trims.
    let chat = ids.is_empty() && !request["prompt"].is_string();
    let lasts = |text: &[u32]| {
        if chat {
            repeated(tokenizer, text, prompt.len())
        } else {
            text.len()
        }
    };
    let rule = rule.as_mut().map(|rule| rule as &mut dyn Rule);
    let report = engine.generate(
        prompt,
        &stable,
        &sampling,
        budget,
        rule,
        &mut deliver,
        &lasts,
    )?;
    let mut result = delivery.finish()?;
    result["prompt_tokens"] = json!(prompt.len());
    result["cached_tokens"] = json!(0);
    result["seed"] = json!(sampling.seed);
    result["prepare_ms"] = json!(prepared.as_secs_f64() * 1e3);
    if let Value::Object(fields) = report {
        for (name, value) in fields {
            result[name] = value;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drawn_seed_survives_a_client_that_keeps_doubles() {
        let largest = u64::MAX >> (u64::BITS - SEED_BITS);
        assert_eq!(largest as f64 as u64, largest);
        assert!((0..1000).all(|_| fresh_seed().unwrap() <= largest));
    }

    #[test]
    fn only_a_reply_without_a_seed_draws_one() {
        let mut settings = json!({"max_tokens":8,"temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.0,
            "presence_penalty":0.0,"frequency_penalty":0.0,"repeat_penalty":1.0,"seed":null});
        let broken = || Err(Fault::internal("no random source"));
        assert!(Sampling::with(&settings, false, broken).is_err());
        Sampling::check(&settings).unwrap();
        settings["seed"] = json!(7);
        assert_eq!(Sampling::with(&settings, true, broken).unwrap().seed, 7);
    }
}
