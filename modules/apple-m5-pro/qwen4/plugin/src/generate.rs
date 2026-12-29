//! Joins a request to the speculation loop of the compute library.

use crate::serve::Sampling;
use compute::speculation::{Costs, Counts, Draws, Engine, Generation, Reply, Shape};
use compute::tokenizer::{END_OF_TEXT, IM_END};
use serde_json::{json, Value};
use std::{
    io,
    time::{Duration, Instant},
};

/// What a request asks of the loop: up to `budget` tokens, and copied guesses from matches
/// of `lookup` tokens on, or none for 0.
pub fn asked(sampling: &Sampling, lookup: usize, budget: usize) -> Reply {
    Reply {
        shape: Shape {
            lookup: Some(lookup).filter(|&shortest| shortest > 0),
            ..Shape::new(sampling.temperature)
        },
        costs: Costs::MEASURED,
        repeatable: sampling.repeatable,
        tokens: budget,
        stops: vec![END_OF_TEXT, IM_END],
    }
}

/// Gives `first` and the tokens after it to `deliver`, up to those that are `asked` or
/// until `deliver` returns false. The prompt's last row gave `first`, and no pass has read it.
///
/// The text it returns is the prompt and the reply, whose last token no pass has read. After
/// a cancellation it can be longer than what was delivered. `lasts` counts its tokens that
/// the next prompt can repeat, and the engine ends there if its last pass allows it.
pub fn reply<E: Engine, D: Draws>(
    engine: E,
    prompt: &[u32],
    first: u32,
    mut asked: Reply,
    draws: D,
    deliver: &mut dyn FnMut(u32) -> bool,
    lasts: &dyn Fn(&[u32]) -> usize,
) -> io::Result<(E, Vec<u32>, Counts)> {
    let mut more = deliver(first);
    asked.tokens = if more { asked.tokens - 1 } else { 0 };
    let mut generation = Generation::start(engine, [prompt, &[first]].concat(), asked, draws)?;
    while more {
        let Some(tokens) = generation.next_tokens()? else {
            break;
        };
        more = tokens.into_iter().all(&mut *deliver);
    }
    generation.end_at(lasts)
}

/// What a result says about the cycles of its reply, and the costs that the first one used.
pub fn report(counts: &Counts) -> Value {
    json!({"cycles":counts.cycles,"tokens":counts.tokens,"rows":counts.rows,"pass_rows":counts.pass_rows,
        "kept":counts.kept,"matches":counts.matches,"copied":counts.copied,"missing_experts":counts.missing_experts,"milliseconds":counts.milliseconds,
        "start_costs":{"pass_ms":Costs::MEASURED.pass,"tokens_per_ms":Costs::MEASURED.rate}})
}

/// When to try again something that failed at the load. The pauses double, because a try
/// that fails keeps the device busy.
#[derive(Debug, Clone, Copy)]
pub struct Retries {
    next: Instant,
    pause: Duration,
}

impl Retries {
    pub const FIRST_PAUSE: Duration = Duration::from_secs(10);

    /// The first try is due at once.
    pub fn new(now: Instant) -> Self {
        Self {
            next: now,
            pause: Self::FIRST_PAUSE,
        }
    }

    pub fn due(&self, now: Instant) -> bool {
        now >= self.next
    }

    /// Counts a try that ended at `now`.
    pub fn failed(&mut self, now: Instant) {
        self.next = now + self.pause;
        self.pause *= 2;
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::Loaded;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{asked, reply, report, Retries};
    use crate::serve::{Engine, Sampling};
    use crate::{report as report_plan, Found};
    use compute::attention::MOST_TOKENS;
    use compute::dense_product::MOST_ROWS;
    use compute::draft::Draft;
    use compute::engine::{self, Settings};
    use compute::expert_step::Mechanism;
    use compute::gguf::Directory;
    use compute::memory::{Plan, EXTENT_TOKENS};
    use compute::model::Model;
    use compute::output::{sampler, Rule};
    use compute::prompt::Options;
    use compute::speculation::conversation::{Conversation, Prompt};
    use compute::speculation::{DFlash, Draws, Guesser, Joined, Nothing, Reply, Seeded};
    use lwie_module_api::{Fault, Result};
    use serde_json::{json, Value};
    use std::{io, path::PathBuf, time::Instant};

    /// The engine and the draft of a loaded model.
    pub struct Loaded {
        engine: engine::Engine,
        draft: Option<Draft>,
        plan: Plan,
        /// What `status` says about the draft.
        speculation: Value,
        capacity: usize,
        conversation: Conversation,
        snapshots: usize,
        /// The file that keeps which experts the replies used.
        uses: Option<PathBuf>,
        /// The shortest match that a guess is copied from, or 0.
        lookup: usize,
        /// Of the probe that lets the kernels wait for missing experts.
        probes: Retries,
    }

    impl Loaded {
        pub fn load(
            directory: Directory,
            plan: Plan,
            found: Found,
            snapshots: usize,
            uses: Option<PathBuf>,
            lookup: usize,
        ) -> io::Result<Self> {
            let mut model = Model::load(directory, plan)?;
            let speculation = match found {
                Ok((path, folder)) => {
                    model.add_draft(&folder)?;
                    json!({"enabled":true,"head":path,"head_bytes":plan.parts.draft})
                }
                Err(reason) => json!({"enabled":false,"reason":reason}),
            };
            // A pass near the end of a reply needs a place for each of its rows, and the
            // places come in whole extents.
            let context = plan.limits.context;
            let places = context.next_multiple_of(EXTENT_TOKENS).min(MOST_TOKENS);
            let capacity = context.min(places - MOST_ROWS as u64);
            let draft = model.draft.take();
            let table = model.embedding.clone();
            // The engine stores the head in the order that the draft reads, so it comes first.
            // The store starts with the slots of an empty context, and makes room for each text.
            let settings = Settings {
                uses: uses.clone(),
                ..Settings::default()
            };
            let mut engine = engine::Engine::load(model, 0, settings)?;
            engine.prepare_prompt(&Options::default())?;
            // A load without the file only costs reads.
            let refused = engine
                .uses_at_start()
                .and_then(|start| start.refused.as_ref());
            if let Some(reason) = refused {
                eprintln!("expert_uses: {reason}");
            }
            if let Some(reason) = engine.experts().reason() {
                eprintln!("expert_step: this load runs the slower host step: {reason}");
            }
            // The store has its memory now, so what the file cache takes can stay.
            match &draft {
                Some(draft) => draft.warm()?,
                None => table.warm()?,
            }
            let mut loaded = Self {
                engine,
                draft,
                plan,
                speculation,
                capacity: capacity as usize,
                conversation: Conversation::new(snapshots),
                snapshots,
                uses,
                lookup,
                probes: Retries::new(Instant::now()),
            };
            // What held the device can have ended while the rest was read.
            let ended = loaded.engine.experts_mut().probe_again();
            loaded.note(ended);
            Ok(loaded)
        }

        /// Logs how a repeated probe of the expert step ended, if one did.
        fn note(&mut self, ended: Option<io::Result<()>>) {
            match ended {
                Some(Ok(())) => eprintln!("expert_step: the faster step runs from now on"),
                Some(Err(reason)) => {
                    self.probes.failed(Instant::now());
                    eprintln!("expert_step: still the slower host step: {reason}");
                }
                None => (),
            }
        }

        pub fn status(&self) -> Value {
            let used = self.engine.counters();
            let step = self.engine.experts();
            let (mechanism, reason) = match step.mechanism() {
                Mechanism::HostStep if !step.proven() => ("host_step", step.reason()),
                _ => ("spin", None),
            };
            json!({"context":self.capacity,"metal_bytes":self.engine.device().allocated(),
                "plan":report_plan(&self.plan),"speculation":self.speculation,"lookup":self.lookup,
                "ngram_cache_bytes":self.plan.parts.ngram_cache,
                "prefix":{"snapshots":self.snapshots,"snapshot_bytes":self.engine.copy_bytes()},
                "experts":{"mechanism":mechanism,"mechanism_reason":reason,"slots":self.engine.slots(),"routed":used.routed,"read":used.read,
                    "read_bytes":used.bytes,"waits":used.waits,"uses":self.uses,"remembered":self.engine.uses_at_start().map(|start| start.experts)}})
        }
    }

    impl Engine for Loaded {
        fn capacity(&self) -> usize {
            self.capacity
        }

        fn text(&self) -> &[u32] {
            self.conversation.text()
        }

        fn generate(
            &mut self,
            prompt: &[u32],
            stable: &[usize],
            sampling: &Sampling,
            budget: usize,
            rule: Option<&mut dyn Rule>,
            deliver: &mut dyn FnMut(u32) -> bool,
            lasts: &dyn Fn(&[u32]) -> usize,
        ) -> Result<Value> {
            let asked = asked(sampling, self.lookup, budget);
            // A probe that still runs gives way to the request.
            let ended = self.engine.experts_mut().end_probe();
            self.note(ended);
            let prompt = Prompt {
                tokens: prompt,
                stable,
                exact: sampling.repeatable,
                penalties: sampling.penalties,
            };
            let Self {
                engine,
                conversation,
                ..
            } = self;
            let result = match &mut self.draft {
                Some(draft) => {
                    let guesser = DFlash::new(draft, sampling.temperature);
                    generate(
                        engine,
                        conversation,
                        guesser,
                        prompt,
                        sampling,
                        asked,
                        rule,
                        deliver,
                        lasts,
                    )
                }
                None => {
                    let guesser = Nothing;
                    generate(
                        engine,
                        conversation,
                        guesser,
                        prompt,
                        sampling,
                        asked,
                        rule,
                        deliver,
                        lasts,
                    )
                }
            };
            // Also after a failure, so that no reply counts the uses of an earlier one.
            if let Err(error) = engine.end_reply() {
                eprintln!("expert_uses: {error}");
            }
            // The engine rests now, so a probe that failed can run beside the end of the reply.
            if self.probes.due(Instant::now()) {
                self.engine.experts_mut().start_probe();
            }
            result
        }
    }

    #[allow(clippy::too_many_arguments)] // The parts of `Loaded` and of one request.
    fn generate(
        engine: &mut engine::Engine,
        conversation: &mut Conversation,
        mut guesser: impl Guesser,
        prompt: Prompt<'_>,
        sampling: &Sampling,
        asked: Reply,
        mut rule: Option<&mut dyn Rule>,
        deliver: &mut dyn FnMut(u32) -> bool,
        lasts: &dyn Fn(&[u32]) -> usize,
    ) -> Result<Value> {
        let settings = sampler::Settings {
            temperature: sampling.temperature,
            top_k: sampling.top_k,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
        };
        settings.validate().map_err(Fault::invalid)?;
        engine.serve(&settings, sampling.seed)?;
        if rule.is_some() {
            engine.hold();
        }
        let device = engine.device().clone();
        let used = engine.counters();
        let start = Instant::now();
        let options = Options::default();
        let read = conversation.read(&device, engine, &mut guesser, prompt, &options)?;
        let reading = start.elapsed() - read.before;
        let position = prompt.tokens.len() as u32;
        let admitted = match &mut rule {
            Some(rule) => rule.admitted(&[])?,
            None => None,
        };
        let odds = match admitted {
            Some(admitted) => {
                engine.odds_admitted(&settings, 0, position, &read.best, &admitted)?
            }
            None => engine.odds(&settings, 0, position, &read.best)?,
        };
        let weights: Vec<_> = odds.iter().map(|share| share.odds).collect();
        let mut draws = Seeded::new(sampling.seed);
        let first = odds[draws.pick(&weights)].id;
        // A shorter loan, which ends with `joined`.
        let rule = rule.map(|rule| rule as &mut dyn Rule);
        let session = conversation.session().expect("the prompt left it");
        let joined = Joined::new(&device, engine, session, guesser, settings)?
            .after(read.unread)
            .held(rule, prompt.tokens.len());
        let (joined, text, counts) =
            reply(joined, prompt.tokens, first, asked, draws, deliver, lasts)?;
        let window = joined.spent().window;
        drop(joined);
        conversation.end(text);
        let ms = |time: std::time::Duration| time.as_secs_f64() * 1e3;
        let now = engine.counters();
        Ok(
            json!({"cached_tokens":read.reused,"speculation":report(&counts),
            "session_ms":ms(read.before),"prompt_ms":ms(reading),
            "pass_ms":ms(read.pass),"step_ms":ms(read.steps),"draft_window_ms":window * 1e3,
            "experts":{"slots":engine.slots(),"routed":now.routed - used.routed,
                "read":now.read - used.read,"read_bytes":now.bytes - used.bytes,
                "waits":now.waits - used.waits}}),
        )
    }
}

/// No other machine loads the model.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub enum Loaded {}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
impl crate::serve::Engine for Loaded {
    fn capacity(&self) -> usize {
        match *self {}
    }
    fn text(&self) -> &[u32] {
        match *self {}
    }
    fn generate(
        &mut self,
        _: &[u32],
        _: &[usize],
        _: &Sampling,
        _: usize,
        _: Option<&mut dyn compute::output::Rule>,
        _: &mut dyn FnMut(u32) -> bool,
        _: &dyn Fn(&[u32]) -> usize,
    ) -> lwie_module_api::Result<Value> {
        match *self {}
    }
}
