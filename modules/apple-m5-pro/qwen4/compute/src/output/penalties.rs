//! Lowers or raises the scores of tokens that a text already has, as Splash does
//! (`../../../head.md`).

use std::collections::HashMap;
use std::io;

/// What a request asks for. The neutral values change nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalties {
    /// Taken once from each token of the reply. From -2 to 2.
    pub presence: f64,
    /// Taken for each time that the reply has the token. From -2 to 2.
    pub frequency: f64,
    /// Divides a positive score and multiplies a negative one, for each token of the
    /// prompt and the reply. Above 0.
    pub repetition: f64,
}

impl Penalties {
    pub const NONE: Self = Self {
        presence: 0.0,
        frequency: 0.0,
        repetition: 1.0,
    };

    pub fn validate(&self) -> io::Result<()> {
        let wrong = |name, value, range| {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name} is {value}, and has to be {range}"),
            ))
        };
        for (name, value) in [
            ("presence_penalty", self.presence),
            ("frequency_penalty", self.frequency),
        ] {
            if !(-2.0..=2.0).contains(&value) {
                return wrong(name, value, "from -2 to 2");
            }
        }
        if !(self.repetition > 0.0 && self.repetition.is_finite()) {
            return wrong("repetition_penalty", self.repetition, "above 0");
        }
        Ok(())
    }

    /// The score of a token that the text has, `count` times in the reply.
    pub fn apply(&self, score: f32, count: u32) -> f32 {
        let factor = if score > 0.0 {
            1.0 / self.repetition as f32
        } else {
            self.repetition as f32
        };
        let left = if count > 0 {
            self.frequency as f32 * count as f32 + self.presence as f32
        } else {
            0.0
        };
        score * factor - left
    }
}

/// A token and how often the reply has it.
pub type Entry = [u32; 2];

/// The tokens that a text has, each once, for one request.
#[derive(Debug)]
pub struct History {
    pub penalties: Penalties,
    /// Tokens of the prompt, which come first in the text.
    prompt: u32,
    listed: Vec<Entry>,
    places: HashMap<u32, usize>,
    /// Entries that changed since `changes`.
    changed: Vec<usize>,
}

impl History {
    pub fn new(penalties: Penalties, prompt: &[u32]) -> Self {
        let mut history = Self {
            penalties,
            prompt: prompt.len() as u32,
            listed: Vec::new(),
            places: HashMap::new(),
            changed: Vec::new(),
        };
        // Only the repetition penalty looks at the prompt.
        if penalties.repetition != 1.0 {
            prompt.iter().for_each(|&token| history.count(token, 0));
        }
        history
    }

    fn count(&mut self, token: u32, more: u32) {
        let place = *self.places.entry(token).or_insert_with(|| {
            self.listed.push([token, 0]);
            self.listed.len() - 1
        });
        self.listed[place][1] += more;
        self.changed.push(place);
    }

    /// Adds a token that the text now has at `position`.
    pub fn add(&mut self, position: u32, token: u32) {
        if position >= self.prompt {
            self.count(token, 1);
        }
    }

    pub fn listed(&self) -> &[Entry] {
        &self.listed
    }

    /// The entries that the tokens of a path change. They count in place of those of
    /// the list, and only for the row at the end of that path. `path` holds the
    /// position and the token of each row, which the text does not have yet.
    pub fn along(&self, path: impl IntoIterator<Item = (u32, u32)>) -> Vec<Entry> {
        let mut entries: Vec<Entry> = Vec::new();
        for (_, token) in path
            .into_iter()
            .filter(|(position, _)| *position >= self.prompt)
        {
            match entries.iter_mut().find(|entry| entry[0] == token) {
                Some(entry) => entry[1] += 1,
                None => entries.push([
                    token,
                    1 + self
                        .places
                        .get(&token)
                        .map_or(0, |&place| self.listed[place][1]),
                ]),
            }
        }
        entries
    }

    /// Changes the scores of a row whose path gave `along`. This is the scalar form.
    pub fn penalize(&self, scores: &mut [f32], along: &[Entry]) {
        let kept = self
            .listed
            .iter()
            .filter(|entry| along.iter().all(|other| other[0] != entry[0]));
        for &[token, count] in kept.chain(along) {
            let score = &mut scores[token as usize];
            *score = self.penalties.apply(*score, count);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Penalize, Stored};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Entry, History, Penalties};
    use crate::dense_product::Rows;
    use crate::metal::{Command, Device, Pipeline, View};
    use crate::output::NO_TOKEN;
    use std::io;

    const SOURCE: &str = include_str!("penalties.metal");
    const THREADS: usize = 256;
    /// The rows of a pass, and so the most tokens of a path in it.
    const PATH: usize = 16;

    /// The kernel that changes the scores.
    #[derive(Debug)]
    pub struct Penalize(Pipeline);

    impl Penalize {
        pub fn new(device: &Device) -> io::Result<Self> {
            let defines = [("PATH", PATH as i64), ("THREADS", THREADS as i64)];
            Ok(Self(
                device
                    .library(SOURCE, &defines)?
                    .pipeline("lwie_penalize", THREADS)?,
            ))
        }

        /// Changes the scores of `rows` rows in place, after `Stored::place`. Needs a
        /// barrier before and after.
        pub fn encode(
            &self,
            command: &mut Command,
            scores: Rows<'_>,
            stored: &Stored,
            rows: usize,
        ) {
            let Penalties {
                presence,
                frequency,
                repetition,
            } = stored.history.penalties;
            let entries = stored.history.listed.len() + PATH;
            let numbers = [presence, frequency, repetition].map(|value| (value as f32).to_bits());
            let constants = [
                entries as u32,
                scores.stride as u32,
                numbers[0],
                numbers[1],
                numbers[2],
            ];
            command.dispatch(
                &self.0,
                &[scores.view, &stored.list, &stored.paths],
                &constants,
                rows * entries.div_ceil(THREADS),
            );
        }
    }

    /// A history where the device can read it.
    #[derive(Debug)]
    pub struct Stored {
        pub history: History,
        list: View,
        paths: View,
    }

    impl Stored {
        /// Holds every token of the vocabulary, in 2 MB for that of the model.
        pub fn new(device: &Device, history: History, vocabulary: usize) -> io::Result<Self> {
            let list = device.buffer(vocabulary * size_of::<Entry>())?.whole();
            let paths = device.buffer(PATH * PATH * size_of::<Entry>())?.whole();
            Ok(Self {
                history,
                list,
                paths,
            })
        }

        /// Starts the text of another request in the same buffers. The new history
        /// writes each of its entries before a pass reads it.
        pub fn restart(&mut self, history: History) {
            self.history = history;
        }

        /// Writes what the next pass reads: the changes of the list, and the entries of
        /// the path of each row.
        ///
        /// # Safety
        /// No command that reads them runs.
        pub unsafe fn place(&mut self, rows: Vec<Vec<Entry>>) {
            for place in self.history.changed.drain(..) {
                // SAFETY: the caller leaves the bytes to this.
                unsafe { self.list.write(place * 2, &self.history.listed[place]) };
            }
            for (row, mut entries) in rows.into_iter().enumerate() {
                entries.resize(PATH, [NO_TOKEN, 0]);
                // SAFETY: as above.
                unsafe { self.paths.write(row * PATH * 2, entries.as_flattened()) };
            }
        }
    }
}
