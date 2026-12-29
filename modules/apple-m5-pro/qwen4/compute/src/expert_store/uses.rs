//! What earlier replies used, so that a new process fills its store with the
//! experts that a reply will likely ask for.
//!
//! An expert ranks by the chance that a reply uses it at all, not by how often.
//! One use brings it into the store, and the later ones cost nothing.

use crate::files::ModelFiles;
use crate::gguf::Directory;
use crate::qwen4::Trunk;
use crate::routing::store::{Load, Use};
use crate::routing::KEYS;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

/// The chance counts for this many tokens of a reply. A shorter reply weighs less.
const REACH: f64 = 256.0;
/// Past this weight the earlier replies count half, so that the file follows
/// what a person does now. QWEN4-57 has the count behind it.
const MOST_WEIGHT: f32 = 16.0;
const MARK: &[u8; 8] = b"LWIEUSE2";
/// The mark and the model.
const HEAD: usize = MARK.len() + size_of::<u64>();
const BYTES: usize = HEAD + (1 + KEYS) * size_of::<f32>() + size_of::<u64>();

/// The uses of one reply, by key.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplyUses {
    counts: Vec<u32>,
    tokens: usize,
}

impl Default for ReplyUses {
    fn default() -> Self {
        Self {
            counts: vec![0; KEYS],
            tokens: 0,
        }
    }
}

impl ReplyUses {
    /// Loads come block after block, so the first block counts the tokens.
    pub fn add(&mut self, load: &Load, uses: &[Use]) {
        if load.block == 0 {
            self.tokens += load.rows;
        }
        uses.iter()
            .for_each(|one| self.counts[one.key as usize] += one.rows);
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

/// A number that tells one model from another: from the size of its files, where
/// its experts lie, and their first bytes. A key means nothing for another model.
pub fn model_mark(directory: &Directory, trunk: &Trunk<'_>) -> io::Result<u64> {
    let mut bytes = Vec::new();
    for part in &directory.parts {
        bytes.extend(std::fs::metadata(&part.path)?.len().to_le_bytes());
    }
    for tensor in trunk
        .layers
        .iter()
        .flat_map(|layer| [layer.experts.gate, layer.experts.up, layer.experts.down])
    {
        bytes.extend(
            [tensor.part as u64, tensor.offset, tensor.bytes]
                .iter()
                .flat_map(|value| value.to_le_bytes()),
        );
    }
    if let Some(layer) = trunk.layers.first() {
        let mut first = vec![0; layer.experts.gate.bytes.min(4096) as usize];
        ModelFiles::open(directory)?.read(layer.experts.gate, 0, &mut first)?;
        bytes.extend(first);
    }
    Ok(checksum(&bytes))
}

/// The replies so far of one model, each weighing at most one.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedUses {
    model: u64,
    weight: f32,
    /// For each key, the sum of its chances over the replies.
    chances: Vec<f32>,
}

impl SavedUses {
    /// Without a reply yet. [`model_mark`] gives `model`.
    pub fn new(model: u64) -> Self {
        Self {
            model,
            weight: 0.0,
            chances: vec![0.0; KEYS],
        }
    }

    pub fn add(&mut self, reply: &ReplyUses) {
        if reply.tokens == 0 {
            return;
        }
        let tokens = reply.tokens as f64;
        let weight = (tokens / REACH).min(1.0);
        for (sum, &count) in self.chances.iter_mut().zip(&reply.counts) {
            let chance = 1.0 - (-f64::from(count) / tokens * REACH).exp();
            *sum += (weight * chance) as f32;
        }
        self.weight += weight as f32;
        if self.weight > MOST_WEIGHT {
            self.weight /= 2.0;
            self.chances.iter_mut().for_each(|sum| *sum /= 2.0);
        }
    }

    /// Every expert that a reply has used, the likeliest first and the lower one among equals.
    pub fn best(&self) -> Vec<u32> {
        let mut best: Vec<_> = (0..KEYS as u32)
            .filter(|&key| self.chances[key as usize] > 0.0)
            .collect();
        best.sort_by(|&a, &b| {
            self.chances[b as usize]
                .total_cmp(&self.chances[a as usize])
                .then(a.cmp(&b))
        });
        best
    }

    /// An error of the kind `InvalidData` names a file that these uses did not
    /// write, or not for this model.
    pub fn read(path: &Path, model: u64) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let damaged = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} does not hold the uses of this model's experts",
                    path.display()
                ),
            )
        };
        if bytes.len() != BYTES || !bytes.starts_with(MARK) {
            return Err(damaged());
        }
        let (content, sum) = bytes.split_at(BYTES - size_of::<u64>());
        if sum != checksum(content).to_le_bytes()
            || content[MARK.len()..HEAD] != model.to_le_bytes()
        {
            return Err(damaged());
        }
        let mut values = content[HEAD..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value));
        let weight = values.next().ok_or_else(damaged)?;
        Ok(Self {
            model,
            weight,
            chances: values.collect(),
        })
    }

    /// Replaces the file in one step, so a reader never finds half of it.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        let mut bytes = MARK.to_vec();
        bytes.extend(self.model.to_le_bytes());
        bytes.extend(
            std::iter::once(&self.weight)
                .chain(&self.chances)
                .flat_map(|value| value.to_le_bytes()),
        );
        bytes.extend(checksum(&bytes).to_le_bytes());
        let mut name = path
            .file_name()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "The uses need the name of a file",
                )
            })?
            .to_os_string();
        name.push(format!(".{}", std::process::id()));
        let new = path.with_file_name(name);
        std::fs::write(&new, bytes)
            .and_then(|()| std::fs::rename(&new, path))
            .inspect_err(|_| {
                let _ = std::fs::remove_file(&new);
            })
    }
}

/// What an engine found when it opened its file of uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsesAtStart {
    /// The experts that the file named, none without a usable one.
    pub experts: usize,
    /// Why a file that exists was not used, such as one of another model.
    pub refused: Option<String>,
}

/// Keeps the file of a running engine. A thread of its own writes it, so a reply
/// never waits for the SSD.
pub struct UsesFile {
    uses: SavedUses,
    start: UsesAtStart,
    shared: Arc<Shared>,
    writer: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// What the file should hold next. A newer version takes the place of one that waits.
    next: Option<SavedUses>,
    stopping: bool,
    failed: bool,
    /// Of the failure, until somebody has seen it.
    error: Option<io::Error>,
}

impl UsesFile {
    /// Starts with the uses of the file, or with none if it cannot be read or is
    /// of another model. [`start`](Self::start) tells which.
    pub fn open(path: PathBuf, model: u64) -> io::Result<Self> {
        let (uses, refused) = match SavedUses::read(&path, model) {
            Ok(uses) => (uses, None),
            // The first process has no file.
            Err(error) if error.kind() == io::ErrorKind::NotFound => (SavedUses::new(model), None),
            Err(error) => (SavedUses::new(model), Some(error.to_string())),
        };
        let start = UsesAtStart {
            experts: uses.best().len(),
            refused,
        };
        let shared = Arc::new(Shared::default());
        let own = shared.clone();
        let writer = std::thread::Builder::new()
            .name("lwie-expert-uses".into())
            .spawn(move || own.write(&path))?;
        Ok(Self {
            uses,
            start,
            shared,
            writer: Some(writer),
        })
    }

    pub fn uses(&self) -> &SavedUses {
        &self.uses
    }

    pub fn start(&self) -> &UsesAtStart {
        &self.start
    }

    /// Adds a reply and returns before the file has it. The error is that of an
    /// earlier write and comes once. After it nothing is written any more.
    pub fn add(&mut self, reply: &ReplyUses) -> io::Result<()> {
        let mut state = self.shared.lock();
        if let Some(error) = state.error.take() {
            return Err(error);
        }
        if !state.failed {
            self.uses.add(reply);
            state.next = Some(self.uses.clone());
            drop(state);
            self.shared.changed.notify_one();
        }
        Ok(())
    }
}

impl Drop for UsesFile {
    /// Returns once the last version is in the file.
    fn drop(&mut self) {
        self.shared.lock().stopping = true;
        self.shared.changed.notify_one();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write(&self, path: &Path) {
        let mut state = self.lock();
        loop {
            if let Some(uses) = state.next.take() {
                drop(state);
                let written = uses.write(path);
                state = self.lock();
                if let Err(error) = written {
                    (state.failed, state.error) = (true, Some(error));
                    return;
                }
            } else if state.stopping {
                return;
            } else {
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
    }
}

/// FNV-1a.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |sum, &byte| {
        (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}
