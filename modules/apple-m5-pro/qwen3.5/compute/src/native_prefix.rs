//! The resident session's half of [`crate::prefix`]: copies of the recurrent
//! state, taken between the full blocks of an FP16 prompt, and the start of a
//! request from one of them. K/V slots stay where they are. Everything that
//! starts a sequence another way goes through `reset`, which drops the copies
//! and keeps their memory for the next ones.
use std::{ffi::c_void, io};

use super::{
    buffer_bytes, hybrid, lwie_metal_shared_buffer, lwie_metal_working_set, object, NativeModel,
    OwnedMetal,
};
use crate::{
    metal::Slice,
    prefill::{recurrent_copy, recurrent_copy_bytes},
    prefix::{self, Schedule},
};

struct Copy {
    position: usize,
    buffer: OwnedMetal,
}

#[derive(Default)]
pub(super) struct State {
    limit: usize,
    /// The prompt behind the copies and the K/V slots before its end.
    ids: Vec<u32>,
    schedule: Option<Schedule>,
    copies: Vec<Copy>,
    /// Length of the prompt that `begin` announced; 0 without one.
    announced: usize,
    /// Copies the prompt that `begin` announced takes while it runs.
    taking: Vec<Copy>,
    /// Memory of dropped copies. A new buffer costs the prompt that first
    /// writes it, so requests that share nothing use these again.
    spare: Vec<OwnedMetal>,
}

impl State {
    /// Forget the prompt and its copies. Their memory stays.
    pub(super) fn clear(&mut self) {
        let mut spare = std::mem::take(&mut self.spare);
        spare.extend(
            self.copies
                .drain(..)
                .chain(self.taking.drain(..))
                .map(|copy| copy.buffer),
        );
        *self = Self {
            limit: self.limit,
            spare,
            ..Self::default()
        };
    }

    /// Copies for a prompt that never ran hold nothing.
    fn abandon(&mut self) {
        self.announced = 0;
        self.spare
            .extend(self.taking.drain(..).map(|copy| copy.buffer));
    }

    /// Release the memory that `limit` copies cannot use.
    fn trim(&mut self, limit: usize) {
        self.copies.truncate(limit);
        self.spare.truncate(limit - self.copies.len());
    }

    /// Copies with memory, also those that hold nothing yet.
    pub(super) fn held(&self) -> usize {
        self.copies.len() + self.taking.len() + self.spare.len()
    }

    /// Positions and buffers of the copies the running prompt takes.
    pub(super) fn taking(&self) -> impl Iterator<Item = (usize, *const c_void)> + '_ {
        self.taking
            .iter()
            .map(|copy| (copy.position, copy.buffer.0))
    }
}

impl NativeModel {
    /// Keep up to `limit` copies of the recurrent state between requests
    /// (`prefix::MAX_SNAPSHOTS` at most). Zero releases them and makes every
    /// request start at position zero. A new session keeps none.
    pub fn set_prefix_snapshots(&mut self, limit: usize) -> io::Result<()> {
        if limit > prefix::MAX_SNAPSHOTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Too many prefix snapshots",
            ));
        }
        self.prefix.limit = limit;
        self.prefix.abandon();
        if limit == 0 {
            self.prefix.clear();
        }
        self.prefix.trim(limit);
        Ok(())
    }

    /// Bytes allocated for copies, including memory that waits for one.
    pub fn prefix_snapshot_bytes(&self) -> usize {
        self.prefix.held() * recurrent_copy_bytes(&self.bindings)
    }

    /// Start a request whose prompt is `tokens`, in place of `reset`. Returns
    /// how many of its first IDs are already processed. Follow it with
    /// [`Self::prompt`] and the same IDs. `stable` lists prompt lengths that
    /// later prompts are likely to share, most useful first.
    pub fn begin(&mut self, tokens: &[u32], stable: &[usize]) -> io::Result<usize> {
        self.prefix.abandon();
        let Some(schedule) = self.prompt_schedule(tokens.len())? else {
            self.start_afresh()?;
            return Ok(0);
        };
        if self.poisoned || self.prefix.schedule != Some(schedule) {
            self.prefix.clear();
        }
        let limit = self.prefix.limit.min(self.prefix_room());
        let held: Vec<_> = self.prefix.copies.iter().map(|c| c.position).collect();
        let shared = prefix::common(&self.prefix.ids, tokens);
        let plan = prefix::plan(shared, tokens.len(), schedule.width, &held, stable, limit);

        // The previous submission has completed, as `reset` requires too.
        if plan.resume == 0 {
            self.start_afresh()?;
        } else {
            self.restore(plan.resume)?;
        }
        // Reuse the memory of the copies that no longer serve.
        let (kept, dropped): (Vec<_>, Vec<_>) = std::mem::take(&mut self.prefix.copies)
            .into_iter()
            .partition(|c| plan.keep.contains(&c.position));
        self.prefix.copies = kept;
        self.prefix
            .spare
            .extend(dropped.into_iter().map(|copy| copy.buffer));
        self.prefix.trim(limit);
        for position in plan.capture {
            let buffer = match self.prefix.spare.pop() {
                Some(buffer) => buffer,
                // Without memory for a copy the prompt still runs.
                None => match object(
                    unsafe {
                        lwie_metal_shared_buffer(
                            self.device.0,
                            recurrent_copy_bytes(&self.bindings),
                        )
                    },
                    "Couldn't allocate a prefix snapshot",
                ) {
                    Ok(buffer) => buffer,
                    Err(_) => break,
                },
            };
            self.prefix.taking.push(Copy { position, buffer });
        }
        self.prefix.ids.clear();
        self.prefix.ids.extend_from_slice(tokens);
        self.prefix.schedule = Some(schedule);
        self.prefix.announced = tokens.len();
        Ok(plan.resume)
    }

    /// Process the prompt that [`Self::begin`] announced, except the IDs it
    /// found processed, and return the first token after it.
    pub fn prompt(&mut self, tokens: &[u32]) -> io::Result<u32> {
        let announced = std::mem::take(&mut self.prefix.announced);
        if announced == 0 {
            return self.consume(tokens, None, true);
        }
        if tokens != self.prefix.ids {
            self.prefix.abandon();
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The prompt differs from the announced one",
            ));
        }
        let result = self.consume_from(tokens, self.position, None, true);
        let taken = std::mem::take(&mut self.prefix.taking);
        if result.is_ok() {
            self.prefix.copies.extend(taken);
        } else {
            self.prefix
                .spare
                .extend(taken.into_iter().map(|copy| copy.buffer));
        }
        result
    }

    /// `reset`, unless the session is already at its start.
    pub fn start_afresh(&mut self) -> io::Result<()> {
        if self.position == 0 && !self.poisoned {
            self.prefix.clear();
            return Ok(());
        }
        self.reset()
    }

    /// The schedule of a whole prompt of `len` IDs from position zero, or
    /// `None` when it cannot leave or use a copy.
    fn prompt_schedule(&mut self, len: usize) -> io::Result<Option<Schedule>> {
        if self.prefix.limit == 0
            || !self.prefill_enabled
            || !self.hybrid_enabled
            || !self.half_prefill
            || self.bindings.workspace.sequences() != 1
            || len < hybrid::min_prompt(false)
            || len > self.capacity()
        {
            return Ok(None);
        }
        let wide = self.blocked_wide_width(len)?;
        self.plan_blocked_prefill(wide, false)?;
        let blocked = self
            .blocked_prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("No blocked prefill plan"))?;
        let width = blocked.plan.hybrid_width(len);
        if len <= width {
            return Ok(None);
        }
        Ok(Some(Schedule {
            width,
            attention: self.prefill_attention,
            single_register: hybrid::plain_single(self),
        }))
    }

    /// Copies that fit the working set beside everything else on the device,
    /// a loaded prediction head included, and the staging of a prompt.
    fn prefix_room(&self) -> usize {
        let recommended = unsafe { lwie_metal_working_set(self.device.0) };
        if recommended == 0 {
            return usize::MAX;
        }
        let widest = self.blocked_prefill.as_ref().map_or(0, |b| b.plan.widest());
        let staging: usize = hybrid::half_staging_sizes(widest).iter().sum();
        let others = self
            .metal_allocated_bytes()
            .saturating_sub(self.prefix_snapshot_bytes() as u64);
        let free = recommended.saturating_sub(others + staging as u64);
        (free / recurrent_copy_bytes(&self.bindings).max(1) as u64) as usize
    }

    /// Put the recurrent state copied at `position` back in place.
    fn restore(&mut self, position: usize) -> io::Result<()> {
        let index = self
            .prefix
            .copies
            .iter()
            .position(|c| c.position == position)
            .ok_or_else(|| io::Error::other("Missing prefix snapshot"))?;
        self.poisoned = true;
        self.trim_embedding();
        for (range, at) in recurrent_copy(&self.bindings) {
            let from = buffer_bytes(
                std::slice::from_mut(&mut self.prefix.copies[index].buffer),
                Slice {
                    buffer: 0,
                    byte_offset: at,
                },
                range.byte_len,
            )?;
            buffer_bytes(&mut self.buffers, range.start, range.byte_len)?.copy_from_slice(from);
        }
        self.position = position;
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(all(test, feature = "sampling"))]
mod tests {
    use super::*;
    use crate::{decode_workspace::Persistent, qwen35::VOCABULARY, sample::Params};
    use std::{env, fs::File, io::BufReader};

    /// Every byte later work reads: recurrent states, the K/V slots of the
    /// first `n` positions and the last scores.
    fn live(m: &mut NativeModel, n: usize) -> Vec<Vec<u8>> {
        let ranges: Vec<_> = m
            .bindings
            .workspace
            .persistent()
            .iter()
            .flat_map(|p| match *p {
                Persistent::Recurrent { history, state } => [
                    (history.start, history.byte_len),
                    (state.start, state.byte_len),
                ],
                Persistent::Attention { key, value } => {
                    [key, value].map(|r| (r.start, n * crate::attention_inputs::KV_SLOT_BYTES))
                }
            })
            .collect();
        let scores = (
            m.bindings.workspace.output().logits,
            VOCABULARY as usize * 4,
        );
        ranges
            .into_iter()
            .chain([scores])
            .map(|(at, len)| buffer_bytes(&mut m.buffers, at, len).unwrap().to_vec())
            .collect()
    }

    fn generate(m: &mut NativeModel, first: u32, n: usize) -> Vec<u32> {
        let mut ids = vec![first];
        while ids.len() < n {
            ids.push(m.greedy(&[*ids.last().unwrap()]).unwrap());
        }
        ids
    }

    #[test]
    #[ignore = "loads the 9B model and requires exclusive GPU access"]
    fn a_resumed_prompt_leaves_the_bits_of_a_whole_one() {
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader = BufReader::new(file);
        let bpe =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
                .unwrap();
        let text = crate::text::encode(
            &bpe,
            include_str!("../tests/fixtures/python_decode_3000.py"),
        )
        .unwrap();
        let other = crate::text::encode(
            &bpe,
            include_str!("../tests/fixtures/quijote_deep_3000.txt"),
        )
        .unwrap();
        let ids: Vec<u32> = text
            .iter()
            .chain(&other)
            .copied()
            .cycle()
            .take(12_000)
            .collect();
        // The first prompt, the shared part and the follow-up's length, with
        // the position the follow-up must resume at.
        let cases = [
            (9000, 9000, 9040, 8192),
            (9000, 9000, 11_500, 8192),
            (9000, 9000, 9000, 8192),
            (9000, 8192, 10_000, 8192),
            (9000, 8191, 10_000, 4096),
            (9000, 4095, 10_000, 0),
            (8193, 8193, 8194, 8192),
            (1500, 1500, 2000, 1024),
            (1500, 1500, 3000, 0),
            (700, 700, 900, 512),
            (9000, 9000, 300, 0),
        ];
        let mut model = NativeModel::load(reader, size, 12_200).unwrap();
        model.set_fp16_prefill(true).unwrap();
        for sampling in [None, Some(Params::recommended(7))] {
            model.set_sampling(sampling).unwrap();
            for (first, shared, len, resume) in cases {
                let mut next = ids[..shared.min(len)].to_vec();
                next.extend(ids.iter().rev().take(len - next.len()));
                model.set_prefix_snapshots(0).unwrap();
                // The reference runs one block at a time. The other prompts
                // interleave theirs when they share weight expansions.
                let blocks = std::mem::replace(&mut model.shared_blocks, 1);
                assert_eq!(model.begin(&next, &[]).unwrap(), 0);
                let id = model.prompt(&next).unwrap();
                model.shared_blocks = blocks;
                let whole = (live(&mut model, len), generate(&mut model, id, 32));

                model.set_prefix_snapshots(3).unwrap();
                model.begin(&ids[..first], &[5000.min(first)]).unwrap();
                let id = model.prompt(&ids[..first]).unwrap();
                generate(&mut model, id, 20);
                assert_eq!(
                    model.begin(&next, &[]).unwrap(),
                    resume,
                    "{first} {shared} {len}"
                );
                let id = model.prompt(&next).unwrap();
                let state = live(&mut model, len);
                for (i, (a, b)) in whole.0.iter().zip(&state).enumerate() {
                    assert!(a == b, "range {i} differs after {first} {shared} {len}");
                }
                assert_eq!(
                    whole.1,
                    generate(&mut model, id, 32),
                    "{first} {shared} {len}"
                );
                println!(
                    "PREFIX first={first} shared={shared} len={len} resume={resume} sampled={}",
                    sampling.is_some()
                );
            }
        }
        model.begin(&ids[..9000], &[]).unwrap();
        model.prompt(&ids[..9000]).unwrap();
        // A reset drops the copies, and their memory serves the next prompt.
        let held = model.prefix_snapshot_bytes();
        assert_ne!(held, 0);
        model.reset().unwrap();
        assert_eq!(
            (
                model.begin(&ids[..9000], &[]).unwrap(),
                model.prefix_snapshot_bytes()
            ),
            (0, held)
        );
        assert!(model.prompt(&ids[..8999]).is_err());
        assert_eq!(model.prefix_snapshot_bytes(), held);
        model.set_prefix_snapshots(0).unwrap();
        assert_eq!(model.prefix_snapshot_bytes(), 0);
    }

    #[test]
    #[cfg(feature = "mtp")]
    #[ignore = "loads the 9B model and its prediction head and requires exclusive GPU access"]
    fn a_resumed_prompt_leaves_the_head_as_a_whole_one() {
        use crate::native_model::mtp::{generate_mtp, CatchUp, MtpHead};
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader = BufReader::new(file);
        let bpe =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
                .unwrap();
        let text = crate::text::encode(
            &bpe,
            include_str!("../tests/fixtures/python_decode_3000.py"),
        )
        .unwrap();
        let ids: Vec<u32> = text.iter().copied().cycle().take(12_000).collect();
        let mut model = NativeModel::load(reader, size, 12_200).unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(
            &model,
            env::var_os("LWIE_MTP_GGUF").expect("point at the head"),
        )
        .unwrap();
        model.set_fp16_prefill(true).unwrap();
        for (first, len, resume) in [
            (5000, 6000, 4096),
            (7000, 9000, 6144),
            (9000, 7000, 4096),
            (1500, 3000, 0),
        ] {
            let mut run = |limit: usize, before: bool| {
                model.set_prefix_snapshots(0).unwrap();
                model.set_prefix_snapshots(limit).unwrap();
                if before {
                    // The second point is what a shorter follow-up resumes at.
                    model.begin(&ids[..first], &[5000.min(first)]).unwrap();
                    let id = model.prompt(&ids[..first]).unwrap();
                    head.follow(&mut model, id).unwrap();
                    generate_mtp(
                        &mut model,
                        &mut head,
                        &ids[..first],
                        id,
                        40,
                        u32::MAX,
                        CatchUp::Lazy,
                    )
                    .unwrap();
                }
                let reused = model.begin(&ids[..len], &[]).unwrap();
                let id = model.prompt(&ids[..len]).unwrap();
                head.follow(&mut model, id).unwrap();
                let state = (live(&mut model, len), head.pending_row().unwrap());
                let (output, stats) = generate_mtp(
                    &mut model,
                    &mut head,
                    &ids[..len],
                    id,
                    64,
                    u32::MAX,
                    CatchUp::Lazy,
                )
                .unwrap();
                (reused, state, output, stats.head, stats.lookup)
            };
            let whole = run(0, false);
            let resumed = run(3, true);
            assert_eq!((whole.0, resumed.0), (0, resume), "{first} {len}");
            assert!(whole.1 == resumed.1, "state differs after {first} {len}");
            assert_eq!(
                (whole.2, whole.3, whole.4),
                (resumed.2, resumed.3, resumed.4)
            );
            println!("PREFIX_HEAD first={first} len={len} resume={resume}");
        }
    }
}
