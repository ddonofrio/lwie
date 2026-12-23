//! Cache the exact first-layer projection of each token in plain paired decode.
use std::io;

use crate::metal::{Encoder, Kernel, Slice};

const ROW_FLOATS: usize = (crate::qwen35::RECURRENT_QKV
    + crate::qwen35::WIDTH
    + 2 * crate::qwen35::RECURRENT_RANK) as usize;
const THREADS: u32 = 128;
const GROUPS: u32 = 2 * (ROW_FLOATS as u32 / 4).div_ceil(THREADS);
#[cfg(feature = "sequences")]
const ABSENT: u32 = u32::MAX;

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "sequences"), allow(dead_code))]
enum Transfer {
    Restore([u32; 2]),
    Save([u32; 2]),
}

/// The transfer staged for one pass. Publish its slots after the GPU succeeds.
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    storage: Slice,
    transfer: Transfer,
    #[cfg(feature = "sequences")]
    ids: [u32; 2],
    #[cfg(feature = "sequences")]
    slots: [u32; 2],
}

impl Pair {
    pub(crate) fn restores(self) -> bool {
        matches!(self.transfer, Transfer::Restore(_))
    }

    pub(crate) fn encode(self, encoder: &mut impl Encoder, planes: [Slice; 4]) -> io::Result<()> {
        let (kernel, slots) = match self.transfer {
            Transfer::Restore(slots) => (Kernel::FirstProjectionLoad, slots),
            Transfer::Save(slots) => (Kernel::FirstProjectionStore, slots),
        };
        let [a, b] = slots.map(u32::to_le_bytes);
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&a);
        bytes[4..].copy_from_slice(&b);
        let [qkv, z, alpha, beta] = planes;
        encoder.dispatch(
            kernel,
            GROUPS,
            THREADS,
            &[self.storage, qkv, z, alpha, beta],
            Some((5, &bytes)),
        )?;
        encoder.buffer_barrier()
    }
}

#[cfg(feature = "sequences")]
mod paired {
    use super::*;

    const WAYS: usize = 4;
    const SETS: usize = 64;
    const SLOTS: usize = WAYS * SETS;
    pub(crate) const CACHE_BYTES: usize = SLOTS * ROW_FLOATS * size_of::<f32>();

    #[derive(Clone, Copy)]
    struct Entry {
        used: u64,
        id: u32,
    }

    /// Inactive blocked-prefill scratch holds the GPU rows. The metadata is
    /// cleared before any blocked-prefill command reuses those bytes.
    pub(crate) struct Cache {
        entries: [Entry; SLOTS],
        clock: u64,
    }

    impl Default for Cache {
        fn default() -> Self {
            Self {
                entries: [Entry {
                    used: 0,
                    id: ABSENT,
                }; SLOTS],
                clock: 0,
            }
        }
    }

    impl Cache {
        fn set(id: u32) -> std::ops::Range<usize> {
            let set = (id.wrapping_mul(0x9E37_79B9) >> (32 - SETS.trailing_zeros())) as usize;
            set * WAYS..(set + 1) * WAYS
        }

        fn lookup(&self, id: u32) -> Option<u32> {
            Self::set(id)
                .find(|&slot| self.entries[slot].id == id)
                .map(|slot| slot as u32)
        }

        #[cfg(test)]
        pub(crate) fn contains(&self, id: u32) -> bool {
            self.lookup(id).is_some()
        }

        pub(crate) fn plan(&self, storage: Slice, ids: [u32; 2]) -> Pair {
            let mut slots = ids.map(|id| self.lookup(id).unwrap_or(ABSENT));
            let mut save = [ABSENT; 2];
            let transfer = if slots.contains(&ABSENT) {
                for i in 0..2 {
                    if slots[i] != ABSENT {
                        continue;
                    }
                    if i == 1 && ids[1] == ids[0] {
                        slots[1] = slots[0];
                        continue;
                    }
                    let slot = Self::set(ids[i])
                        .filter(|&j| j as u32 != slots[1 - i])
                        .min_by_key(|&j| self.entries[j].used)
                        .unwrap() as u32;
                    slots[i] = slot;
                    save[i] = slot;
                }
                Transfer::Save(save)
            } else {
                Transfer::Restore(slots)
            };
            Pair {
                storage,
                ids,
                slots,
                transfer,
            }
        }

        pub(crate) fn complete(&mut self, pass: Pair) {
            self.clock += 1;
            for (id, slot) in pass.ids.into_iter().zip(pass.slots) {
                self.entries[slot as usize] = Entry {
                    used: self.clock,
                    id,
                };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn cache_keeps_both_columns_in_one_set_and_saves_duplicate_ids_once() {
            let storage = Slice {
                buffer: 0,
                byte_offset: 0,
            };
            let mut cache = Cache::default();
            let ids: Vec<_> = (0..1000)
                .filter(|&id| Cache::set(id) == Cache::set(0))
                .take(5)
                .collect();
            let pass = cache.plan(storage, [ids[0]; 2]);
            assert!(matches!(pass.transfer, Transfer::Save([0, ABSENT])));
            assert!(!cache.contains(ids[0]));
            cache.complete(pass);
            assert!(cache.plan(storage, [ids[0]; 2]).restores());
            for &id in &ids[1..] {
                let miss = cache.plan(storage, [ids[0], id]);
                assert!(matches!(miss.transfer, Transfer::Save([ABSENT, _])));
                assert_ne!(miss.slots[0], miss.slots[1]);
                cache.complete(miss);
                assert!(cache.plan(storage, [id, ids[0]]).restores());
            }
            assert!(!cache.contains(ids[1]));
        }
    }
}

#[cfg(feature = "sequences")]
pub(crate) use paired::{Cache, CACHE_BYTES};
