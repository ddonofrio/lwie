//! The expert store in device memory, on any Mac with Apple silicon.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/qwen4.rs"]
mod fixture;

use lwie_qwen4_metal::expert::{arrange, Layout};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, ABSENT, CHUNK, GUESS_ROOMS, SLOTS_SOURCE, STAGED, STAGE_BYTES};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::routing::store::{Load, Use};
use lwie_qwen4_metal::{gguf, qwen4};
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

const SLOT: usize = EXPERT_BYTES as usize;

/// Copies the experts whose keys it gets, as a pass would find them.
const COPY: &str = "
kernel void copy(device const uint *table [[buffer(0)]], device const LwieChunk *chunks [[buffer(1)]],
                 device const uint *keys [[buffer(2)]], device metal::packed_uint4 *output [[buffer(3)]],
                 uint group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint vectors = LWIE_SLOT_BYTES / 16;
    const uint slot = table[keys[group]];
    if (slot == LWIE_ABSENT) return;
    device const metal::packed_uint4 *expert = (device const metal::packed_uint4 *)lwie_slot(chunks, slot);
    for (uint at = thread_index; at < vectors; at += 256) output[group * vectors + at] = expert[at];
}";

fn expert(key: u32) -> Vec<u8> {
    let mut state = key.wrapping_mul(2_654_435_761) | 1;
    (0..SLOT).map(|_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    }).collect()
}

#[test]
fn the_device_finds_every_expert_in_tiles() {
    let files = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    // The first two come with the fill, one because it is among the best, and one load of block 39 misses more than one turn reads.
    let mut keys = vec![0, 39 * 256 + 250];
    keys.extend((0..=STAGED as u32 + 1).map(|index| 39 * 256 + 255 - index * 7));
    let mut stored = HashMap::new();
    // These come after the store grew.
    let more = [241, 248, 255].map(|expert| 38 * 256 + expert);
    for &key in keys.iter().chain(&more) {
        let bytes = expert(key);
        let layer = &bound.trunk.layers[key as usize / 256].experts;
        let mut start = 0;
        for tensor in [layer.gate, layer.up, layer.down] {
            let size = (tensor.bytes / 256) as usize;
            let file = std::fs::OpenOptions::new().write(true).open(&directory.parts[tensor.part].path).unwrap();
            file.write_all_at(&bytes[start..start + size], tensor.offset + u64::from(key % 256) * size as u64).unwrap();
            start += size;
        }
        stored.insert(key, arrange(Layout::Tiles, &bytes).unwrap());
    }

    let device = Device::open().unwrap();
    let copy = device.library(&format!("{SLOTS_SOURCE}{COPY}"), &[]).unwrap().pipeline("copy", 256).unwrap();
    let experts = ExpertFiles::open(&directory, &bound.trunk, Reading::default()).unwrap();
    // Nine whole chunks and one of 12 slots.
    let mut store = Slots::new(&device, experts, 300, Box::new(Recent::new(300))).unwrap();
    let again = ExpertFiles::open(&directory, &bound.trunk, Reading::default()).unwrap();
    let mut lending = Slots::with_front(&device, again, 350, Box::new(Recent::new(350)), 3).unwrap();
    let check = |store: &Slots, keys: &[u32]| {
        let list = device.buffer_of(keys).unwrap();
        let output = device.buffer(keys.len() * SLOT).unwrap();
        let mut command = device.command().unwrap();
        command.dispatch::<u32>(&copy, &[&store.table(), &store.chunks(), &list.whole(), &output.whole()], &[], keys.len());
        command.commit().wait().unwrap();
        for (index, key) in keys.iter().enumerate() {
            // SAFETY: the only command that writes the output has ended.
            let found = unsafe { output.whole().read::<u8>(index * SLOT, SLOT) };
            assert!(found == stored[key], "expert {key}");
            // SAFETY: no command uses the store.
            assert!(unsafe { store.expert(*key).unwrap().read::<u8>(0, SLOT) } == stored[key], "slot of expert {key}");
        }
    };
    assert_eq!(store.fill(&keys[1..2]).unwrap().experts, 300);
    check(&store, &keys[..2]);

    let mut used = keys[1..].to_vec();
    used.sort_unstable();
    let uses: Vec<_> = used.iter().map(|&key| Use { key, rows: 1 }).collect();
    let load = Load { uses: 0..uses.len(), session: 0, token: 0, rows: 4, block: 39, counted: true, clock: 0 };
    // SAFETY: no command uses the store.
    let served = unsafe { store.serve(&load, &uses) }.unwrap();
    assert_eq!(served.each.len(), STAGED + 2);
    assert!(served.total >= served.read && !served.read.is_zero());
    let counters = store.counters();
    assert_eq!((counters.routed, counters.read, counters.replaced, counters.waits), (STAGED as u64 + 3, STAGED as u64 + 2, STAGED as u64 + 2, 1));
    assert_eq!(counters.bytes, (STAGED as u64 + 2) * EXPERT_BYTES);
    check(&store, &used);
    // SAFETY: as above.
    unsafe {
        assert!(store.serve(&load, &uses).unwrap().each.is_empty());
        // The first expert of the fill was the first to leave.
        assert_eq!(store.table().read::<u32>(0, 1), [ABSENT]);
        assert_eq!(store.release_chunk().unwrap(), 12 * SLOT);
        assert_eq!(store.release_chunk().unwrap(), 32 * SLOT);
        assert_eq!(store.slots(), 256);
        assert!(store.release_chunk().is_err());
        assert_eq!(store.chunks().read::<u64>(8, 2), [0, 0]);
    }
    check(&store, &used);

    // The store is full, so the next experts take the new slots.
    let step = |keys: &[u32]| {
        let uses: Vec<_> = keys.iter().map(|&key| Use { key, rows: 1 }).collect();
        (Load { uses: 0..uses.len(), session: 0, token: 0, rows: 4, block: 38, counted: true, clock: 0 }, uses)
    };
    let ((first, first_uses), (second, second_uses)) = (step(&more[..2]), step(&more[2..]));
    // SAFETY: as above, and the one command that is encoded here ends before
    // the store changes its size.
    unsafe {
        assert!(store.grow(255).is_err());
        assert_eq!(store.grow(256).unwrap(), 0);
        assert_eq!(store.grow(261).unwrap(), 5 * SLOT);
        let replaced = store.counters().replaced;
        assert_eq!(store.serve(&first, &first_uses).unwrap().each.len(), 2);
        check(&store, &more[..2]);
        // An expert is on its way while the chunk of five slots becomes a whole
        // one and another follows it.
        let change = store.begin(&second, &second_uses);
        store.read_staged(&change.reads).unwrap();
        // Another thread can bring the memory. It fits only the store that it was planned for.
        let late = store.growth(280).unwrap();
        let growth = store.growth(300).unwrap();
        let growth = std::thread::spawn(move || growth.allocate()).join().unwrap().unwrap();
        assert_eq!((store.slots(), growth.slots()), (261, 300));
        assert_eq!(store.attach(growth).unwrap(), 39 * SLOT);
        assert!(store.attach(late.allocate().unwrap()).is_err());
        let mut command = device.command().unwrap();
        // As an expert that the caller read into its own room.
        store.encode_from(&mut command, change.reads[0], &store.staging().part(0, STAGE_BYTES).unwrap()).unwrap();
        command.commit().wait().unwrap();
        assert!(store.grow(301).is_err() && store.release_chunk().is_err());
        store.publish(&change.reads);
        assert_eq!((store.slots(), store.counters().replaced), (300, replaced));
        let addresses = store.chunks().read::<u64>(8, 3);
        assert!(addresses[0] != 0 && addresses[1] != 0 && addresses[2] == 0);
    }
    check(&store, &more);
    check(&store, &used);

    // The first two of three chunks in one buffer leave the store and come back.
    lending.fill(&used).unwrap();
    // SAFETY: no command uses the store.
    unsafe {
        assert!(lending.lend(3 * CHUNK * SLOT).is_err() && lending.lend(0).is_err());
        for round in 0..2 {
            let replaced = lending.counters().replaced;
            let memory = lending.lend(CHUNK * SLOT + 1).unwrap();
            assert_eq!((memory.length(), lending.lent(), lending.slots()), (2 * CHUNK * SLOT, 2 * CHUNK, 350));
            memory.bytes_mut().fill(0xa5);
            check(&lending, &used);
            assert!((0..lending.slots() as u32).all(|slot| lending.slot(slot).length() == SLOT));
            assert!(lending.lend(1).is_err());
            // One chunk stays away, and then both are back and empty.
            lending.take_back(1);
            assert_eq!(lending.lent(), CHUNK);
            check(&lending, &used);
            lending.take_back(0);
            assert_eq!(lending.lent(), 0);
            // The second chunk serves guesses, and the first one is a window for a while.
            lending.lend(2 * CHUNK * SLOT).unwrap();
            assert!(lending.take_back_for_guesses(1));
            assert_eq!((lending.guess_rooms(), lending.lent()), (GUESS_ROOMS, 2 * CHUNK));
            let absent: Vec<u32> = (0..40 * 256).filter(|&key| lending.expert(key).is_none()).take(GUESS_ROOMS + 1).collect();
            absent.iter().for_each(|&key| lending.guess(key));
            assert_eq!(lending.ahead().refused, round + 1);
            lending.take_back(0);
            assert_eq!(lending.lent(), CHUNK);
            check(&lending, &used);
            assert!(lending.lend(1).is_err(), "the guesses are there");
            assert!(lending.end_guesses(true));
            assert_eq!((lending.guess_rooms(), lending.lent(), lending.staging().length()), (0, 0, STAGED * STAGE_BYTES));
            // Without a chunk after the window there are none.
            lending.lend(CHUNK * SLOT).unwrap();
            assert!(!lending.take_back_for_guesses(1));
            assert_eq!((lending.guess_rooms(), lending.lent()), (0, CHUNK));
            lending.take_back(0);
            check(&lending, &used);
            // The new experts find an empty slot.
            let ((load, uses), found) = (step(&more), lending.expert(more[0]).is_some());
            assert_eq!(lending.serve(&load, &uses).unwrap().each.len(), if found { 0 } else { more.len() }, "round {round}");
            assert_eq!(lending.counters().replaced, replaced);
            check(&lending, &more);
        }
        // The last chunks go back to the system, but never one of the first three.
        lending.release_chunk().unwrap();
        lending.release_chunk().unwrap();
        assert_eq!(lending.slots(), 288);
        assert!(lending.lend(2 * CHUNK * SLOT).is_err());
        lending.lend(CHUNK * SLOT).unwrap().bytes_mut().fill(0);
        assert!(lending.release_chunk().is_err());
        check(&lending, &used);
        check(&lending, &more);
    }
}
