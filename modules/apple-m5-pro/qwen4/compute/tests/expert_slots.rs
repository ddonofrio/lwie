//! The expert store in device memory, on any Mac with Apple silicon.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/qwen4.rs"]
mod fixture;

use lwie_qwen4_metal::expert::{arrange, Layout};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, ABSENT, SLOTS_SOURCE, STAGED};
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
    // The first two come with the fill, and one load of block 39 misses more than one turn reads.
    let mut keys = vec![0, 39 * 256 + 1];
    keys.extend((0..=STAGED as u32 + 1).map(|index| 39 * 256 + 255 - index * 7));
    let mut stored = HashMap::new();
    let mut others = [Layout::Wide, Layout::Broad].map(|layout| (layout, HashMap::new()));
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
        for (layout, experts) in &mut others {
            experts.insert(key, arrange(*layout, &bytes).unwrap());
        }
    }

    let device = Device::open().unwrap();
    let copy = device.library(&format!("{SLOTS_SOURCE}{COPY}"), &[]).unwrap().pipeline("copy", 256).unwrap();
    let open = || ExpertFiles::open(&directory, &bound.trunk, Reading::default()).unwrap();
    // Nine whole chunks and one of 12 slots.
    let mut store = Slots::new(&device, open(), 300, Box::new(Recent::new(300))).unwrap();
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
    assert_eq!(store.fill().unwrap().experts, 300);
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
        assert_eq!(store.grow(300).unwrap(), 39 * SLOT);
        let mut command = device.command().unwrap();
        store.encode_staged(&mut command, &change.reads).unwrap();
        command.commit().wait().unwrap();
        assert!(store.grow(301).is_err() && store.release_chunk().is_err());
        store.publish(&change.reads);
        assert_eq!((store.slots(), store.counters().replaced), (300, replaced));
        let addresses = store.chunks().read::<u64>(8, 3);
        assert!(addresses[0] != 0 && addresses[1] != 0 && addresses[2] == 0);
    }
    check(&store, &more);
    check(&store, &used);

    // The other orders.
    drop(store);
    for (layout, experts) in others {
        let mut store = Slots::ordered(&device, open(), 300, Box::new(Recent::new(300)), layout).unwrap();
        store.fill().unwrap();
        // SAFETY: no command uses the store.
        unsafe {
            store.serve(&load, &uses).unwrap();
            for key in &used {
                assert!(store.expert(*key).unwrap().read::<u8>(0, SLOT) == experts[key], "{layout:?}, expert {key}");
            }
        }
    }
    assert!(Slots::ordered(&device, open(), 300, Box::new(Recent::new(300)), Layout::Planes).is_err());
}
