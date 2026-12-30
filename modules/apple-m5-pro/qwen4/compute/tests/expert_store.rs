//! The account of the expert store against the offline replay, and its reads
//! against the bytes of a file. The device part is in `expert_slots.rs`.

#[path = "fixtures/qwen4.rs"]
mod fixture;
#[path = "fixtures/routing/mod.rs"]
mod routes;

use lwie_qwen4_metal::expert_store::{
    first_fill, Admission, ExpertFiles, Placed, Reading, Recent, Release, Replacement, Residency, PAGE, STAGE_BYTES,
};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::routing::store::{replacement, run, Load, Policy, Replay, Use};
use lwie_qwen4_metal::routing::{BLOCKS, EXPERTS, KEYS};
use lwie_qwen4_metal::{gguf, qwen4};
use std::collections::HashSet;
use std::os::unix::fs::FileExt;

const POLICIES: [Policy; 5] =
    [Policy::Recent, Policy::Adaptive, Policy::Frequent(64.0), Policy::Switching(64.0), Policy::Optimum];

/// A store whose slots hold the key of an expert in place of its bytes.
struct Store {
    residency: Residency,
    contents: Vec<Option<u32>>,
}

impl Store {
    fn new(slots: usize, policy: Box<dyn Replacement>) -> Self {
        Self { residency: Residency::new(slots, policy), contents: vec![None; slots] }
    }

    fn write(&mut self, placed: &[Placed]) {
        placed.iter().for_each(|one| self.contents[one.slot as usize] = Some(one.key));
        self.residency.publish(placed);
    }

    fn load(&mut self, load: &Load, uses: &[Use]) -> Admission {
        let change = self.residency.admit(load, uses);
        for key in &change.evicted {
            assert_eq!(self.residency.slot(*key), None);
            assert!(uses.iter().all(|one| one.key != *key), "a load evicts none of its own experts");
        }
        self.write(&change.reads);
        for one in uses {
            let slot = self.residency.slot(one.key).expect("every used expert is there");
            assert_eq!(self.contents[slot as usize], Some(one.key));
        }
        change
    }

    fn release(&mut self, count: usize) -> Release {
        let change = self.residency.release(count);
        for one in &change.moves {
            assert_eq!(self.contents[one.from as usize], Some(one.key));
            self.contents[one.to as usize] = Some(one.key);
        }
        self.contents.truncate(self.residency.slots());
        self.check();
        change
    }

    fn grow(&mut self, count: usize) {
        let before = self.held();
        self.residency.grow(count);
        self.contents.resize(self.residency.slots(), None);
        self.check();
        assert_eq!(self.held(), before);
    }

    /// Every expert that the account names is in its slot, so no two share one.
    fn check(&self) {
        for key in 0..KEYS as u32 {
            if let Some(slot) = self.residency.slot(key) {
                assert_eq!(self.contents[slot as usize], Some(key));
            }
        }
    }

    fn held(&self) -> HashSet<u32> {
        (0..KEYS as u32).filter(|&key| self.residency.slot(key).is_some()).collect()
    }
}

fn load(block: usize, experts: &[u32]) -> (Load, Vec<Use>) {
    let uses: Vec<_> = experts.iter().map(|expert| Use { key: (block * EXPERTS) as u32 + expert, rows: 1 }).collect();
    (Load { uses: 0..uses.len(), session: 0, token: 0, rows: 1, block, counted: true, clock: 0 }, uses)
}

#[test]
fn the_store_reads_what_the_replay_counts() {
    let sessions = routes::synthetic();
    let compare = |slots: usize, rows: usize| {
        let replay = Replay::new(&sessions, 1, rows, 100);
        // The rule of the engine, and every rule of the replay as it is.
        let engine: (Policy, Box<dyn Replacement>) = (Policy::Recent, Box::new(Recent::new(slots)));
        let plugged = POLICIES.map(|policy| { let rule = replacement(&policy, slots, &replay); (policy, rule) });
        for (policy, rule) in std::iter::once(engine).chain(plugged) {
            let expected = run(&replay, &sessions, &policy, slots);
            let mut store = Store::new(slots, rule);
            let (mut counted, mut other, mut waits, mut routed) = (0, 0, 0, 0);
            for load in &replay.loads {
                let uses = &replay.uses[load.uses.clone()];
                let reads = store.load(load, uses).reads.len() as u64;
                *if load.counted { &mut counted } else { &mut other } += reads;
                waits += u64::from(reads > 0);
                routed += uses.len() as u64;
            }
            store.check();
            assert!(expected.misses > 0);
            assert_eq!((counted, other), (expected.misses, expected.other_reads), "{policy:?}, {slots} slots, {rows} rows");
            let counters = store.residency.counters();
            assert_eq!((counters.read, counters.waits, counters.routed), (counted + other, waits, routed));
            assert_eq!(counters.read - counters.replaced, store.held().len() as u64);
        }
    };
    let compare = &compare;
    std::thread::scope(|scope| {
        for (slots, rows) in [(2400, 1), (2400, 4), (4000, 8)] {
            scope.spawn(move || compare(slots, rows));
        }
    });
}

#[test]
fn the_first_fill_takes_every_block_alike_and_leaves_first() {
    for slots in [256, 6614, 8866, KEYS] {
        let placed = first_fill(slots);
        let mut blocks = [0; BLOCKS];
        placed.iter().for_each(|one| blocks[one.key as usize / EXPERTS] += 1);
        assert!(blocks.iter().all(|count| (slots / BLOCKS..=slots.div_ceil(BLOCKS)).contains(count)), "{blocks:?}");
        assert_eq!(placed.iter().map(|one| one.key).collect::<HashSet<_>>().len(), slots);
    }
    let replay = Replay { uses: Vec::new(), loads: Vec::new() };
    // The optimum ranks by the uses of a replay, and here it has none.
    let rules = [Policy::Recent, Policy::Adaptive, Policy::Frequent(64.0), Policy::Switching(64.0)]
        .map(|policy| replacement(&policy, 400, &replay));
    for rule in rules.into_iter().chain([Box::new(Recent::new(400)) as Box<dyn Replacement>]) {
        let mut store = Store::new(400, rule);
        let placed = store.residency.fill(&[]);
        assert_eq!(placed, first_fill(400));
        assert_eq!(store.held().len(), 0, "a slot counts once its bytes are there");
        store.write(&placed);
        // Expert 0 of block 5 came with the fill, and the others did not.
        let (first, uses) = load(5, &[0, 200, 201]);
        let change = store.load(&first, &uses);
        assert_eq!((change.reads.len(), change.evicted.len()), (2, 2));
        let (second, uses) = load(6, &(100..200).collect::<Vec<_>>());
        assert_eq!(store.load(&second, &uses).evicted.len(), 100);
        let held = store.held();
        assert!([0, 200, 201].iter().all(|expert| held.contains(&(5 * EXPERTS as u32 + expert))));
    }
}

#[test]
fn a_smaller_store_goes_on_as_if_it_had_always_been_small() {
    let sessions = routes::synthetic();
    let replay = Replay::new(&sessions, 1, 2, 100);
    let mut store = Store::new(3000, Box::new(Recent::new(3000)));
    let mut small = Store::new(2400, Box::new(Recent::new(2400)));
    let half = replay.loads.len() / 2;
    let mut moved = 0;
    for (index, load) in replay.loads.iter().enumerate() {
        if index == half {
            for _ in 0..600 / 24 {
                moved += store.release(24).moves.len();
            }
            assert_eq!(store.held(), small.held());
        }
        let uses = &replay.uses[load.uses.clone()];
        let (reads, expected) = (store.load(load, uses).reads, small.load(load, uses).reads);
        assert!(reads.len() <= expected.len());
        if index >= half {
            assert_eq!(reads.iter().map(|one| one.key).collect::<Vec<_>>(), expected.iter().map(|one| one.key).collect::<Vec<_>>());
        }
    }
    assert!(moved > 0);
}

#[test]
fn a_store_that_shrank_and_grew_reads_what_one_of_its_size_reads() {
    let sessions = routes::synthetic();
    let replay = Replay::new(&sessions, 1, 2, 100);
    let mut store = Store::new(3000, Box::new(Recent::new(3000)));
    let mut constant = Store::new(3000, Box::new(Recent::new(3000)));
    let (shrink, grow) = (replay.loads.len() / 4, replay.loads.len() / 2);
    let mut same = 0;
    for (index, load) in replay.loads.iter().enumerate() {
        if index == shrink {
            store.release(600);
        }
        if index == grow {
            // In two steps, and neither count is that of a chunk.
            store.grow(50);
            store.grow(550);
        }
        let uses = &replay.uses[load.uses.clone()];
        let full = index >= grow && store.held().len() == 3000;
        let (change, expected) = (store.load(load, uses), constant.load(load, uses));
        if index >= grow && !full {
            assert!(change.evicted.len() <= change.reads.len());
            assert!(change.evicted.is_empty() || store.held().len() == 3000, "an expert left beside a free slot");
        }
        if full {
            // With every slot in use, both hold the 3,000 experts used last.
            let keys = |change: &Admission| change.reads.iter().map(|one| one.key).collect::<Vec<_>>();
            assert_eq!(keys(&change), keys(&expected));
            same += change.reads.len();
        }
    }
    assert!(same > 0, "the store filled up and missed again");
    assert_eq!(store.held(), constant.held());
}

#[test]
fn every_policy_gives_slots_back_and_takes_them_again() {
    let sessions = routes::synthetic();
    let replay = Replay::new(&sessions, 1, 8, 100);
    for policy in POLICIES {
        let mut store = Store::new(3000, replacement(&policy, 3000, &replay));
        for (index, load) in replay.loads.iter().enumerate() {
            if index % 100 == 99 && store.residency.slots() > 2400 {
                let before = store.held().len();
                let change = store.release(96);
                assert_eq!(store.held().len(), before - change.evicted.len());
            }
            store.load(load, &replay.uses[load.uses.clone()]);
        }
        assert!(store.residency.slots() <= 2400);
        store.grow(3000 - store.residency.slots());
        for load in &replay.loads {
            store.load(load, &replay.uses[load.uses.clone()]);
        }
        store.check();
        assert_eq!(store.held().len(), 3000, "{policy:?}");
    }
}

/// A prompt borrows the first slots. Then the ones before the last come back, those of the
/// window first or last, and no expert lies in a slot that is still away.
#[test]
fn borrowed_slots_come_back_in_parts() {
    let sessions = routes::synthetic();
    let replay = Replay::new(&sessions, 1, 8, 100);
    let guesses = 64..96;
    for policy in POLICIES {
        let mut store = Store::new(3000, replacement(&policy, 3000, &replay));
        let mut away = 0..0;
        for (index, load) in replay.loads.iter().enumerate() {
            let next = match index % 200 {
                20 => {
                    let change = store.residency.lend(640);
                    for one in &change.moves {
                        store.contents[one.to as usize] = store.contents[one.from as usize];
                    }
                    0..640
                }
                40 => 0..96,
                60 => guesses.clone(),
                80 => 0..0,
                _ => away.clone(),
            };
            if next != away {
                if next.end < 640 {
                    store.residency.take_back(next.clone());
                }
                away = next;
                assert_eq!(store.residency.lent(), away);
                away.clone().for_each(|slot| store.contents[slot] = None);
                store.check();
            }
            store.load(load, &replay.uses[load.uses.clone()]);
            assert!(away.clone().all(|slot| store.contents[slot].is_none()), "{policy:?}, load {index}");
            if index % 200 == 70 {
                // The store can shrink meanwhile.
                store.release(32);
                store.grow(32);
            }
        }
        store.check();
        assert!(store.held().len() <= 3000 - away.len());
    }
}

#[test]
fn only_the_experts_that_may_leave_make_room() {
    let mut store = Store::new(8, Box::new(Recent::new(8)));
    for (block, experts) in [(5, [0, 1, 2]), (2, [0, 1, 2])] {
        let (first, uses) = load(block, &experts);
        store.load(&first, &uses);
    }
    // Two slots are free. Block 3 may take those of the blocks before it too.
    let (own, uses) = load(3, &[4, 5, 6, 7]);
    let before = |key| key < (3 * EXPERTS) as u32;
    let change = store.residency.admit_among(&own, &uses, &before);
    let key = |block: usize, expert: usize| (block * EXPERTS + expert) as u32;
    assert_eq!((change.evicted.clone(), change.reads.len()), (vec![key(2, 0), key(2, 1)], 4));
    store.write(&change.reads);
    store.check();
    // One expert of block 2 is left, so the last of these three stays absent.
    let (own, uses) = load(3, &[4, 8, 9, 10]);
    let change = store.residency.admit_among(&own, &uses, &before);
    assert_eq!((change.evicted, change.reads.iter().map(|one| one.key).collect::<Vec<_>>()), (vec![key(2, 2)], vec![key(3, 8)]));
    store.write(&change.reads);
    store.check();
    assert_eq!(store.held(), [(5, 0), (5, 1), (5, 2), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8)].map(|(block, expert)| key(block, expert)).into());
}

#[test]
fn an_expert_whose_read_failed_is_read_again() {
    let mut store = Store::new(256, Box::new(Recent::new(256)));
    let (first, uses) = load(3, &[1, 2, 3]);
    let failed = store.residency.admit(&first, &uses);
    store.write(&failed.reads[..1]);
    assert_eq!(store.residency.slot(failed.reads[1].key), None);
    assert_eq!(store.load(&first, &uses).reads, failed.reads[1..]);
    // One that leaves before anybody reads it again gives its slot back.
    let (other, more) = load(4, &[9]);
    store.residency.admit(&other, &more);
    let (all, uses) = load(5, &(0..256).collect::<Vec<_>>());
    assert_eq!(store.load(&all, &uses).reads.len(), 256);
}

/// Memory that starts on a page.
struct Pages(Vec<u8>);

impl Pages {
    fn new(bytes: usize) -> Self {
        Self(vec![0xAA; bytes + PAGE])
    }

    fn start(&self) -> usize {
        self.0.as_ptr().align_offset(PAGE)
    }

    fn bytes(&self) -> &[u8] {
        &self.0[self.start()..]
    }

    fn pointer(&mut self) -> *mut u8 {
        let start = self.start();
        self.0[start..].as_mut_ptr()
    }
}

#[test]
fn a_read_brings_the_three_spans_of_each_expert() {
    let files = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    let keys = [0, 255, 3 * 256 + 17, 39 * 256, 39 * 256 + 255];
    let mut draws = routes::Draws(83);
    let mut stored = Vec::new();
    for &key in &keys {
        let expert: Vec<u8> = (0..EXPERT_BYTES).map(|_| draws.next() as u8).collect();
        let layer = &bound.trunk.layers[key as usize / EXPERTS].experts;
        let mut start = 0;
        for tensor in [layer.gate, layer.up, layer.down] {
            let bytes = tensor.bytes / qwen4::EXPERTS;
            let file = std::fs::OpenOptions::new().write(true).open(&directory.parts[tensor.part].path).unwrap();
            let span = &expert[start..start + bytes as usize];
            file.write_all_at(span, tensor.offset + u64::from(key) % qwen4::EXPERTS * bytes).unwrap();
            start += span.len();
        }
        stored.push(expert);
    }
    let mut room = Pages::new(keys.len() * STAGE_BYTES);
    for reading in [Reading::default(), Reading { threads: 0, ..Reading::default() }, Reading { threads: 3, piece: 100_000 }] {
        let experts = ExpertFiles::open(&directory, &bound.trunk, reading).unwrap();
        room.0.fill(0xAA);
        // SAFETY: the room has the bytes, and nothing else uses it.
        let times = unsafe { experts.read(&keys, room.pointer()) }.unwrap();
        assert_eq!(times.len(), keys.len());
        assert!(times.iter().all(|time| !time.is_zero()));
        for (index, (&key, expert)) in keys.iter().zip(&stored).enumerate() {
            let own = &room.bytes()[index * STAGE_BYTES..][..STAGE_BYTES];
            let [gate, up, down] = experts.place(key);
            let found = [&own[gate..][..557_056], &own[up..][..557_056], &own[down..][..589_824]].concat();
            assert!(found == *expert, "expert {key} with {reading:?}");
        }
    }
    // A file that ends inside an expert gives an error, and the threads go on.
    let experts = ExpertFiles::open(&directory, &bound.trunk, Reading::default()).unwrap();
    let last = bound.trunk.layers[39].experts.down;
    let path = &directory.parts[last.part].path;
    std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(last.offset + last.bytes - 1).unwrap();
    // SAFETY: as above.
    unsafe {
        assert!(experts.read(&keys[4..], room.pointer()).unwrap_err().to_string().contains("ends before"));
        experts.read(&keys[..4], room.pointer()).unwrap();
    }
}

#[test]
fn small_reads_go_on_while_somebody_holds_them_and_end_after() {
    let files = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&files.first()).unwrap();
    let experts = ExpertFiles::open(&directory, &qwen4::bind(&directory).unwrap().trunk, Reading::default()).unwrap();
    let awake = experts.keep_awake(std::time::Duration::from_micros(50)).unwrap();
    let sleep = |milliseconds| std::thread::sleep(std::time::Duration::from_millis(milliseconds));
    let wait_for = |reads: u64| {
        let start = std::time::Instant::now();
        while awake.reads() < reads {
            assert!(start.elapsed().as_secs() < 10, "{} reads", awake.reads());
            sleep(1);
        }
    };
    sleep(30);
    assert_eq!(awake.reads(), 0, "nobody holds it");
    let (first, second) = (awake.hold(), awake.hold());
    wait_for(50);
    drop(first);
    wait_for(awake.reads() + 50);
    drop(second);
    // They go on for a moment, and then they end.
    sleep(200);
    let after = awake.reads();
    sleep(50);
    assert_eq!(awake.reads(), after);
    let _held = awake.hold();
    wait_for(after + 50);
    // The thread ends while it is held.
    drop(awake);
}
