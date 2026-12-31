//! Experts that are read ahead: which ones, and what becomes of their reads. The
//! device part is in `expert_step.rs` and `verify.rs`.

#[path = "fixtures/qwen4.rs"]
mod fixture;
#[path = "fixtures/routing/mod.rs"]
mod routes;

use lwie_qwen4_metal::expert_step::ahead::{count, next_block, same_block, Planner, ReadAhead, Source, Trace};
use lwie_qwen4_metal::expert_step::{Guess, Guesses};
use lwie_qwen4_metal::expert_store::{Ahead, Answer, ExpertFiles, Reading, Recent, Replacement, PAGE, STAGE_BYTES};
use lwie_qwen4_metal::gguf::{self, Directory};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::qwen4;
use lwie_qwen4_metal::routing::store::{ranking, run, Policy, Replay};
use lwie_qwen4_metal::routing::{Predictions, Session, BLOCKS, EXPERTS, PREDICTED};
use std::os::unix::fs::FileExt;
use std::sync::mpsc::{channel, Receiver};

/// Synthetic sessions whose predictions are half right.
fn predicted() -> Vec<Session> {
    let mut draws = routes::Draws(107);
    let mut sessions = routes::synthetic();
    for session in &mut sessions {
        let mut all = Predictions { experts: Vec::new(), scores: Vec::new() };
        for token in 0..session.tokens.len() {
            for block in 1..BLOCKS {
                let mut experts: Vec<u16> = session.chosen(token, block).iter().step_by(2).copied().collect();
                while experts.len() < PREDICTED {
                    let expert = draws.below(EXPERTS) as u16;
                    if !experts.contains(&expert) {
                        experts.push(expert);
                    }
                }
                all.experts.extend(experts);
                let mut score = 4.0;
                all.scores.extend((0..PREDICTED).map(|_| {
                    score -= draws.below(1000) as f32 / 1000.0;
                    score
                }));
            }
        }
        session.predictions = Some(all);
    }
    sessions
}

/// The guesses of a pass as the route of `block` writes them, for the next block only.
fn guesses(session: &Session, tokens: std::ops::Range<usize>, block: usize) -> Vec<Guess> {
    tokens.map(|token| {
        let next = (block + 1 < BLOCKS).then(|| session.predicted(token, block)).flatten().map(|(experts, scores)| {
            std::array::from_fn(|place| (u32::from(experts[place]), scores[place]))
        });
        Guess { same: None, last: 0.0, next }
    }).collect()
}

#[test]
fn the_rule_of_the_next_block_chooses_what_the_replay_chooses() {
    let sessions = predicted();
    for (rows, most) in [(1, 1), (4, 1), (4, 2), (8, 4)] {
        let replay = Replay::new(&sessions, 1, rows, 100);
        let mut store = Recent::new(3000);
        let mut planner = Planner::new(Some(ReadAhead { most, ..ReadAhead::new(Source::NextBlock) }));
        let mut trace = Trace::default();
        let (mut reads, mut right) = (0, 0);
        let mut guessed = Vec::new();
        for (index, load) in replay.loads.iter().enumerate() {
            let session = &sessions[load.session];
            let mut expected = Vec::new();
            if load.counted && load.block > 0 {
                expected = ranking(session, load).into_iter().map(|(key, _)| key).filter(|&key| !store.holds(key)).collect();
                expected.truncate(most);
            }
            assert_eq!(guessed, expected, "load {index}");
            let (mut missed, mut evicted) = (Vec::new(), Vec::new());
            store.load(index, load, &replay.uses[load.uses.clone()], &mut missed, &mut evicted);
            reads += guessed.len() as u64;
            right += guessed.iter().filter(|key| missed.contains(key)).count() as u64;
            guessed.clear();
            if load.counted {
                if load.block == 0 {
                    assert_eq!(planner.begin(&[], Some(0)), Guesses::Both);
                    trace.begin(&[], 0);
                }
                let rows = guesses(session, load.token..load.token + load.rows, load.block);
                trace.block(load.block, missed.iter().copied(), &rows, |key| !store.holds(key));
                guessed = planner.choose(load.block, &rows, |key| !store.holds(key));
            }
        }
        let depth = [1, 2, 4].iter().position(|&depth| depth == most).unwrap();
        let expected = run(&replay, &sessions, &Policy::Recent, 3000);
        let ahead = expected.ahead.unwrap()[depth];
        assert!(right > 0);
        assert_eq!((reads, right), (ahead.reads, ahead.right), "{rows} rows, {most} guesses");

        // The count over a trace does the same, but for guesses that a later pass uses.
        let passes = trace.passes().unwrap();
        let found = count(&passes, "next-block".parse::<ReadAhead>().map(|rule| ReadAhead { most, ..rule }).unwrap(), 4 * most);
        assert_eq!((found.missing, found.waits, found.refused), (expected.misses, expected.waits, 0));
        assert!(found.right >= right && found.read <= reads && found.waits_left <= ahead.waits, "{found:?} {ahead:?}");
    }
}

/// What an engine does without being told: two guesses for each block, while the passes at
/// the start of a reply miss experts.
#[test]
fn the_default_rule_ends_with_the_start_of_a_reply() {
    let rule = ReadAhead::START;
    assert_eq!(rule, "next-block:most=2:misses=4:first=256".parse().unwrap());
    assert!(rule.reaches(0) && rule.reaches(ReadAhead::START_TOKENS - 1) && !rule.reaches(ReadAhead::START_TOKENS));
    let mut planner = Planner::new(Some(rule));
    assert_eq!(planner.begin(&[], Some(0)), Guesses::Both);
    assert_eq!(planner.begin(&[], Some(ReadAhead::START_TOKENS)), Guesses::Off);
    // Without rooms, as after a prompt that lends none, it guesses nothing.
    assert_eq!(planner.begin(&[], None), Guesses::Off);
}

fn guess(same: Option<(u32, f32)>, next: &[(u32, f32)]) -> Guess {
    // The other places have experts of no weight.
    let next = (!next.is_empty()).then(|| std::array::from_fn(|place| next.get(place).copied().unwrap_or((200 + place as u32, -99.0))));
    Guess { same, last: 1.0, next }
}

#[test]
fn guesses_add_up_over_the_rows() {
    let rows = [guess(Some((7, 0.0)), &[]), guess(Some((9, 0.5)), &[]), guess(Some((7, 0.5)), &[]), guess(None, &[])];
    let found = same_block(2, &rows, |_| 1.0);
    let near = |found: f32, expected: f32| (found - expected).abs() < 1e-6;
    assert_eq!(found.iter().map(|one| one.0).collect::<Vec<_>>(), [519, 521]);
    assert!(near(found[0].1, (-1.0_f32).exp() + (-0.5_f32).exp()) && near(found[1].1, (-0.5_f32).exp()));
    // A row that is not likely counts less.
    assert_eq!(same_block(2, &rows, |row| [0.1, 1.0, 0.1, 1.0][row])[0].0, 521);

    let rows = [guess(None, &[(3, 2.0), (4, 2.0)]), guess(None, &[(4, 1.0), (5, 0.0)])];
    let found = next_block(2, &rows, |_| 1.0);
    assert_eq!(found[..3].iter().map(|one| one.0).collect::<Vec<_>>(), [772, 771, 773]);
    assert!(near(found[0].1, 0.5 + 1.0 / (1.0 + (-1.0_f32).exp())) && near(found[1].1, 0.5));
}

#[test]
fn a_rule_has_a_least_weight_a_threshold_and_agreement() {
    let rule = |text: &str| Planner::new(Some(text.parse().unwrap()));
    let rows = [guess(Some((7, 0.0)), &[(3, 2.0), (4, 1.0)])];
    let all = |_| true;

    let mut planner = rule("same-block:least=0.5");
    assert_eq!(planner.begin(&[1.0], Some(0)), Guesses::SameBlock);
    assert!(planner.choose(0, &rows, all).is_empty());
    let mut planner = rule("same-block:least=0.3");
    planner.begin(&[1.0], Some(0));
    assert_eq!(planner.choose(0, &rows, all), [7]);
    let mut planner = rule("same-block:least=0.3:likely");
    planner.begin(&[0.5], Some(0));
    assert!(planner.choose(0, &rows, all).is_empty());

    let mut planner = rule("next-block:most=2");
    planner.begin(&[1.0], Some(0));
    assert_eq!(planner.choose(0, &rows, |key| key != 256 + 3), [256 + 4, 256 + 202]);

    // What block 1 did not choose in one pass, and what block 0 expects of it in the next.
    let mut planner = rule("agreed");
    for expected in [&[][..], &[256 + 3]] {
        assert_eq!(planner.begin(&[1.0], Some(0)), Guesses::Both);
        assert_eq!(planner.choose(0, &rows, all), expected);
        assert!(planner.choose(1, &[guess(Some((3, 0.9)), &[(1, 1.0)])], all).is_empty());
        planner.end(1);
    }

    // The first pass always reads ahead. Then the recent misses decide.
    let mut planner = rule("next-block:misses=4");
    let mut active = Vec::new();
    for missed in [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40, 0] {
        active.push(planner.begin(&[1.0], Some(0)) != Guesses::Off);
        assert_eq!(planner.choose(0, &rows, all).is_empty(), !planner.active());
        planner.end(missed);
    }
    assert!(active[..11].iter().all(|on| *on) && !active[12] && !active[13] && active[14], "{active:?}");

    // A reply starts again as the first one, and has guesses up to its limit only.
    planner.restart();
    assert_eq!(planner.begin(&[1.0], None), Guesses::Off);
    assert_eq!(planner.begin(&[1.0], Some(1000)), Guesses::Both);
    let mut planner = rule("next-block:first=256");
    for (after, on) in [(0, true), (255, true), (256, false), (1000, false), (0, true)] {
        assert_eq!(planner.begin(&[1.0], Some(after)) != Guesses::Off, on, "{after}");
        assert_eq!(planner.choose(0, &rows, all).is_empty(), !on, "{after}");
        planner.end(5);
    }

    assert_eq!(Planner::new(None).begin(&[1.0], Some(0)), Guesses::Off);
    for wrong in ["", "next", "next-block:most=0", "same-block:least=-1", "same-block:least=x", "next-block:first=0", "next-block:first=x", "agreed:deep=1", "agreed:"] {
        assert!(wrong.parse::<ReadAhead>().is_err(), "{wrong}");
    }
}

#[test]
fn a_trace_gives_back_its_blocks_and_counts_rooms() {
    let mut trace = Trace::default();
    let rows = [guess(Some((7, 0.0)), &[(3, 2.0), (4, 1.0)]), guess(None, &[(4, 1.0), (3, 0.5)])];
    // The guess of a pass for its own block is right in the next one.
    for (pass, missing) in [&[][..], &[7], &[7, 9]].into_iter().enumerate() {
        trace.begin(&[1.0, 0.25], 4 * pass as u32);
        trace.block(0, missing.iter().copied(), &rows, |key| key != 256 + 4);
        trace.block(1, [256 + 3].into_iter(), &[guess(Some((8, 0.0)), &[])], |_| true);
    }
    let passes = trace.passes().unwrap();
    assert_eq!(passes.len(), 3);
    assert_eq!((passes[0].chances.as_slice(), passes[2].after), (&[1.0, 0.25][..], 8));
    let block = &passes[2].blocks[0];
    assert_eq!((block.block, &block.missing[..], &block.rows[..], &block.held[..]), (0, &[7, 9][..], &rows[..], &[2, 1][..]));
    assert_eq!(passes[2].blocks[1].rows[0].next, None);

    let found = count(&passes, ReadAhead::new(Source::SameBlock), 40);
    assert_eq!((found.passes, found.missing, found.waits, found.right, found.waits_left), (3, 6, 5, 2, 4));
    assert_eq!((found.read, found.refused), (4, 0), "block 0 guesses three times and block 1 once");
    // The guess of block 0 has the only room whenever block 1 asks for one.
    let found = count(&passes, ReadAhead::new(Source::SameBlock), 1);
    assert_eq!((found.read, found.refused, found.right), (3, 3, 2));
    let found = count(&passes, ReadAhead::new(Source::NextBlock), 8);
    assert_eq!((found.read, found.right, found.waits_left), (3, 3, 2));

    // From token 4 on there is none.
    let found = count(&passes, ReadAhead { first: Some(4), ..ReadAhead::new(Source::NextBlock) }, 8);
    assert_eq!((found.read, found.active), (1, 1));

    for wrong in [&trace.0[..trace.0.len() - 1], &trace.0[4..], &[u32::MAX, 0, 40, 0, 0, 0]] {
        assert!(Trace(wrong.to_vec()).passes().is_err());
    }
}

/// Memory for rooms that lives as long as a read needs it.
struct Memory(*mut u8, std::alloc::Layout);

// SAFETY: the memory belongs to this value, and the test reads it after its writers.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

impl Memory {
    fn new(rooms: usize) -> std::sync::Arc<Self> {
        let layout = std::alloc::Layout::from_size_align(rooms * STAGE_BYTES, PAGE).unwrap();
        // SAFETY: the size is not zero.
        std::sync::Arc::new(Self(unsafe { std::alloc::alloc_zeroed(layout) }, layout))
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: `new` made it with this layout.
        unsafe { std::alloc::dealloc(self.0, self.1) };
    }
}

struct Bench {
    files: ExpertFiles,
    ahead: Ahead,
    memory: std::sync::Arc<Memory>,
}

impl Bench {
    fn guess(&self, key: u32) {
        // SAFETY: the memory has every room, and only `ahead` uses them.
        unsafe { self.ahead.guess(&self.files, key, self.memory.0, Box::new(self.memory.clone())) };
    }

    fn ask(&self, key: u32) -> Option<Receiver<Option<usize>>> {
        let (tell, told) = channel();
        self.ahead.ask(&self.files, key, Box::new(move |room| tell.send(room).unwrap()) as Answer).is_ok().then_some(told)
    }

    /// Asks, checks the bytes in the room and leaves it.
    fn check(&self, key: u32, expert: &[u8]) -> bool {
        let Some(told) = self.ask(key) else { return false };
        let room = told.recv().unwrap().expect("the read did not fail");
        // SAFETY: the room is there and stays as it is until `leave`.
        let own = unsafe { std::slice::from_raw_parts(self.memory.0.add(room * STAGE_BYTES), STAGE_BYTES) };
        let [gate, up, down] = self.files.place(key);
        assert!([&own[gate..][..557_056], &own[up..][..557_056], &own[down..][..589_824]].concat() == expert, "expert {key}");
        self.ahead.leave(key);
        true
    }

    /// Waits until the reads have ended, without asking for one.
    fn rest(&self, bytes: u64) {
        while self.ahead.counters().bytes < bytes {
            std::thread::yield_now();
        }
    }
}

/// Writes the experts into the model, and returns their bytes.
fn write(directory: &Directory, keys: &[u32]) -> Vec<Vec<u8>> {
    let trunk = qwen4::bind(directory).unwrap().trunk;
    let mut draws = routes::Draws(83);
    keys.iter().map(|&key| {
        let expert: Vec<u8> = (0..EXPERT_BYTES / 8).flat_map(|_| draws.next().to_le_bytes()).collect();
        let layer = &trunk.layers[key as usize / EXPERTS].experts;
        let mut start = 0;
        for tensor in [layer.gate, layer.up, layer.down] {
            let bytes = tensor.bytes / qwen4::EXPERTS;
            let file = std::fs::OpenOptions::new().write(true).open(&directory.parts[tensor.part].path).unwrap();
            file.write_all_at(&expert[start..start + bytes as usize], tensor.offset + u64::from(key) % qwen4::EXPERTS * bytes).unwrap();
            start += bytes as usize;
        }
        expert
    }).collect()
}

#[test]
fn a_guess_waits_in_its_room_until_its_block_asks() {
    let model = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&model.first()).unwrap();
    let trunk = qwen4::bind(&directory).unwrap().trunk;
    let block = |block: u32, expert: u32| block * EXPERTS as u32 + expert;
    let keys = [block(1, 5), block(1, 6), block(2, 0), block(39, 255)];
    let stored = write(&directory, &keys);
    let bench = |rooms: usize, threads: usize| Bench {
        files: ExpertFiles::open(&directory, &trunk, Reading { threads, ..Reading::default() }).unwrap(),
        ahead: Ahead::new(rooms),
        memory: Memory::new(rooms.max(1)),
    };

    // At once, and after the read, whichever comes first.
    let own = bench(4, 3);
    for _ in 0..20 {
        keys.iter().for_each(|&key| own.guess(key));
        for (&key, expert) in keys.iter().zip(&stored) {
            assert!(own.check(key, expert));
            assert!(!own.check(key, expert), "the room is free again");
        }
    }
    let counters = own.ahead.counters();
    assert_eq!((counters.started, counters.used, counters.refused, counters.bytes), (80, 80, 0, 80 * EXPERT_BYTES));

    // A room keeps its guess until its block has passed, and serves it even later.
    let own = bench(2, 3);
    own.guess(keys[0]);
    own.guess(keys[1]);
    own.guess(keys[1]);
    own.guess(keys[2]);
    own.rest(2 * EXPERT_BYTES);
    assert_eq!(own.ahead.counters().refused, 1);
    own.ahead.pass(&own.files, 0);
    own.guess(keys[2]);
    assert_eq!((own.ahead.counters().refused, own.ahead.counters().started), (2, 2));
    own.ahead.pass(&own.files, 1);
    own.guess(keys[2]);
    assert!(!own.ahead.has(keys[0]) && own.check(keys[2], &stored[2]) && own.check(keys[1], &stored[1]));

    // A block that was lost takes its question back, and the guess stays good.
    // A needed read passes a closed gate, so the end of another read holds the only thread.
    let own = bench(1, 1);
    let ((holds, held), (release, released)) = (channel(), channel::<()>());
    let other = Memory::new(1);
    let ended = Box::new(move |_: std::io::Result<()>| {
        holds.send(()).unwrap();
        released.recv().unwrap();
    });
    // SAFETY: `other` has one room, and only this read uses it.
    unsafe { own.files.guess(keys[0], other.0, Box::new(other.clone()), ended) }.unwrap();
    held.recv().unwrap();
    own.guess(keys[3]);
    let told = own.ask(keys[3]).unwrap();
    own.ahead.leave(keys[3]);
    release.send(()).unwrap();
    own.rest(EXPERT_BYTES);
    assert!(told.recv().is_err(), "no answer comes after `leave`");
    assert_eq!(own.ahead.counters().late, 1);
    assert!(own.check(keys[3], &stored[3]));

    // A guess whose block has passed stops, and its room serves another.
    let gate = own.files.gate().close();
    own.guess(keys[0]);
    own.ahead.pass(&own.files, 1);
    assert!(!own.ahead.has(keys[0]));
    own.guess(keys[2]);
    drop(gate);
    assert!(own.check(keys[2], &stored[2]));
    assert_eq!(own.ahead.counters().bytes, 2 * EXPERT_BYTES);

    // The end of the rooms drops what is still to be read, and waits for what is being read.
    let mut own = bench(4, 3);
    for _ in 0..20 {
        let gate = own.files.gate().close();
        own.guess(keys[0]);
        assert!(own.ahead.end(&own.files, false), "no piece had begun");
        assert!(!own.ahead.has(keys[0]));
        drop(gate);
        keys.iter().for_each(|&key| own.guess(key));
        assert!(own.ahead.end(&own.files, true) && own.ahead.end(&own.files, false));
        let started = own.ahead.counters().started;
        // SAFETY: every read has ended.
        unsafe {
            own.ahead.resize(0);
            // Whoever has the memory now writes to it alone.
            std::slice::from_raw_parts_mut(own.memory.0, 4 * STAGE_BYTES).fill(7);
            assert!(std::slice::from_raw_parts(own.memory.0, 4 * STAGE_BYTES).iter().all(|&byte| byte == 7));
        }
        own.guess(keys[0]);
        assert!(!own.ahead.has(keys[0]) && own.ahead.counters().started == started);
        // SAFETY: there was no room.
        unsafe { own.ahead.resize(4) };
        own.guess(keys[1]);
        assert!(own.check(keys[1], &stored[1]));
    }

    // Without rooms or threads nothing is read ahead.
    let own = bench(0, 3);
    own.guess(keys[0]);
    assert!(own.ask(keys[0]).is_none());
    let own = bench(1, 0);
    own.guess(keys[0]);
    assert!(own.ask(keys[0]).is_none());

    // A read that fails is no answer but the end of the wait.
    let own = bench(2, 3);
    let gate = own.files.gate().close();
    std::fs::OpenOptions::new().write(true).open(model.first()).unwrap().set_len(0).unwrap();
    own.guess(keys[0]);
    own.guess(keys[2]);
    let told = own.ask(keys[0]).unwrap();
    drop(gate);
    assert_eq!(told.recv().unwrap(), None);
    while own.ahead.has(keys[0]) || own.ahead.has(keys[2]) {
        std::thread::yield_now();
    }
    // Reads may be on their way when everything goes.
    let own = bench(2, 3);
    own.guess(keys[0]);
    drop(own);
}
