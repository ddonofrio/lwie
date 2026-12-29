//! What earlier replies used, and the store that a new process fills by it.

#[path = "fixtures/routing/mod.rs"]
mod routes;

use lwie_qwen4_metal::expert_store::{
    first_fill, Recent, ReplyUses, Residency, SavedUses, UsesFile,
};
use lwie_qwen4_metal::routing::store::{Load, Replay, Use};
use lwie_qwen4_metal::routing::{Session, BLOCKS, EXPERTS, KEYS};
use std::collections::HashSet;
use std::io::ErrorKind;

const MODEL: u64 = 0x1234_5678_9abc_def0;

/// A reply that uses each of these experts of block 0 in some of its tokens.
fn reply(tokens: usize, uses: &[(u32, u32)]) -> ReplyUses {
    let mut reply = ReplyUses::default();
    let uses: Vec<_> = uses.iter().map(|&(key, rows)| Use { key, rows }).collect();
    reply.add(
        &Load {
            uses: 0..uses.len(),
            session: 0,
            token: 0,
            rows: tokens,
            block: 0,
            counted: true,
            clock: 0,
        },
        &uses,
    );
    reply
}

fn saved(replies: &[ReplyUses]) -> SavedUses {
    let mut saved = SavedUses::new(MODEL);
    replies.iter().for_each(|reply| saved.add(reply));
    saved
}

#[test]
fn experts_rank_by_the_replies_that_use_them() {
    assert!(saved(&[]).best().is_empty());
    // Expert 7 is in every token of one reply. Expert 9 has fewer uses in all, but in two replies.
    let two = [
        reply(1000, &[(7, 1000), (3, 20), (4, 20)]),
        reply(1000, &[(9, 40)]),
        reply(1000, &[(9, 40)]),
    ];
    assert_eq!(saved(&two).best(), [9, 7, 3, 4]);
    // A reply of a few tokens says little, and one without tokens nothing.
    assert_eq!(
        saved(&[
            reply(4, &[(5, 4)]),
            reply(1000, &[(6, 10)]),
            ReplyUses::default()
        ])
        .best(),
        [6, 5]
    );
}

#[test]
fn later_replies_outweigh_old_ones() {
    let (old, new) = (reply(1000, &[(1, 1000)]), reply(1000, &[(2, 1000)]));
    let mut uses = saved(&vec![old; 200]);
    (0..15).for_each(|_| uses.add(&new));
    assert_eq!(uses.best(), [2, 1]);
}

#[test]
fn a_file_gives_back_what_it_got_and_a_damaged_one_is_an_error() {
    let folder = std::env::temp_dir().join(format!("lwie-uses-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("experts.uses");
    assert_eq!(
        SavedUses::read(&path, MODEL).unwrap_err().kind(),
        ErrorKind::NotFound
    );
    let uses = saved(&[reply(900, &[(7, 300), (KEYS as u32 - 1, 2)])]);
    saved(&[reply(10, &[(1, 1)])]).write(&path).unwrap();
    uses.write(&path).unwrap();
    assert_eq!(SavedUses::read(&path, MODEL).unwrap(), uses);
    assert_eq!(
        std::fs::read_dir(&folder).unwrap().count(),
        1,
        "no other file stays"
    );

    assert_eq!(
        SavedUses::read(&path, MODEL + 1).unwrap_err().kind(),
        ErrorKind::InvalidData,
        "of another model"
    );

    let good = std::fs::read(&path).unwrap();
    let mut changed = good.clone();
    changed[1000] ^= 1;
    for bad in [&good[..good.len() - 1], &changed, &[], &[0; 64]] {
        std::fs::write(&path, bad).unwrap();
        assert_eq!(
            SavedUses::read(&path, MODEL).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_thread_keeps_the_file_and_reports_a_failure_once() {
    let folder = std::env::temp_dir().join(format!("lwie-uses-kept-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("experts.uses");
    let replies: Vec<_> = (0..40)
        .map(|expert| reply(300, &[(expert, 300 - expert)]))
        .collect();
    // Two engines, one after the other. Dropping each one finishes its last write.
    for half in replies.chunks(20) {
        let mut file = UsesFile::open(path.clone(), MODEL).unwrap();
        half.iter().for_each(|reply| file.add(reply).unwrap());
    }
    assert_eq!(SavedUses::read(&path, MODEL).unwrap(), saved(&replies));
    let known = UsesFile::open(path.clone(), MODEL).unwrap();
    assert_eq!((known.start().experts, &known.start().refused), (40, &None));
    let other = UsesFile::open(path.clone(), MODEL + 1).unwrap();
    assert!(other.uses().best().is_empty() && other.start().experts == 0);
    assert!(other
        .start()
        .refused
        .as_ref()
        .unwrap()
        .contains("experts.uses"));
    drop((known, other));
    assert_eq!(
        SavedUses::read(&path, MODEL).unwrap(),
        saved(&replies),
        "an engine without a reply changes nothing"
    );

    let mut lost = UsesFile::open(folder.join("no folder/experts.uses"), MODEL).unwrap();
    assert_eq!(
        (lost.start().experts, &lost.start().refused),
        (0, &None),
        "no file is no fault"
    );
    let start = std::time::Instant::now();
    while lost.add(&replies[0]).is_ok() {
        assert!(start.elapsed().as_secs() < 10, "the failure never came");
        std::thread::yield_now();
    }
    (0..3).for_each(|_| lost.add(&replies[0]).unwrap());
    drop(lost);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_store_starts_with_the_best_experts_and_keeps_them_longest() {
    let best = [EXPERTS as u32 + 200, 5, 3 * EXPERTS as u32 + 255];
    let mut store = Residency::new(400, Box::new(Recent::new(400)));
    let placed = store.fill(&best);
    store.publish(&placed);
    let keys: HashSet<_> = placed.iter().map(|one| one.key).collect();
    assert_eq!(
        (
            keys.len(),
            placed
                .iter()
                .map(|one| one.slot)
                .collect::<HashSet<_>>()
                .len()
        ),
        (400, 400)
    );
    assert!(best.iter().all(|key| keys.contains(key)));
    // The rest comes from the first fill, whose expert 5 is one of the best.
    let first: HashSet<_> = first_fill(398).iter().map(|one| one.key).collect();
    assert_eq!(keys.iter().filter(|key| first.contains(key)).count(), 398);
    // Of 400 experts, 397 others leave before the best ones, and then the best one last.
    for (block, experts) in [(10, 0..200), (11, 0..197)] {
        let uses: Vec<_> = experts
            .clone()
            .map(|expert| Use {
                key: (block * EXPERTS + 50) as u32 + expert,
                rows: 1,
            })
            .collect();
        store.admit(
            &Load {
                uses: 0..uses.len(),
                session: 0,
                token: 0,
                rows: 1,
                block,
                counted: true,
                clock: 0,
            },
            &uses,
        );
    }
    assert!(best.iter().all(|&key| store.slot(key).is_some()));
    for left in [2, 1, 0] {
        let uses = [Use {
            key: (12 * EXPERTS + 100 + left) as u32,
            rows: 1,
        }];
        store.admit(
            &Load {
                uses: 0..1,
                session: 0,
                token: 0,
                rows: 1,
                block: 12,
                counted: true,
                clock: 0,
            },
            &uses,
        );
        assert_eq!(
            best.iter()
                .filter(|&&key| store.slot(key).is_some())
                .count(),
            left
        );
        assert_eq!(store.slot(best[0]).is_some(), left > 0);
    }
    // More of them than slots is no error, and the first ones win.
    let all: Vec<_> = (0..KEYS as u32).rev().collect();
    let placed = Residency::new(400, Box::new(Recent::new(400))).fill(&all);
    assert!(placed.iter().all(|one| one.key as usize >= KEYS - 400));
}

/// Loads of a session in passes of one token, none of them of a prompt.
fn run(store: &mut Residency, session: Session) -> u64 {
    let sessions = [Session {
        prompt: 0,
        ..session
    }];
    let replay = Replay::new(&sessions, 0, 1, 1);
    let before = store.counters().read;
    for load in &replay.loads {
        let reads = store.admit(load, &replay.uses[load.uses.clone()]).reads;
        store.publish(&reads);
    }
    store.counters().read - before
}

#[test]
fn a_store_counts_the_uses_of_a_reply_and_the_next_one_reads_less() {
    let slots = 6000;
    let start = |best: &[u32]| {
        let mut store = Residency::new(slots, Box::new(Recent::new(slots)));
        let placed = store.fill(best);
        store.publish(&placed);
        store
    };
    let mut store = start(&[]);
    let blind = run(&mut store, routes::synthetic().remove(1));
    let uses = store.take_uses();
    assert_eq!(uses.tokens(), 440);
    assert_eq!(store.take_uses(), ReplyUses::default());
    // Uses of a prompt that the caller does not count stay out.
    let load = Load {
        uses: 0..1,
        session: 0,
        token: 0,
        rows: 1,
        block: 0,
        counted: false,
        clock: 0,
    };
    store.admit(&load, &[Use { key: 1, rows: 1 }]);
    assert_eq!(store.take_uses(), ReplyUses::default());

    let best = saved(&[uses]).best();
    assert!(best.len() > BLOCKS);
    let read = run(&mut start(&best), routes::synthetic().remove(2));
    let blind_again = run(&mut start(&[]), routes::synthetic().remove(2));
    assert!(
        read < blind_again,
        "{read} against {blind_again}, and {blind} for the reply before"
    );
}
