//! How the plan divides the memory between the experts and the texts.

use lwie_qwen4_metal::engine::Room;
use lwie_qwen4_metal::expert_store::CHUNK;
use lwie_qwen4_metal::memory::{
    key_value_bytes, Limits, Parts, Plan, CONTEXT, EXPERT_BYTES, FEWEST_SLOTS,
};

fn plan() -> Plan {
    Plan::new(Limits::default(), Parts::planned(2_463_085_056)).unwrap()
}

/// The store after a text asked for room. It shrinks as `Slots::release_chunk` does.
fn after(
    room: &Room,
    share: &mut lwie_qwen4_metal::engine::Share,
    tokens: u64,
    mut slots: usize,
) -> usize {
    let wanted = room.slots(share, tokens, slots).unwrap();
    while slots > wanted {
        slots -= if slots.is_multiple_of(CHUNK) {
            CHUNK
        } else {
            slots % CHUNK
        };
    }
    if slots + CHUNK <= wanted {
        slots = wanted;
    }
    share.take(tokens);
    slots
}

#[test]
fn a_text_that_grows_takes_memory_from_the_experts_and_keeps_within_the_plan() {
    let plan = plan();
    let room = Room::new(plan, 0);
    let mut share = room.share();
    let full = plan.slots(0) as usize;
    // Experts, keys and values never hold more than the plan gives them at any length.
    let shared =
        plan.slots(CONTEXT) * EXPERT_BYTES + key_value_bytes(CONTEXT).unwrap() + EXPERT_BYTES;
    let (mut slots, mut changes) = (full, 0);
    for tokens in (1..=CONTEXT).step_by(13).chain([CONTEXT]) {
        let next = after(&room, &mut share, tokens, slots);
        assert!(next <= slots, "the store grew at {tokens} tokens");
        assert!(next as u64 * EXPERT_BYTES + key_value_bytes(tokens).unwrap() <= shared);
        assert!(
            next <= plan.slots(tokens) as usize && next + CHUNK > plan.slots(tokens) as usize,
            "{next} slots at {tokens} tokens"
        );
        changes += usize::from(next != slots);
        slots = next;
    }
    // At most one change for each extent, and enough of them to reach the last size.
    assert!(
        changes <= 32 && changes * 2 * CHUNK >= full - slots,
        "{changes}"
    );
}

#[test]
fn a_new_text_gives_the_experts_their_memory_back() {
    let plan = plan();
    let room = Room::new(plan, 0);
    let mut long = room.share();
    let small = after(&room, &mut long, 100_000, plan.slots(0) as usize);
    // While the long text is there, a short one takes more.
    let mut short = room.share();
    let both = after(&room, &mut short, 10, small);
    assert!(
        both <= small && both + CHUNK > plan.slots(102_400 + 4096) as usize,
        "{both}"
    );
    // A text keeps its extents.
    assert_eq!(after(&room, &mut long, 5, both), both);
    drop(long);
    assert_eq!(
        after(&room, &mut short, 11, both),
        plan.slots(4096) as usize
    );
}

#[test]
fn texts_that_together_pass_the_context_are_refused() {
    let room = Room::new(plan(), 0);
    let (mut one, two) = (room.share(), room.share());
    one.take(CONTEXT - 4096);
    assert!(room.slots(&two, 4096, 5000).is_ok());
    assert!(room.slots(&two, 4097, 5000).is_err());
    assert!(room.slots(&one, CONTEXT, 5000).is_ok());
}

#[test]
fn copies_take_memory_from_the_experts_and_a_text_gives_its_own_back() {
    let plan = plan();
    let room = Room::new(plan, 0);
    let copy = 66_000_000;
    let full = plan.slots(0) as usize;
    let mut share = room.share();
    share.take(100_000);
    let copies: Vec<_> = (0..3).map(|_| room.aside(copy).unwrap()).collect();
    assert_eq!(
        room.slots(&share, 100_000, full).unwrap() as u64,
        plan.slots_beside(100_000, 3 * copy)
    );
    // A shorter text keeps the extents of its tokens only.
    share.give(5000);
    assert_eq!(
        room.slots(&share, 5000, 0).unwrap() as u64,
        plan.slots_beside(8192, 3 * copy)
    );
    share.give(9000);
    assert_eq!(
        room.slots(&share, 5000, 0).unwrap() as u64,
        plan.slots_beside(8192, 3 * copy)
    );
    drop(copies);
    assert_eq!(
        room.slots(&share, 5000, 0).unwrap() as u64,
        plan.slots(8192)
    );
}

/// The full context has to fit beside the copies, or a text could not grow to it.
#[test]
fn copies_that_leave_too_few_experts_are_refused() {
    let plan = plan();
    let room = Room::new(plan, 0);
    let spare = (plan.slots(CONTEXT) - FEWEST_SLOTS) * EXPERT_BYTES;
    let most = room.aside(spare).unwrap();
    assert!(room.aside(EXPERT_BYTES).is_none());
    drop(most);
    assert!(room.aside(EXPERT_BYTES).is_some());
}
