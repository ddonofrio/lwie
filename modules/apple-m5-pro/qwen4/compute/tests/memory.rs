use lwie_qwen4_metal::memory::{
    extent_bytes, key_value_bytes, Limits, Parts, Plan, ALL_EXPERTS, EXPERT_BYTES, FEWEST_SLOTS,
    SHORT_SAVING, SHORT_TOKENS,
};

/// The sizes behind the slot counts of issue #54.
const DESIGN: Parts = Parts {
    dense: 2_445_492_224,
    draft: 410_000_000,
    state: 169_672_704,
    ngram_cache: 208_683_008,
    head: 0,
    choice: 0,
    process: 500_000_000,
};

#[test]
fn the_design_figures_give_the_design_slots() {
    let plan = Plan::new(Limits::default(), DESIGN).unwrap();
    assert_eq!(plan.slots(0), 9034);
    assert_eq!(plan.slots(131_072), 8185);
    assert_eq!(plan.slots(u64::MAX), 8185);
}

#[test]
fn keys_and_values_grow_by_extents() {
    assert_eq!(extent_bytes(), 45_219_840);
    assert_eq!(key_value_bytes(0), Some(0));
    assert_eq!(key_value_bytes(1), Some(45_219_840));
    assert_eq!(key_value_bytes(4096), Some(45_219_840));
    assert_eq!(key_value_bytes(4097), Some(90_439_680));
    assert_eq!(key_value_bytes(131_072), Some(131_072 * 11_040));
    assert_eq!(key_value_bytes(u64::MAX), None);
}

#[test]
fn every_byte_has_one_owner() {
    let plan = Plan::new(Limits::default(), DESIGN).unwrap();
    let fixed: u64 =
        DESIGN.named().iter().map(|(_, bytes)| bytes).sum::<u64>() + plan.limits.image_reserve;
    for tokens in [0, 1, 5000, 131_072] {
        let used = fixed + key_value_bytes(tokens).unwrap() + plan.slots(tokens) * EXPERT_BYTES;
        let left = plan.limits.ceiling - used;
        assert!(
            left < EXPERT_BYTES,
            "{left} bytes are left at {tokens} tokens"
        );
    }
}

#[test]
fn a_store_never_holds_more_than_the_model() {
    let plan = Plan::new(
        Limits {
            ceiling: 1 << 40,
            ..Limits::default()
        },
        DESIGN,
    )
    .unwrap();
    assert_eq!(plan.slots(0), ALL_EXPERTS);
}

#[test]
fn the_image_room_becomes_experts_when_it_is_given_up() {
    let plan = Plan::new(
        Limits {
            image_reserve: 0,
            ..Limits::default()
        },
        DESIGN,
    )
    .unwrap();
    assert_eq!(plan.slots(0), 9034 + 529);
}

#[test]
fn a_plan_without_room_names_what_does_not_fit() {
    let error = |limits| Plan::new(limits, DESIGN).unwrap_err().to_string();
    let short = Limits {
        ceiling: 3_000_000_000,
        ..Limits::default()
    };
    assert!(
        error(short).contains("does not hold the fixed parts"),
        "{}",
        error(short)
    );
    for context in [1_500_000, u64::MAX] {
        let long = Limits {
            context,
            ..Limits::default()
        };
        assert!(
            error(long).contains(&format!("A context of {context} tokens")),
            "{}",
            error(long)
        );
    }
    // The fewest slots fit exactly, and one byte less does not.
    let exact =
        DESIGN.named().iter().map(|(_, bytes)| bytes).sum::<u64>() + FEWEST_SLOTS * EXPERT_BYTES;
    let limits = Limits {
        ceiling: exact,
        image_reserve: 0,
        context: 0,
        ..Limits::default()
    };
    assert_eq!(Plan::new(limits, DESIGN).unwrap().slots(0), FEWEST_SLOTS);
    assert!(Plan::new(
        Limits {
            ceiling: exact - 1,
            ..limits
        },
        DESIGN
    )
    .is_err());
}

#[test]
fn a_short_context_can_take_less() {
    const LESS: u64 = SHORT_SAVING;
    let all = Plan::new(Limits::default(), DESIGN).unwrap();
    let plan = Plan::new(
        Limits {
            short_saving: LESS,
            ..Limits::default()
        },
        DESIGN,
    )
    .unwrap();
    let used =
        |plan: &Plan, tokens| key_value_bytes(tokens).unwrap() + plan.slots(tokens) * EXPERT_BYTES;
    for tokens in [0, 1, 4096, SHORT_TOKENS] {
        let less = used(&all, tokens) - used(&plan, tokens);
        assert!(
            less.abs_diff(LESS) < EXPERT_BYTES,
            "{less} bytes less at {tokens} tokens"
        );
    }
    // The store keeps its slots until the process reaches the ceiling.
    for tokens in [20_000, 32_000, 44_000] {
        assert_eq!(plan.slots(tokens), plan.slots(SHORT_TOKENS));
    }
    for tokens in [52_000, 100_000, 131_072] {
        assert_eq!(plan.slots(tokens), all.slots(tokens));
    }
    assert!(Plan::new(
        Limits {
            short_saving: 15_000_000_000,
            ..Limits::default()
        },
        DESIGN
    )
    .is_err());
}

#[test]
fn a_store_can_be_kept_smaller() {
    let plan = Plan::new(
        Limits {
            most_slots: 9000,
            ..Limits::default()
        },
        DESIGN,
    )
    .unwrap();
    assert_eq!(plan.slots(0), 9000);
    assert_eq!(plan.slots(131_072), 8185);
}
