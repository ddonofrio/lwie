use super::*;
use crate::{
    agreement::Accepted,
    native_model::mtp::{prefill_with_head_as, PrefillHead},
    speculate::LaneDraft,
};
use std::{cell::RefCell, env, fs, fs::File, io::BufReader, path::PathBuf};

struct Guard {
    lane: usize,
    position: usize,
    original: [Vec<u8>; 2],
}

#[derive(Debug, PartialEq, Eq)]
struct TailState {
    lane: usize,
    origin: usize,
    position: usize,
    depth: usize,
    anchor_reused: bool,
    state: [Vec<u8>; 3],
}

#[derive(Default)]
struct Trace {
    candidate: bool,
    route: Option<PairedCatchUp>,
    scripted: bool,
    step: usize,
    eligible: usize,
    batched: usize,
    fallback: usize,
    one_lane: usize,
    lookup: usize,
    idle: usize,
    mixed: usize,
    unequal_origins: usize,
    guards: Vec<Guard>,
    states: Vec<(Vec<TailState>, Vec<(usize, Vec<u32>)>)>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(super) fn allows_batch(route: PairedCatchUp) -> bool {
    TRACE.with(|trace| {
        trace
            .borrow()
            .as_ref()
            .is_none_or(|t| t.route != Some(route) || t.candidate)
    })
}

pub(super) fn plan(
    live: &[usize],
    lanes: &[LaneDraft],
    lookup: &mut [bool],
    guesses: &[Vec<u32>],
    mut plan: Vec<usize>,
    output: &[Vec<u32>],
    max: &[usize],
) -> Vec<usize> {
    TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        let Some(t) = trace.as_mut() else {
            return;
        };
        t.step += 1;
        if !t.scripted || live.len() != 2 {
            return;
        }
        if t.step == 4 {
            plan.fill(0);
        } else if t.step > 4 && t.lookup < 2 {
            if let Some(i) = live.iter().enumerate().position(|(i, &s)| {
                !guesses[s].is_empty()
                    && lanes[i].context + 2 < 1_024
                    && max[s] - output[s].len() >= 2
            }) {
                lookup[live[i]] = true;
                plan[i] = 1;
            }
        }
    });
    plan
}

pub(super) fn verdicts(live: &[usize], plan: &[usize], lookup: &[bool], verdicts: &[Accepted]) {
    TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        let Some(t) = trace.as_mut() else {
            return;
        };
        t.lookup += live
            .iter()
            .zip(plan)
            .filter(|&(&s, &n)| lookup[s] && n > 0)
            .count();
        t.idle += usize::from(live.len() == 2 && plan == [0, 0]);
        t.mixed += usize::from(matches!((plan, verdicts), ([a,b], [x,y])
            if *a > 0 && *b > 0 && (x.keep == a + 1) != (y.keep == b + 1)));
    });
}

pub(super) fn before(
    head: &mut Head,
    tails: &[HeadTail<'_>],
    route: Option<PairedCatchUp>,
) -> io::Result<()> {
    TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        let Some(t) = trace.as_mut() else {
            return Ok(());
        };
        assert!(t.guards.is_empty());
        let eligible = paired_catch_up(2, tails) == t.route;
        t.eligible += usize::from(eligible);
        t.batched += usize::from(route == t.route);
        t.fallback += usize::from(!eligible);
        t.one_lane += usize::from(tails.len() == 1);
        if let [a, b] = tails {
            t.unequal_origins += usize::from(
                eligible && head.joint_cache_origin(a.lane) != head.joint_cache_origin(b.lane),
            );
        }
        let selected = head.selected();
        for tail in tails {
            head.select(tail.lane)?;
            // Beyond any write by this or the immediately preceding short draft.
            let position = tail.start + tail.kept.len() + tail.depth + crate::speculate::MAX_WIDTH;
            let original = head.catch_up_test_guard_slot(position, Some(0x71 + tail.lane as u8))?;
            t.guards.push(Guard {
                lane: tail.lane,
                position,
                original,
            });
        }
        head.select(selected)
    })
}

pub(super) fn after(
    head: &mut Head,
    tails: &[HeadTail<'_>],
    drafts: &[(usize, Vec<u32>)],
) -> io::Result<()> {
    TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        let Some(t) = trace.as_mut() else {
            return Ok(());
        };
        let selected = head.selected();
        let mut states = Vec::new();
        for (tail, guard) in tails.iter().zip(t.guards.drain(..)) {
            assert_eq!(tail.lane, guard.lane);
            head.select(tail.lane)?;
            assert_eq!(
                head.catch_up_test_guard_slot(guard.position, None)?,
                guard.original
            );
            let position = tail.start + tail.kept.len();
            states.push(TailState {
                lane: tail.lane,
                origin: head.joint_cache_origin(tail.lane).unwrap(),
                position,
                depth: tail.depth,
                anchor_reused: tail.reuse_anchor,
                state: head.joint_anchor_test_state(position + tail.depth)?,
            });
        }
        t.states.push((states, drafts.to_vec()));
        head.select(selected)
    })
}

fn held_ids(name: &str, count: usize) -> Vec<u32> {
    let prompts = PathBuf::from(env::var_os("LWIE_TEST_SUITE50K_PROMPTS").unwrap());
    let raw = fs::read_to_string(prompts.join(name)).unwrap();
    let ids: Vec<_> = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|word| word.trim().parse::<u32>().unwrap())
        .collect();
    ids[ids.len() - count..].to_vec()
}

#[test]
#[ignore = "uses the real OmniCoder and matching MTP head under exclusive access"]
fn paired_catch_up_preserves_committed_cache_and_successors() {
    check_catch_up(PairedCatchUp::OneRow);
}

#[test]
#[ignore = "uses the real OmniCoder and matching MTP head under exclusive access"]
fn paired_catch_up_four_preserves_committed_cache_and_successors() {
    check_catch_up(PairedCatchUp::TwoRows);
}

fn check_catch_up(route: PairedCatchUp) {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
    let size = file.metadata().unwrap().len();
    let mut model = NativeModel::load_sequences(BufReader::new(file), size, 1_024, 2).unwrap();
    model.enable_speculation().unwrap();
    // The passes of this check have to keep the bits of plain steps.
    model.set_matrix_products(false).unwrap();
    let mut head = Head::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap()).unwrap();
    head.set_variants(&[crate::mtp::DraftVocab::Context(16384)])
        .unwrap();
    let prompts = [
        held_ids("code-a--license.ids.json", 512),
        held_ids("prose-b--summary.ids.json", 544),
    ];
    let pair = [&prompts[0][..], &prompts[1][..]];
    let limits = [41, 33];
    let mut totals = [0; 7];
    let mut expected = 0;
    let longer = held_ids("code-a--license.ids.json", 544);
    let same_suffix = [&prompts[0][..], &longer[..]];
    let base_cases = [
        (pair, PrefillHead::Feed, false, false, true),
        (pair, PrefillHead::Empty, true, false, true),
        (pair, PrefillHead::Feed, false, true, true),
        (pair, PrefillHead::Empty, true, true, true),
        (pair, PrefillHead::Feed, false, false, false),
    ];
    let four_row_cases = [
        (pair, PrefillHead::Empty, false, false, true),
        (same_suffix, PrefillHead::Empty, false, false, true),
    ];
    let extra: &[_] = if route == PairedCatchUp::TwoRows {
        &four_row_cases
    } else {
        &[]
    };
    for (pair, prefill, scripted, deferred, blocked) in
        base_cases.into_iter().chain(extra.iter().copied())
    {
        model.set_fp16_prefill(blocked).unwrap();
        let mut run = |candidate| {
            let start = Instant::now();
            let mut firsts = [0; 2];
            let mut times = [(Duration::ZERO, start); 2];
            for lane in 0..2 {
                model.select(lane).unwrap();
                model.reset().unwrap();
                head.select(lane).unwrap();
                firsts[lane] =
                    prefill_with_head_as(&mut model, &mut head, pair[lane], prefill).unwrap();
                times[lane] = (start.elapsed(), Instant::now());
            }
            TRACE.with(|t| {
                assert!(t
                    .borrow_mut()
                    .replace(Trace {
                        scripted,
                        candidate,
                        route: Some(route),
                        ..Trace::default()
                    })
                    .is_none())
            });
            let mut journal = None;
            let handles = model.handles.len();
            let head_bytes = head.resident_bytes();
            let output = speculate_from_inner(
                &mut model,
                &pair,
                &firsts,
                &times,
                &limits,
                u32::MAX,
                Some(&mut head),
                deferred,
                &mut journal,
            )
            .unwrap();
            model.drain_journal(&mut journal).unwrap();
            assert_eq!(model.handles.len(), handles);
            assert_eq!(head.resident_bytes(), head_bytes);
            let state = trunk_state(&mut model);
            let trace = TRACE.with(|t| t.borrow_mut().take().unwrap());
            (output, trace, state)
        };
        let (control, baseline, control_state) = run(false);
        let (trial, rows, trial_state) = run(true);
        assert!(
            control_state == trial_state,
            "persistent trunk state diverged on reset/reuse"
        );
        assert_eq!(baseline.eligible, rows.eligible);
        assert_eq!(baseline.batched, 0);
        expected += rows.eligible;
        assert_eq!(baseline.states.len(), rows.states.len());
        for (i, ((a, aa), (b, bb))) in baseline.states.iter().zip(&rows.states).enumerate() {
            assert_eq!(aa, bb, "draft IDs at tail {i}");
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                assert!(
                    a == b,
                    "slot/pending divergence at tail {i}, lane {}, positions {} {}",
                    a.lane,
                    a.position,
                    b.position
                );
            }
        }
        assert_eq!(control.head, trial.head);
        assert_eq!(control.lookup, trial.lookup);
        assert_eq!(control.rows, trial.rows);
        assert_eq!(control.drafted, trial.drafted);
        assert_eq!(control.vocab, trial.vocab);
        for lane in 0..2 {
            assert_eq!(
                control.joint.sequences[lane].output,
                trial.joint.sequences[lane].output
            );
            assert_eq!(trial.joint.sequences[lane].output.len(), limits[lane]);
        }
        println!("PAIRED_CATCH_UP route={route:?} prefill={prefill:?} deferred={deferred} blocked={blocked} eligible={} batched={} fallback={} solo={} lookup={} idle={} mixed={} unequal_origins={} tails={}",
            rows.eligible, rows.batched, rows.fallback, rows.one_lane, rows.lookup, rows.idle,
            rows.mixed, rows.unequal_origins, rows.states.len());
        for (total, count) in totals.iter_mut().zip([
            rows.batched,
            rows.fallback,
            rows.one_lane,
            rows.lookup,
            rows.idle,
            rows.mixed,
            rows.unequal_origins,
        ]) {
            *total += count;
        }
    }
    assert!(
        totals[1..].iter().all(|&count| count > 0),
        "unreached controls: {totals:?}"
    );
    assert!(
        totals[0] >= 2,
        "the native path did not batch eligible catch-up rows: {totals:?}"
    );
    assert_eq!(totals[0], expected);
}

// The verifier may leave dead tentative slots. Compare only the cache that
// subsequent production reads, plus each sequence's complete recurrent state.
fn trunk_state(model: &mut NativeModel) -> Vec<Vec<u8>> {
    use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};
    let mut state = Vec::new();
    for lane in 0..2 {
        let used = model.position_of(lane).unwrap() * KV_SLOT_BYTES;
        let layers = *model.bindings.workspace.persistent_of(lane).unwrap();
        for layer in layers {
            match layer {
                Persistent::Attention { key, value } => {
                    for range in [key, value] {
                        state.push(
                            buffer_bytes(&mut model.buffers, range.start, used)
                                .unwrap()
                                .to_vec(),
                        );
                    }
                }
                Persistent::Recurrent {
                    history,
                    state: recurrent,
                } => {
                    for range in [history, recurrent] {
                        state.push(
                            buffer_bytes(&mut model.buffers, range.start, range.byte_len)
                                .unwrap()
                                .to_vec(),
                        );
                    }
                }
            }
        }
    }
    state
}

#[test]
fn paired_catch_up_requires_equal_proved_tails() {
    use PairedCatchUp::{OneRow, TwoRows};
    let both = &[11, 12];
    let mut tails = [0, 1].map(|lane| HeadTail {
        lane,
        start: 17 + lane,
        column: lane * 2,
        kept: both,
        anchor: 13,
        depth: 0,
        reuse_anchor: true,
    });
    assert_eq!(paired_catch_up(2, &tails), Some(OneRow));
    assert_eq!(paired_catch_up(3, &tails), None);
    assert_eq!(paired_catch_up(2, &tails[..1]), None);
    tails[1].reuse_anchor = false;
    assert_eq!(paired_catch_up(2, &tails), None);
    tails[1].reuse_anchor = true;
    tails[1].lane = 0;
    assert_eq!(paired_catch_up(2, &tails), None);
    tails[1].lane = 1;
    tails[1].kept = &[11, 12, 14];
    assert_eq!(paired_catch_up(2, &tails), None);
    tails[0].kept = &[11, 12, 14];
    assert_eq!(paired_catch_up(2, &tails), Some(TwoRows));
    tails[0].reuse_anchor = false;
    assert_eq!(paired_catch_up(2, &tails), None);
    for tail in &mut tails {
        tail.kept = &[11, 12, 14, 15];
        tail.reuse_anchor = true;
    }
    assert_eq!(paired_catch_up(2, &tails), None);
}
