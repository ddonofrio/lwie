use super::*;
use crate::native_model::mtp::{anchor_audit, prefill_with_head_as, PrefillHead};
use std::{env, fs, fs::File, io::BufReader, path::PathBuf};

fn held_ids(name: &str, count: usize) -> Vec<u32> {
    let root = PathBuf::from(env::var_os("LWIE_TEST_SUITE50K_PROMPTS").unwrap());
    let raw = fs::read_to_string(root.join(name)).unwrap();
    let ids: Vec<_> = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|word| word.trim().parse::<u32>().unwrap())
        .collect();
    ids[ids.len() - count..].to_vec()
}

fn head_state(head: &mut Head, rows: &[anchor_audit::Row]) -> Vec<[Vec<u8>; 3]> {
    [0, 1]
        .into_iter()
        .map(|lane| {
            head.select(lane).unwrap();
            let last = rows.iter().rev().find(|row| row.lane == lane).unwrap();
            head.joint_anchor_test_state(last.start + last.kept)
                .unwrap()
        })
        .collect()
}

#[test]
#[ignore = "uses the real OmniCoder and matching MTP head under exclusive access"]
fn completed_anchor_reuse_preserves_the_paired_successor() {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
    let size = file.metadata().unwrap().len();
    let mut model = NativeModel::load_sequences(BufReader::new(file), size, 1_024, 2).unwrap();
    model.enable_speculation().unwrap();
    // The passes of this check have to keep the bits of plain steps.
    model.set_matrix_products(false).unwrap();
    model.set_fp16_prefill(true).unwrap();
    let mut head = Head::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap()).unwrap();
    head.set_variants(&[crate::mtp::DraftVocab::Context(16384)])
        .unwrap();
    let prompts = [
        held_ids("code-a--license.ids.json", 512),
        held_ids("prose-b--summary.ids.json", 544),
    ];
    let pair = [&prompts[0][..], &prompts[1][..]];
    let limits = [41, 33];
    for prefill in [PrefillHead::Feed, PrefillHead::Empty] {
        let mut run = |force| {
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
            anchor_audit::start(force);
            let out = speculate_from(
                &mut model,
                &pair,
                &firsts,
                &times,
                &limits,
                u32::MAX,
                Some(&mut head),
            )
            .unwrap();
            let rows = anchor_audit::finish();
            let state = head_state(&mut head, &rows);
            (out, rows, state)
        };
        let (control, baseline, control_state) = run(true);
        let (trial, rows, trial_state) = run(false);
        let reused = [0, 1].map(|lane| {
            rows.iter()
                .filter(|row| row.lane == lane && row.reused)
                .count()
        });
        assert_eq!(baseline.len(), rows.len());
        assert!(baseline.iter().all(|row| !row.reused));
        assert!(baseline
            .iter()
            .zip(&rows)
            .all(|(a, b)| (a.lane, a.start, a.kept) == (b.lane, b.start, b.kept)));
        assert_eq!(control.head, trial.head);
        assert_eq!(control.lookup, trial.lookup);
        assert_eq!(control.rows, trial.rows);
        assert_eq!(control.drafted, trial.drafted);
        assert_eq!(control.vocab, trial.vocab);
        assert_eq!(
            control.joint.sequences[0].output,
            trial.joint.sequences[0].output
        );
        assert_eq!(
            control.joint.sequences[1].output,
            trial.joint.sequences[1].output
        );
        assert!(
            control_state == trial_state,
            "real successor changed cache or pending state"
        );
        println!(
            "PAIRED_ANCHOR prefill={prefill:?} reused={reused:?} rows={}",
            rows.len()
        );
        assert!(
            reused.iter().all(|&count| count > 0),
            "real paired successor recomputed both head anchors"
        );
    }
}

#[test]
fn a_head_anchor_is_single_lane_confirmed_and_at_the_same_cache_slot() {
    let tag = HeadAnchor {
        lane: 0,
        origin: 29,
        position: 37,
        token: 42,
    };
    assert!(tag.confirmed(0, false, Some(38), 1, &[42]));
    assert!(tag.confirmed(0, false, Some(40), 3, &[42, 17, 81]));
    assert!(!tag.confirmed(0, true, Some(38), 1, &[42]));
    assert!(!tag.confirmed(1, false, Some(38), 1, &[42]));
    assert!(!tag.confirmed(0, false, Some(37), 0, &[42]));
    assert!(!tag.confirmed(0, false, Some(39), 1, &[42]));
    assert!(!tag.confirmed(0, false, Some(38), 1, &[12]));
    assert!(tag.matches(0, Some(29), 37, &[42, 17, 81]));
    assert!(!tag.matches(1, Some(29), 37, &[42]));
    assert!(!tag.matches(0, Some(28), 37, &[42]));
    assert!(!tag.matches(0, Some(29), 36, &[42]));
    assert!(!tag.matches(0, Some(29), 37, &[]));
    assert!(!tag.matches(0, Some(29), 37, &[12, 42]));
}

#[test]
fn a_head_anchor_adds_no_bytes_to_each_heap_tail() {
    use std::mem::size_of;
    type OriginalTail<'a> = (usize, usize, usize, &'a [u32], u32, usize);
    let before = size_of::<OriginalTail<'_>>();
    let after = size_of::<HeadTail<'_>>();
    let storage = size_of::<[Option<HeadAnchor>; MAX_WIDTH]>();
    assert_eq!(before, after);
    assert!(storage <= 32 * MAX_WIDTH);
    println!("PAIRED_ANCHOR_SIZE before={before} after={after} slots={MAX_WIDTH} table={storage}");
}
