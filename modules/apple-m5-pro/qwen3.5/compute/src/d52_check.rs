use super::*;
use crate::{
    attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent, qwen35::ends_generation,
};
use std::{
    env,
    fs::{self, File},
    io::BufReader,
};

fn held_ids(name: &str) -> Vec<u32> {
    let root = std::path::PathBuf::from(env::var_os("LWIE_TEST_SUITE50K_PROMPTS").unwrap());
    let raw = fs::read_to_string(root.join(name)).unwrap();
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|part| part.trim().parse().unwrap())
        .collect()
}

fn exact_owned(model: &mut NativeModel, start: [usize; 2]) -> io::Result<Vec<Vec<u8>>> {
    let mut result = Vec::new();
    for (s, first) in start.into_iter().enumerate() {
        let position = model.position_of(s).unwrap();
        let layers = *model.bindings.workspace.persistent_of(s).unwrap();
        for layer in layers {
            match layer {
                Persistent::Attention { key, value } => {
                    for r in [key, value] {
                        let ptr = Slice {
                            byte_offset: r.start.byte_offset + first * KV_SLOT_BYTES,
                            ..r.start
                        };
                        result.push(
                            buffer_bytes(
                                &mut model.buffers,
                                ptr,
                                (position - first) * KV_SLOT_BYTES,
                            )?
                            .to_vec(),
                        );
                    }
                }
                Persistent::Recurrent { history, state } => {
                    for r in [history, state] {
                        result
                            .push(buffer_bytes(&mut model.buffers, r.start, r.byte_len)?.to_vec());
                    }
                }
            }
        }
    }
    Ok(result)
}

fn finite(
    model: &mut NativeModel,
    head: Option<&mut Head>,
    prompt: &[&[u32]; 2],
    limits: [usize; 2],
    eos: u32,
    defer: bool,
) -> io::Result<SpeculativeJoint> {
    let mut head = head;
    let begin = Instant::now();
    let mut first = [0; 2];
    let mut at = [(Duration::ZERO, begin); 2];
    for s in 0..2 {
        model.select(s)?;
        model.reset()?;
        first[s] = if let Some(h) = head.as_deref_mut() {
            h.select(s)?;
            super::super::mtp::prefill_with_head_as(
                model,
                h,
                prompt[s],
                super::super::mtp::PrefillHead::Auto,
            )?
        } else {
            model.greedy(prompt[s])?
        };
        at[s] = (begin.elapsed(), Instant::now());
    }
    let mut journal = None;
    let run = speculate_from_inner(
        model,
        prompt,
        &first,
        &at,
        &limits,
        eos,
        head,
        defer,
        &mut journal,
    )?;
    model.drain_journal(&mut journal)?;
    Ok(run)
}

#[test]
#[ignore = "uses the real OmniCoder and head under exclusive access"]
fn d52_terminal_outputs_leave_exact_resumable_trunk_prefixes() -> io::Result<()> {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap())?;
    let bytes = file.metadata()?.len();
    let cap = 546;
    let mut model = NativeModel::load_sequences(BufReader::new(file), bytes, cap, 2)?;
    model.enable_speculation()?;
    // The passes of this check have to keep the bits of plain steps.
    model.set_matrix_products(false)?;
    model.set_fp16_prefill(true)?;
    let mut head = Head::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap())?;
    head.set_variants(&[crate::mtp::DraftVocab::Context(16384)])?;
    if env::var_os("LWIE_D52_PREPARED").is_some() {
        assert!(head.prepare_vocab_scoring(&mut model));
        println!("D52_PREPARED vocabulary scorer enabled");
    }
    let input = [
        held_ids("code-a--new.ids.json"),
        held_ids("code-b--new.ids.json"),
    ]
    .map(|mut ids| {
        ids.truncate(512);
        ids
    });
    let pair = input.each_ref().map(Vec::as_slice);
    let cases = [
        (false, true, false, [33, 33], u32::MAX),
        (false, true, true, [33, 33], 198),
        (false, true, false, [33, 29], 2582),
        (false, true, true, [17, 1], u32::MAX),
        (false, false, false, [21, 5], u32::MAX),
        (false, false, true, [35, 35], u32::MAX),
        (true, true, false, [33, 32], u32::MAX),
        (true, true, true, [21, 29], u32::MAX),
        (true, false, true, [1, 31], u32::MAX),
    ];
    for (sample, mtp, defer, limits, eos) in cases {
        let params = sample.then(|| {
            crate::sample::Params::parse(
                "temp=0.6,top_k=20,top_p=0.95,presence=0.25,repeat=1.1,last_n=64,seed=31",
            )
            .unwrap()
        });
        model.set_sampling(params)?;
        let one = generate(&mut model, &pair, &[35, 35], u32::MAX)?;
        let expected = [0, 1].map(|s| {
            let raw = &one.sequences[s].output[..limits[s]];
            raw.iter()
                .position(|&id| ends_generation(id, eos))
                .map_or(raw.len(), |i| i + 1)
        });
        let run = finite(
            &mut model,
            mtp.then_some(&mut head),
            &pair,
            limits,
            eos,
            defer,
        )?;
        let actual = [0, 1].map(|s| model.position_of(s).unwrap());
        let consumed = [0, 1].map(|s| input[s].len() + expected[s] - 1);
        println!("D52_END sample={sample} mtp={mtp} deferred={defer} limits={limits:?} eos={eos} ids={expected:?} actual={actual:?} consumed={consumed:?}");
        assert_eq!(
            actual, consumed,
            "a terminal result consumed its last visible anchor"
        );
        for s in 0..2 {
            assert_eq!(
                run.joint.sequences[s].output,
                &one.sequences[s].output[..expected[s]]
            );
            if sample {
                let mut history = input[s].clone();
                history.extend_from_slice(&one.sequences[s].output[..expected[s] - 1]);
                assert_eq!(model.d52_history(s), history);
            }
        }
        let verified = exact_owned(&mut model, [511, 511])?;
        let live = [0, 1]
            .into_iter()
            .filter(|&s| expected[s] < 35)
            .map(|s| (s, *run.joint.sequences[s].output.last().unwrap()))
            .collect::<Vec<_>>();
        if live.is_empty() {
            assert_eq!(consumed, [cap, cap]);
            let attempts = [0, 1].map(|s| (s, *run.joint.sequences[s].output.last().unwrap()));
            assert!(model.step_sequences(&attempts).is_err());
            assert_eq!([0, 1].map(|s| model.position_of(s).unwrap()), consumed);
        } else {
            let next = model.step_sequences(&live)?;
            for ((s, _), id) in live.into_iter().zip(next) {
                assert_eq!(
                    id, one.sequences[s].output[expected[s]],
                    "resumed ID for lane {s}"
                );
                assert_eq!(model.position_of(s), Some(consumed[s] + 1));
            }
        }
        let plain = generate(&mut model, &pair, &expected, u32::MAX)?;
        assert_eq!([0, 1].map(|s| model.position_of(s).unwrap()), consumed);
        assert!(
            exact_owned(&mut model, [511, 511])? == verified,
            "direct replay differed at finite consumed positions"
        );
        for s in 0..2 {
            assert_eq!(plain.sequences[s].output, run.joint.sequences[s].output);
        }
    }
    Ok(())
}

#[test]
fn d52_one_output_slot_commits_only_the_lookup_anchor() {
    // Real control/candidate suffix: lane B had the anchor 285 and
    // lookup wanted [641, 6066, 313]. Its next visible token was 641.
    let (anchor, guessed) = (285, [641, 6066, 313]);
    let pass = [anchor].into_iter().chain(guessed).collect::<Vec<_>>();
    let got = bounded_verdict(
        &pass,
        &[641, 6066, 17, 99],
        install_limit(&guessed, 1, u32::MAX),
    )
    .unwrap();
    assert_eq!(got, crate::agreement::Accepted { keep: 1, next: 641 });
    assert_eq!(install_limit(&guessed, 2, u32::MAX), 2);
    assert_eq!(install_limit(&guessed, 5, 6066), 2);
}

#[test]
#[ignore = "uses the exposed native 8,193-ID paired request and a real MTP head"]
fn d52_exposed_code_tails_keep_both_terminal_anchors_pending() -> io::Result<()> {
    let base = [
        held_ids("code-a--new.ids.json"),
        held_ids("code-b--new.ids.json"),
    ];
    let inputs = base.each_ref().map(|list| &list[list.len() - 8193..]);
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap())?;
    let bytes = file.metadata()?.len();
    let mut model = NativeModel::load_sequences(BufReader::new(file), bytes, 8448, 2)?;
    model.enable_speculation()?;
    // The passes of this check have to keep the bits of plain steps.
    model.set_matrix_products(false)?;
    model.set_fp16_prefill(true)?;
    let mut head = Head::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap())?;
    head.set_variants(&[crate::mtp::DraftVocab::Context(16384)])?;
    if env::var_os("LWIE_D52_PREPARED").is_some() {
        assert!(head.prepare_vocab_scoring(&mut model));
        println!("D52_PREPARED vocabulary scorer enabled");
    }
    let generated = finite(
        &mut model,
        Some(&mut head),
        &inputs,
        [129, 129],
        248046,
        false,
    )?;
    let outputs = generated
        .joint
        .sequences
        .iter()
        .map(|sequence| &sequence.output)
        .collect::<Vec<_>>();
    for (s, ids) in outputs.iter().enumerate() {
        assert_eq!(ids.len(), 129);
        assert_eq!(model.position_of(s), Some(8321));
    }
    let anchors = [0, 1].map(|s| (s, *outputs[s].last().unwrap()));
    assert_eq!(anchors, [(0, 8), (1, 1970)]);
    let owned_from = [8192, 8192];
    let retained = exact_owned(&mut model, owned_from)?;
    let next = model.step_sequences(&anchors)?;
    assert_eq!(next, [198, 364]);

    // The ordinary paired path verifies IDs, while the same verifier
    // geometry with deferred rollback verifies exact persistent bytes.
    let plain = generate(&mut model, &inputs, &[129, 129], 248046)?;
    for (s, ids) in outputs.iter().enumerate() {
        assert_eq!(plain.sequences[s].output, **ids);
    }
    assert_eq!(model.step_sequences(&anchors)?, next);

    let deferred = finite(
        &mut model,
        Some(&mut head),
        &inputs,
        [129, 129],
        248046,
        true,
    )?;
    for (s, ids) in outputs.iter().enumerate() {
        assert_eq!(deferred.joint.sequences[s].output, **ids);
        assert_eq!(model.position_of(s), Some(8321));
    }
    assert_eq!(
        generated.rows, deferred.rows,
        "deferred verifier widths differ"
    );
    assert_eq!(generated.head, deferred.head);
    assert_eq!(generated.lookup, deferred.lookup);
    assert!(exact_owned(&mut model, owned_from)? == retained);
    assert_eq!(model.step_sequences(&anchors)?, next);
    Ok(())
}
