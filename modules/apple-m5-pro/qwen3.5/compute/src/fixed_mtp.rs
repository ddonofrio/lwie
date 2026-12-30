//! Fixed-depth head-only trials. Each verification reads the trunk's greedy IDs.
use super::{Hidden, MtpHead, NativeModel};
use crate::agreement::agreement;
use std::io;
use std::time::Instant;

#[derive(Debug)]
pub struct Step {
    pub proposed: usize,
    pub accepted: usize,
    pub bonus: usize,
    pub fallback: usize,
    pub draft_ns: u64,
    pub verify_ns: u64,
}

/// The first output has already been delivered. Keep the anchor out of draft counts.
/// The callback returns false on a stop token or cancellation.
pub fn run(
    model: &mut NativeModel,
    head: &mut MtpHead,
    input: &[u32],
    first: u32,
    remaining: usize,
    mut emit: impl FnMut(u32) -> io::Result<bool>,
) -> io::Result<Vec<Step>> {
    let mut left = remaining;
    let mut id = first;
    let mut steps = Vec::new();
    if left == 0 {
        return Ok(steps);
    }
    let began = Instant::now();
    head.start_vocab(model, input)?;
    head.observe_vocab(model, &[first])?;
    let mut drafts = head.cycle_tail(
        model,
        None,
        model.position,
        &[],
        Hidden::Pass,
        id,
        left.min(4),
    )?;
    let mut draft_ns = began.elapsed().as_nanos() as u64;
    while left > 0 {
        let began = Instant::now();
        let k = drafts.len();
        if k != left.min(4) {
            return Err(io::Error::other("Incomplete MTP draft"));
        }
        let start = model.position;
        let mut pass = Vec::with_capacity(k + 1);
        pass.push(id);
        pass.extend_from_slice(&drafts);
        let outputs = model.run_pass(&pass)?;
        let verdict = agreement(&pass, &outputs)?;
        let accepted = verdict.keep - 1;
        model.position += verdict.keep;
        head.judge_vocab(k, verdict.keep, verdict.next);
        let mut issued = 0;
        for token in drafts[..accepted].iter().copied().chain([verdict.next]) {
            if left == 0 {
                break;
            }
            left -= 1;
            issued += 1;
            id = token;
            if !emit(id)? {
                left = 0;
                break;
            }
        }
        let accepted = accepted.min(issued);
        steps.push(Step {
            proposed: k,
            accepted,
            bonus: usize::from(issued > accepted && accepted == k),
            fallback: usize::from(issued > accepted && accepted < k),
            draft_ns,
            verify_ns: began.elapsed().as_nanos() as u64,
        });
        // As in the native loop, rollback and catch-up share the following draft submission.
        let tail = Instant::now();
        let replay = (verdict.keep < pass.len()).then_some((start, verdict.keep));
        if left > 0 {
            head.observe_vocab(model, &outputs[..issued])?;
        }
        drafts = head.cycle_tail(
            model,
            replay,
            start,
            &pass[..verdict.keep],
            Hidden::Pass,
            id,
            left.min(4),
        )?;
        draft_ns = tail.elapsed().as_nanos() as u64;
        if left == 0 {
            steps.last_mut().unwrap().verify_ns += draft_ns;
        }
    }
    Ok(steps)
}

/// Verifications of the fixed loop for each prompt mode and draft vocabulary,
/// a count that needs no clock. `LWIE_MTP_INPUTS` lists JSON arrays of IDs,
/// `LWIE_MTP_TOKENS` the output IDs (default 1024).
#[cfg(test)]
#[test]
#[ignore = "loads OmniCoder and its head and requires exclusive GPU access"]
fn accepted_drafts_by_prompt_mode_and_vocabulary() {
    use super::{prefill_with_head_as, PrefillHead};
    use std::{env, fs::File, io::BufReader};
    let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
    let max: usize = env::var("LWIE_MTP_TOKENS").map_or(1024, |v| v.parse().unwrap());
    for path in env::var("LWIE_MTP_INPUTS").expect("point at JSON arrays of IDs").split(',') {
        let text = std::fs::read_to_string(path).unwrap();
        let prompt: Vec<u32> = text.trim().trim_matches(['[', ']']).split(',').map(|s| s.trim().parse().unwrap()).collect();
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let mut model = NativeModel::load(BufReader::new(file), size, prompt.len() + max + 16).unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF")).unwrap();
        model.set_fp16_prefill(true).unwrap();
        let mut reference: Option<Vec<u32>> = None;
        for vocab in ["context:16384", "high", "exact"] {
            head.set_variants(&[vocab.parse().unwrap()]).unwrap();
            for mode in [PrefillHead::Empty, PrefillHead::Feed] {
                model.reset().unwrap();
                let first = prefill_with_head_as(&mut model, &mut head, &prompt, mode).unwrap();
                let mut output = vec![first];
                let steps = run(&mut model, &mut head, &prompt, first, max - 1, |id| { output.push(id); Ok(true) }).unwrap();
                let accepted: usize = steps.iter().map(|s| s.accepted).sum();
                println!("MTP_COUNT input={path} vocab={vocab} prompt={} verifications={} accepted={accepted} per_pass={:.3}",
                    if mode == PrefillHead::Feed { "feed" } else { "empty" }, steps.len(), accepted as f64 / steps.len() as f64);
                assert_eq!(&output, reference.get_or_insert_with(|| output.clone()), "{vocab}: a draft changed the output");
            }
        }
    }
}

/// Whole requests by the product's draft loop, for each draft vocabulary and for
/// each part of the prompt that the head sees: the milliseconds to the first token
/// and from the start of the prompt to some counts of tokens. LWIE_TEST_ARMS has
/// `PART@VOCABULARY`, where PART is `empty`, `again` (the same), `feed`, `late` (fed
/// during the reply, by `LateTrigger`) or `lastN`, the last N positions. The first arm is the reference, and the order turns around
/// every other round. LWIE_MTP_INPUTS lists files of IDs, or `.txt` texts with
/// their chat marks. LWIE_MTP_TAIL keeps the last IDs of each prompt,
/// LWIE_MTP_SAMPLED=1 draws with the recommended parameters.
#[cfg(all(test, feature = "sampling"))]
#[test]
#[ignore = "loads OmniCoder and its head and requires exclusive GPU access"]
fn request_times_by_prompt_mode_and_vocabulary() {
    use super::{prefill_with_head_as, stream_mtp, CatchUp, PrefillHead};
    use std::{env, fs::File, io::BufReader};
    let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
    let count = |name: &str, default: usize| env::var(name).map_or(default, |v| v.parse().unwrap());
    let (max, rounds) = (count("LWIE_MTP_TOKENS", 1024), count("LWIE_TEST_ROUNDS", 2));
    let sampled = (count("LWIE_MTP_SAMPLED", 0) != 0).then(|| crate::sample::Params::recommended(20261223));
    let arms = env::var("LWIE_TEST_ARMS").expect("name the arms");
    let arms: Vec<&str> = arms.split(',').collect();
    let marks: Vec<usize> = [128, 256, 512, 1024, 2048].into_iter().filter(|&n| n < max).chain([max]).collect();
    let open = || { let file = File::open(&gguf).unwrap(); let size = file.metadata().unwrap().len(); (BufReader::new(file), size) };
    for path in env::var("LWIE_MTP_INPUTS").expect("point at prompts").split(',') {
        let text = std::fs::read_to_string(path).unwrap();
        let mut prompt: Vec<u32> = if path.ends_with(".txt") {
            let (mut reader, size) = open();
            let tokenizer = crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
            let marks = [("<|im_start|>", 248045), ("<|im_end|>", 248046), ("<think>", 248068), ("</think>", 248069)];
            let (mut ids, mut rest) = (Vec::new(), text.as_str());
            while !rest.is_empty() {
                let next = marks.iter().filter_map(|&(mark, id)| rest.find(mark).map(|at| (at, mark, id))).min();
                let end = next.map_or(rest.len(), |(at, ..)| at);
                if end > 0 { ids.extend(crate::text::encode(&tokenizer, &rest[..end]).unwrap()); }
                rest = match next { Some((at, mark, id)) => { ids.push(id); &rest[at + mark.len()..] } None => "" };
            }
            ids
        } else {
            text.trim().trim_matches(['[', ']']).split(',').map(|s| s.trim().parse().unwrap()).collect()
        };
        prompt.drain(..prompt.len().saturating_sub(count("LWIE_MTP_TAIL", usize::MAX)));
        let (reader, size) = open();
        let mut model = NativeModel::load(reader, size, prompt.len() + max + 16).unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF")).unwrap();
        model.set_fp16_prefill(true).unwrap();
        model.set_sampling(sampled).unwrap();
        let mut reference: Option<Vec<u32>> = None;
        // For each arm and round: the first token, then each mark.
        let mut times = vec![Vec::<Vec<f64>>::new(); arms.len()];
        // Round 0 is the first arm alone. It warms the pipelines up and is left out.
        for round in 0..=rounds {
            let mut order: Vec<usize> = (0..if round == 0 { 1 } else { arms.len() }).collect();
            if round % 2 == 0 { order.reverse(); }
            for arm in order {
                let (part, vocab) = arms[arm].split_once('@').unwrap();
                head.set_variants(&[vocab.parse().unwrap()]).unwrap();
                model.reset().unwrap();
                let last = match part {
                    "empty" | "again" | "late" => 0,
                    "feed" => prompt.len(),
                    _ => part.strip_prefix("last").and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("unknown part {part}")),
                };
                let began = Instant::now();
                let ms = || began.elapsed().as_secs_f64() * 1e3;
                let first = if last == 0 {
                    let mode = if part == "late" { PrefillHead::Late } else { PrefillHead::Empty };
                    prefill_with_head_as(&mut model, &mut head, &prompt, mode).unwrap()
                } else {
                    let unseen = prompt.len().saturating_sub(last);
                    if unseen > 0 { model.consume(&prompt[..unseen], None, false).unwrap(); }
                    prefill_with_head_as(&mut model, &mut head, &prompt[unseen..], PrefillHead::Feed).unwrap()
                };
                let mut row = vec![ms()];
                let mut output = vec![first];
                let stats = stream_mtp(&mut model, &mut head, &prompt, first, max - 1, CatchUp::Lazy, |id| {
                    output.push(id);
                    if marks.contains(&output.len()) { row.push(ms()); }
                    Ok(true)
                }).unwrap();
                // Another cut of the prompt rounds in another way, so a difference is a figure and not a failure.
                let want = reference.get_or_insert_with(|| output.clone());
                let differs = output.iter().zip(want.iter()).position(|(a, b)| a != b);
                println!("MTP_REQUEST input={path} prompt={} sampled={} round={round} arm={} first_difference={differs:?} \
                    first_and_marks_ms={row:.1?} passes={} head={:?} lookup={:?} drafted={} late={:?}",
                    prompt.len(), sampled.is_some(), arms[arm], stats.total(), stats.head, stats.lookup, stats.drafted, stats.late);
                if round > 0 { times[arm].push(row); }
            }
        }
        let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0 };
        for (arm, rows) in arms.iter().zip(&times) {
            for column in 0..=marks.len() {
                let of = |rows: &[Vec<f64>]| rows.iter().map(|r| r[column]).collect::<Vec<_>>();
                let more: Vec<f64> = of(rows).iter().zip(of(&times[0])).map(|(a, b)| a - b).collect();
                println!("MTP_REQUEST_MEDIAN input={path} prompt={} sampled={} arm={arm} tokens={} median_ms={:.1} against_first_ms={:+.1} pairs={more:+.1?}",
                    prompt.len(), sampled.is_some(), if column == 0 { 1 } else { marks[column - 1] }, median(of(rows)), median(more.clone()));
            }
        }
    }
}

/// Whole replies with each attention reader, by plain steps and by the fixed
/// loop: whether both give the same tokens, where the readers part, and the
/// seconds after the first token. `LWIE_MTP_INPUTS` and `LWIE_MTP_TOKENS` as above.
/// A `NAME-ref.json` beside `NAME.json` holds the reply of stock llama.cpp in `ids`.
#[cfg(all(test, feature = "attention-matrix"))]
#[test]
#[ignore = "loads OmniCoder and its head and requires exclusive GPU access"]
fn replies_by_attention_reader() {
    use super::{prefill_with_head_as, PrefillHead};
    use crate::attention_dispatch::MatrixReader;
    use std::{env, fs::File, io::BufReader};
    let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
    let max: usize = env::var("LWIE_MTP_TOKENS").map_or(1024, |v| v.parse().unwrap());
    let matrix = MatrixReader::From(std::num::NonZeroU32::new(MatrixReader::DEFAULT_FROM).unwrap());
    for path in env::var("LWIE_MTP_INPUTS").expect("point at JSON arrays of IDs").split(',') {
        let text = std::fs::read_to_string(path).unwrap();
        let prompt: Vec<u32> = text.trim().trim_matches(['[', ']']).split(',').map(|s| s.trim().parse().unwrap()).collect();
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let mut model = NativeModel::load(BufReader::new(file), size, prompt.len() + max + 16).unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF")).unwrap();
        head.set_variants(&["context:16384".parse().unwrap()]).unwrap();
        model.set_fp16_prefill(true).unwrap();
        let mut replies: Vec<(String, Vec<u32>)> = Vec::new();
        let stored: Option<Vec<u32>> = std::fs::read_to_string(path.replace("-d.json", ".json").replace(".json", "-ref.json")).ok()
            // A text with a `-d` form has the stored reply of that one.
            .filter(|_| path.ends_with("-d.json") || !std::path::Path::new(&path.replace(".json", "-d.json")).exists()).and_then(|text| {
                let ids = text.split_once("\"ids\"")?.1.split_once('[')?.1.split_once(']')?.0;
                Some(ids.split(',').map(|id| id.trim().parse().unwrap()).collect())
            });
        for (reader, policy) in [("chunked", MatrixReader::Off), ("matrix", matrix)] {
            for drafted in [false, true] {
                model.reset().unwrap();
                model.set_matrix_reader(policy).unwrap();
                let first = prefill_with_head_as(&mut model, &mut head, &prompt, PrefillHead::Empty).unwrap();
                let mut output = vec![first];
                let began = Instant::now();
                let mut verifications = 0;
                if drafted {
                    verifications = run(&mut model, &mut head, &prompt, first, max - 1, |id| { output.push(id); Ok(true) }).unwrap().len();
                } else {
                    while output.len() < max { let next = model.greedy(&[*output.last().unwrap()]).unwrap(); output.push(next); }
                }
                let seconds = began.elapsed().as_secs_f64();
                output.truncate(max);
                let parts: Vec<String> = replies.iter().map(|(name, other)|
                    format!("{name}:{:?}", output.iter().zip(other).position(|(a, b)| a != b))).collect();
                // The stored reply of stock llama.cpp, or none.
                let stock = stored.as_ref().map(|stock| output.iter().zip(stock).position(|(a, b)| a != b));
                println!("READER_REPLY input={path} prompt={} reader={reader} drafted={drafted} seconds={seconds:.3} tokens_s={:.2} \
                    verifications={verifications} first_difference={} from_stock={stock:?}", prompt.len(), (max - 1) as f64 / seconds, parts.join(","));
                replies.push((format!("{reader}-{}", if drafted { "mtp" } else { "plain" }), output));
            }
            // First choices along one text, the stored reply or the first one here, so that one near tie counts once.
            let text = stored.as_ref().unwrap_or(&replies[0].1);
            model.reset().unwrap();
            model.set_matrix_reader(policy).unwrap();
            let first = prefill_with_head_as(&mut model, &mut head, &prompt, PrefillHead::Empty).unwrap();
            let mut other = usize::from(first != text[0]);
            for pair in text.windows(2) { other += usize::from(model.greedy(&pair[..1]).unwrap() != pair[1]); }
            println!("READER_CHOICES input={path} prompt={} reader={reader} positions={} other_choice={other}", prompt.len(), text.len());
        }
    }
}
