//! The matrix attention reader in the engine: the greedy dumps with the
//! reader forced on (plain steps and speculative passes), and the time of a
//! plain step and of a pass of 4 and 8 positions with the chunked reader
//! against the matrix reader, alternated, from the same state.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf LWIE_TEST_DUMPS=/path/to/dumps \
//!   cargo test --release --lib --features prefill-fp16,kv-fp16,...,attention-matrix -- \
//!   --ignored --nocapture attention_matrix_
//! ```
//! `LWIE_MATRIX_CHECK_POLICY` (default `always`) sets the reader policy of the
//! token check. `LWIE_MATRIX_PAIRS` (default 7) sets the timed pairs; dumps whose prompt
//! is shorter than `LWIE_MATRIX_TIMED_FROM` (default 2,000 IDs) are only
//! checked, not timed.
use super::*;
use crate::{
    attention_dispatch::MatrixReader,
    decode_workspace::Persistent,
    propose::{Proposer, SuffixConfig, SuffixLookup},
    speculate::MAX_WIDTH,
};
use std::{
    env,
    fs::{self, File},
    io::BufReader,
    time::Instant,
};

fn int_array(text: &str, key: &str) -> Vec<u32> {
    let start = text.find(&format!("\"{key}\"")).expect("key in dump");
    let open = start + text[start..].find('[').unwrap();
    let close = open + text[open..].find(']').unwrap();
    text[open + 1..close]
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

/// Recurrent state and history in full. The K/V slots after the prompt are
/// rewritten by whatever runs next before it reads them; the prompt's are
/// never touched.
fn state(model: &mut NativeModel) -> Vec<(Slice, Vec<u8>)> {
    let mut ranges = Vec::new();
    for p in model.bindings.workspace.persistent() {
        if let Persistent::Recurrent { history, state } = *p {
            ranges.extend([
                (history.start, history.byte_len),
                (state.start, state.byte_len),
            ]);
        }
    }
    ranges
        .into_iter()
        .map(|(s, len)| {
            (
                s,
                buffer_bytes(&mut model.buffers, s, len).unwrap().to_vec(),
            )
        })
        .collect()
}

fn restore(model: &mut NativeModel, saved: &[(Slice, Vec<u8>)], position: usize) {
    for (s, bytes) in saved {
        buffer_bytes(&mut model.buffers, *s, bytes.len())
            .unwrap()
            .copy_from_slice(bytes);
    }
    model.position = position;
}

fn median(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

fn first_difference(got: &[u32], want: &[u32]) -> Option<usize> {
    (got != want).then(|| {
        got.iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()))
    })
}

#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn attention_matrix_dumps_and_step_times() {
    let dir = env::var_os("LWIE_TEST_DUMPS").expect("point at the dump directory");
    let pairs: usize = env::var("LWIE_MATRIX_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let timed_from: usize = env::var("LWIE_MATRIX_TIMED_FROM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    let always = MatrixReader::From(std::num::NonZeroU32::MIN);
    // The reader policy of the token check; times always compare `always` with `off`.
    let checked: MatrixReader = env::var("LWIE_MATRIX_CHECK_POLICY")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(always);
    let mut paths: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    let mut failures = Vec::new();
    for path in paths {
        let case = path.file_stem().unwrap().to_string_lossy().to_string();
        let text = fs::read_to_string(&path).unwrap();
        let (prompt, expected) = (
            int_array(&text, "prompt_ids"),
            int_array(&text, "output_ids"),
        );
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let len = file.metadata().unwrap().len();
        let mut model = NativeModel::load(
            BufReader::new(file),
            len,
            prompt.len() + expected.len() + MAX_WIDTH,
        )
        .unwrap();
        model.enable_speculation().unwrap();
        model.set_blocked_prefill(true).unwrap();
        model.set_hybrid_prefill(true).unwrap();
        model.set_fp16_prefill(true).unwrap();
        model.set_matrix_reader(checked).unwrap();
        let first = model.greedy(&prompt).unwrap();
        if first != expected[0] {
            failures.push(format!(
                "{case}: first token {first} against {}",
                expected[0]
            ));
        }
        let start = model.position;
        let saved = state(&mut model);

        // Tokens with the matrix reader on every row: plain steps, then passes.
        let mut plain = vec![first];
        while plain.len() < expected.len() {
            let next = model.greedy(&[*plain.last().unwrap()]).unwrap();
            plain.push(next);
        }
        restore(&mut model, &saved, start);
        let mut proposer = SuffixLookup::new(SuffixConfig::default());
        proposer.reserve(model.capacity());
        proposer.observe(&prompt);
        proposer.observe(&[first]);
        let (spec, stats) =
            crate::speculate::generate(&mut model, &mut proposer, first, expected.len(), u32::MAX)
                .unwrap();
        for (kind, got) in [("plain", &plain), ("speculative", &spec)] {
            if let Some(at) = first_difference(got, &expected) {
                failures.push(format!(
                    "{case} {kind}: first differing ID at {at} of {}",
                    expected.len()
                ));
            }
        }
        println!("MATRIX_TOKENS {case} prompt={} tokens={} plain_equal={} speculative_equal={} passes={}",
            prompt.len(), expected.len(), plain == expected, spec == expected, stats.total());
        if prompt.len() < timed_from {
            continue;
        }

        // Times from the same state: each pair runs the chunked and the matrix
        // reader in alternating order, then the chunked reader twice (A/A).
        let widths = [1_usize, 4, 8];
        let mut diffs = vec![Vec::new(); widths.len()];
        let mut noise = vec![Vec::new(); widths.len()];
        let mut times = vec![[Vec::new(), Vec::new()]; widths.len()];
        let measure = |model: &mut NativeModel, policy: MatrixReader, width: usize| -> f64 {
            model.set_matrix_reader(policy).unwrap();
            let ids: Vec<u32> = std::iter::once(first)
                .chain((1..width as u32).map(|i| 1000 + 7919 * i))
                .collect();
            let mut v = Vec::new();
            for _ in 0..12 {
                restore(model, &saved, start);
                let t = Instant::now();
                if width == 1 {
                    model.greedy(&ids).unwrap();
                } else {
                    model.run_pass(&ids).unwrap();
                }
                v.push(t.elapsed().as_secs_f64() * 1e3);
            }
            median(&mut v).0
        };
        for _ in 0..2 {
            for &w in &widths {
                measure(&mut model, always, w);
                measure(&mut model, MatrixReader::Off, w);
            }
        }
        for pair in 0..pairs {
            for (i, &w) in widths.iter().enumerate() {
                let order = if pair % 2 == 0 {
                    [MatrixReader::Off, always]
                } else {
                    [always, MatrixReader::Off]
                };
                let mut ms = [0.0; 2];
                for policy in order {
                    ms[usize::from(policy != MatrixReader::Off)] = measure(&mut model, policy, w);
                }
                diffs[i].push(ms[0] - ms[1]);
                times[i][0].push(ms[0]);
                times[i][1].push(ms[1]);
                let (a, b) = (
                    measure(&mut model, MatrixReader::Off, w),
                    measure(&mut model, MatrixReader::Off, w),
                );
                noise[i].push((a - b).abs());
            }
        }
        for (i, &w) in widths.iter().enumerate() {
            let ((d, d0, d1), (n, _, n1)) = (median(&mut diffs[i]), median(&mut noise[i]));
            let ((c, ..), (m, ..)) = (median(&mut times[i][0]), median(&mut times[i][1]));
            println!("MATRIX_TIME {case} context={start} width={w} pairs={pairs} chunked_ms={c:.3} matrix_ms={m:.3} \
                saved_ms={d:.3} [{d0:.3},{d1:.3}] aa_ms={n:.3} (max {n1:.3})");
        }
        model.set_matrix_reader(checked).unwrap();
    }
    println!("MATRIX_CHECK failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
