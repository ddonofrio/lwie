//! The time of a pass of 2 to 8 rows in the engine with the split attention
//! reader and with the matrix one.
//!
//! The caches hold noise up to `LWIE_ROWS_CONTEXT` (default 100,000), so no
//! prompt runs: the time of a read does not depend on the values.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf \
//!   cargo test --locked --release --lib attention_rows_ -- --ignored --nocapture --test-threads=1
//! ```
//! `LWIE_ROWS_VISITS` (default 4) sets the visits of each reader. Run it under
//! `benchmarks/tools/steady.py`, one process for each context.
use super::*;
use crate::{attention_dispatch::MatrixReader, decode_workspace::Persistent, speculate::MAX_WIDTH};
use std::{env, fs::File, io::BufReader, time::Instant};

const PASSES: usize = 8;
const SLOT: usize = crate::attention_inputs::KV_SLOT_BYTES;

fn setting(name: &str, default: usize) -> usize {
    env::var(name).ok().map_or(default, |v| v.parse().unwrap())
}

/// The recurrent states and the K/V slots of `rows` positions from `start`.
fn written(model: &mut NativeModel, start: usize, rows: usize) -> Vec<(Slice, Vec<u8>)> {
    let mut ranges = Vec::new();
    for p in model.bindings.workspace.persistent() {
        match *p {
            Persistent::Recurrent { history, state } =>
                ranges.extend([(history.start, history.byte_len), (state.start, state.byte_len)]),
            Persistent::Attention { key, value } => ranges.extend([key, value].map(|r|
                (Slice { byte_offset: r.start.byte_offset + start * SLOT, ..r.start }, rows * SLOT))),
        }
    }
    ranges.into_iter().map(|(s, len)| (s, buffer_bytes(&mut model.buffers, s, len).unwrap().to_vec())).collect()
}

fn restore(model: &mut NativeModel, saved: &[(Slice, Vec<u8>)], position: usize) {
    for (s, bytes) in saved { buffer_bytes(&mut model.buffers, *s, bytes.len()).unwrap().copy_from_slice(bytes); }
    model.position = position;
}

/// Noise in [-1, 1) in the FP16 caches of every attention layer.
fn fill(model: &mut NativeModel, positions: usize) {
    let mut seed = 2024_u32;
    let noise: Vec<u8> = (0..1009 * SLOT / 2).flat_map(|_| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Sign, an exponent from 2^-4 to 2^-1 and ten bits of mantissa.
        let bits = (seed >> 31 << 15) | ((11 + (seed >> 29 & 3)) << 10) | (seed >> 12 & 1023);
        (bits as u16).to_le_bytes()
    }).collect();
    let caches: Vec<_> = model.bindings.workspace.persistent().iter().filter_map(|p| match *p {
        Persistent::Attention { key, value } => Some([key.start, value.start]),
        Persistent::Recurrent { .. } => None,
    }).flatten().collect();
    for (i, cache) in caches.into_iter().enumerate() {
        for (n, block) in buffer_bytes(&mut model.buffers, cache, positions * SLOT).unwrap().chunks_mut(noise.len()).enumerate() {
            let from = (i * 7 + n) % 5 * SLOT;
            let (head, tail) = block.split_at_mut(block.len().min(noise.len() - from));
            head.copy_from_slice(&noise[from..from + head.len()]);
            tail.copy_from_slice(&noise[..tail.len()]);
        }
    }
}

#[test]
#[ignore = "loads OmniCoder and times Metal passes; requires exclusive machine access"]
fn attention_rows_pass_times() {
    let context = setting("LWIE_ROWS_CONTEXT", 100_000);
    let visits = setting("LWIE_ROWS_VISITS", 4);
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), len, context + MAX_WIDTH).unwrap();
    model.enable_speculation().unwrap();
    model.greedy(&[1642, 632, 32779]).unwrap();
    fill(&mut model, context);
    let start_state = written(&mut model, context, MAX_WIDTH);
    let readers = [("split", MatrixReader::Off), ("matrix", MatrixReader::From(std::num::NonZeroU32::MIN))];
    let pass = |model: &mut NativeModel, reader: usize, rows: usize| {
        model.set_matrix_reader(readers[reader].1).unwrap();
        restore(model, &start_state, context);
        let ids: Vec<u32> = (0..rows as u32).map(|i| 1000 + 7919 * i).collect();
        let t = Instant::now();
        model.run_pass(&ids).unwrap();
        t.elapsed().as_secs_f64() * 1e3
    };
    for rows in [2, 4, 5, 8] {
        let mut times = [const { Vec::new() }; 2];
        for visit in 0..visits {
            let order = if visit % 2 == 0 { [0, 1] } else { [1, 0] };
            for reader in order {
                // The first pass after a change of reader is left out.
                pass(&mut model, reader, rows);
                times[reader].extend((0..PASSES).map(|_| pass(&mut model, reader, rows)));
            }
        }
        for (times, (name, _)) in times.iter_mut().zip(&readers) {
            times.sort_by(f64::total_cmp);
            println!("ROWS_TIME context={context} rows={rows} reader={name} passes={} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
                times.len(), times[times.len() / 2], times[0], times[times.len() - 1]);
        }
    }
}

/// Whether a row gets the same bits from a pass as from a plain step when both
/// use one reader, and what a plain step costs with each. A session with a head
/// may use the matrix reader only if they do: its kernels have 8, 16 or 32 rows.
#[test]
#[ignore = "loads OmniCoder and times Metal passes; requires exclusive machine access"]
fn one_reader_for_steps_and_passes() {
    let context = setting("LWIE_ROWS_CONTEXT", 100_000);
    let visits = setting("LWIE_ROWS_VISITS", 4);
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), len, context + MAX_WIDTH).unwrap();
    model.enable_speculation().unwrap();
    model.greedy(&[1642, 632, 32779]).unwrap();
    fill(&mut model, context);
    let start_state = written(&mut model, context, MAX_WIDTH);
    let ids: Vec<u32> = (0..MAX_WIDTH as u32).map(|i| 1000 + 7919 * i).collect();
    let readers = [("chunked", MatrixReader::Off), ("matrix", MatrixReader::From(std::num::NonZeroU32::MIN))];
    for (name, reader) in readers {
        model.set_matrix_reader(reader).unwrap();
        for rows in 2..=MAX_WIDTH {
            restore(&mut model, &start_state, context);
            let stepped: Vec<u32> = ids[..rows].iter().map(|&id| model.greedy(&[id]).unwrap()).collect();
            let expected = written(&mut model, context, rows);
            restore(&mut model, &start_state, context);
            let tokens = model.run_pass(&ids[..rows]).unwrap();
            let found = written(&mut model, context, rows);
            let differing = expected.iter().zip(&found).filter(|(a, b)| a.1 != b.1).count();
            println!("ONE_READER context={context} reader={name} rows={rows} tokens_equal={} differing_states={differing} of={}",
                tokens == stepped, expected.len());
        }
    }
    let mut times = [const { Vec::new() }; 2];
    for visit in 0..visits {
        for reader in if visit % 2 == 0 { [0, 1] } else { [1, 0] } {
            model.set_matrix_reader(readers[reader].1).unwrap();
            for pass in 0..=PASSES {
                restore(&mut model, &start_state, context);
                let t = Instant::now();
                model.greedy(&ids[..1]).unwrap();
                // The first step after a change of reader is left out.
                if pass > 0 { times[reader].push(t.elapsed().as_secs_f64() * 1e3); }
            }
        }
    }
    for (times, (name, _)) in times.iter_mut().zip(readers) {
        times.sort_by(f64::total_cmp);
        println!("ONE_READER_STEP context={context} reader={name} steps={} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
            times.len(), times[times.len() / 2], times[0], times[times.len() - 1]);
    }
}

/// Issue 63: which kernels of the matrix reader give a row the same bits. A plain step
/// runs through each of the three shapes, and a pass of every width against plain steps
/// that take the shape of the pass and against those of the narrowest shape.
#[test]
#[ignore = "loads OmniCoder and times Metal passes; requires exclusive machine access"]
fn matrix_shapes_bits_and_step_times() {
    use crate::attention_dispatch::MATRIX_LEAST_ROWS;
    let context = setting("LWIE_ROWS_CONTEXT", 4_000);
    let visits = setting("LWIE_ROWS_VISITS", 4);
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), len, context + MAX_WIDTH).unwrap();
    model.enable_speculation().unwrap();
    model.greedy(&[1642, 632, 32779]).unwrap();
    fill(&mut model, context);
    let saved = written(&mut model, context, MAX_WIDTH);
    let ids: Vec<u32> = (0..MAX_WIDTH as u32).map(|i| 1000 + 7919 * i).collect();
    model.set_matrix_reader(MatrixReader::From(std::num::NonZeroU32::MIN)).unwrap();
    let steps = |model: &mut NativeModel, least: usize, rows: usize| {
        MATRIX_LEAST_ROWS.set(least);
        restore(model, &saved, context);
        let tokens: Vec<u32> = ids[..rows].iter().map(|&id| model.greedy(&[id]).unwrap()).collect();
        let states = written(model, context, rows);
        MATRIX_LEAST_ROWS.set(0);
        (tokens, states)
    };
    let differing = |a: &[(Slice, Vec<u8>)], b: &[(Slice, Vec<u8>)]| a.iter().zip(b).filter(|(a, b)| a.1 != b.1).count();
    for rows in 1..=MAX_WIDTH {
        let own = steps(&mut model, rows, rows);
        let narrow = steps(&mut model, 0, rows);
        restore(&mut model, &saved, context);
        let tokens = if rows == 1 { vec![model.greedy(&ids[..1]).unwrap()] } else { model.run_pass(&ids[..rows]).unwrap() };
        let found = written(&mut model, context, rows);
        println!("MATRIX_SHAPES context={context} rows={rows} differing_from_steps_of_the_same_shape={} differing_from_narrow_steps={} \
            tokens_equal={}", differing(&own.1, &found), differing(&narrow.1, &found), tokens == own.0 && tokens == narrow.0);
        assert!(tokens == narrow.0 && found == narrow.1, "the width of a pass changed a bit at {rows} rows");
    }
    let shapes = [1, 3, 5];
    let mut times = [const { Vec::new() }; 3];
    for visit in 0..visits {
        for shape in if visit % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] } {
            MATRIX_LEAST_ROWS.set(shapes[shape]);
            for pass in 0..=PASSES {
                restore(&mut model, &saved, context);
                let t = Instant::now();
                model.greedy(&ids[..1]).unwrap();
                if pass > 0 { times[shape].push(t.elapsed().as_secs_f64() * 1e3); }
            }
        }
    }
    MATRIX_LEAST_ROWS.set(0);
    for (times, shape) in times.iter_mut().zip([8, 16, 32]) {
        times.sort_by(f64::total_cmp);
        println!("MATRIX_SHAPES_STEP context={context} query_rows={shape} steps={} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
            times.len(), times[times.len() / 2], times[0], times[times.len() - 1]);
    }
}

/// Issue 63: the split reader with the weights of a position side by side (`ChunkedReader::Packed`)
/// against the split reader, in plain steps and passes: the same bits, and the times of both. The
/// matrix reader is timed beside them as the mark to reach.
#[test]
#[ignore = "loads OmniCoder and times Metal passes; requires exclusive machine access"]
fn packed_weights_bits_and_pass_times() {
    use crate::attention_dispatch::ChunkedReader;
    let context = setting("LWIE_ROWS_CONTEXT", 100_000);
    let visits = setting("LWIE_ROWS_VISITS", 4);
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), len, context + MAX_WIDTH).unwrap();
    model.enable_speculation().unwrap();
    model.greedy(&[1642, 632, 32779]).unwrap();
    fill(&mut model, context);
    let start_state = written(&mut model, context, MAX_WIDTH);
    let ids: Vec<u32> = (0..MAX_WIDTH as u32).map(|i| 1000 + 7919 * i).collect();
    let readers = [("split", ChunkedReader::Split, MatrixReader::Off), ("packed", ChunkedReader::Packed, MatrixReader::Off),
        ("matrix", ChunkedReader::Split, MatrixReader::From(std::num::NonZeroU32::MIN))];
    // One row is a plain step.
    let pass = |model: &mut NativeModel, reader: usize, rows: usize| {
        model.set_chunked_reader(readers[reader].1);
        model.set_matrix_reader(readers[reader].2).unwrap();
        restore(model, &start_state, context);
        let t = Instant::now();
        let tokens = if rows == 1 { vec![model.greedy(&ids[..1]).unwrap()] } else { model.run_pass(&ids[..rows]).unwrap() };
        (t.elapsed().as_secs_f64() * 1e3, tokens)
    };
    for rows in 1..=MAX_WIDTH {
        let [split, packed] = [0, 1].map(|reader| {
            let (_, tokens) = pass(&mut model, reader, rows);
            // The attention of the last layer reaches no state, only the final rows of a pass.
            let scratch = &model.speculation.as_ref().unwrap().scratch;
            let last: Vec<Vec<u8>> = (0..if rows == 1 { 0 } else { rows }).map(|i|
                model.speculation_bytes(scratch.final_row(i), crate::qwen35::WIDTH as usize * 4).unwrap().to_vec()).collect();
            (tokens, last, written(&mut model, context, rows))
        });
        assert!(split == packed, "the packed weights changed a bit at {rows} rows");
        println!("PACKED_BITS context={context} rows={rows} equal=true");
    }
    for rows in [1, 2, 4, 5, 8] {
        let mut times = [const { Vec::new() }; 3];
        for visit in 0..visits {
            for reader in if visit % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] } {
                // The first pass after a change of reader is left out.
                pass(&mut model, reader, rows);
                times[reader].extend((0..PASSES).map(|_| pass(&mut model, reader, rows).0));
            }
        }
        for (times, (name, ..)) in times.iter_mut().zip(&readers) {
            times.sort_by(f64::total_cmp);
            println!("PACKED_TIME context={context} rows={rows} reader={name} passes={} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
                times.len(), times[times.len() / 2], times[0], times[times.len() - 1]);
        }
    }
}
