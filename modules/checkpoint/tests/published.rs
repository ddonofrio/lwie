//! Compares a published checkpoint with the GGUF of the same model. Both are large downloads.

use compute::gguf::{inspect, read_tokenizer, TensorType};
use lwie_checkpoint::qwen35;
use std::io::{Read, Seek, SeekFrom};
use std::{
    collections::HashMap, env, fs::File, io::BufReader, os::unix::fs::FileExt, path::PathBuf,
    time::Instant,
};

fn path(name: &str) -> PathBuf {
    env::var_os(name)
        .unwrap_or_else(|| panic!("Set {name}"))
        .into()
}

fn numbers(kind: TensorType, bytes: &[u8]) -> Vec<f32> {
    if kind == TensorType::F32 {
        return bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
    }
    let blocks = bytes.as_chunks::<34>().0.iter();
    blocks
        .flat_map(|block| {
            let half = u16::from_le_bytes([block[0], block[1]]);
            // The scales of a model are normal numbers, or zero.
            let scale = if half == 0 {
                0.
            } else {
                f32::from_bits((u32::from(half) << 13) + (112 << 23))
            };
            block[2..]
                .iter()
                .map(move |code| f32::from(*code as i8) * scale)
        })
        .collect()
}

/// `LWIE_TEST_CHECKPOINT` is the folder and `LWIE_TEST_GGUF` the Q8_0 file. With
/// `LWIE_TEST_ROUNDED=1` the folder is quantized, and the test prints the distance instead.
#[test]
#[ignore = "reads a published checkpoint and the GGUF of the same model"]
fn a_published_checkpoint_gives_the_bytes_of_its_gguf() {
    let rounded = env::var_os("LWIE_TEST_ROUNDED").is_some();
    let mut ours = qwen35::open(&path("LWIE_TEST_CHECKPOINT")).unwrap();
    println!(
        "{:?}, fingerprint {}",
        ours.formats(),
        ours.fingerprint().unwrap()
    );
    let length = ours.length();
    let directory = inspect(&mut ours, length).unwrap();
    let theirs = File::open(path("LWIE_TEST_GGUF")).unwrap();
    let theirs_length = theirs.metadata().unwrap().len();
    let mut reader = BufReader::new(&theirs);
    let reference = inspect(&mut reader, theirs_length).unwrap();
    assert_eq!(
        read_tokenizer(&mut ours, length).unwrap(),
        read_tokenizer(&mut reader, theirs_length).unwrap()
    );

    let reference: HashMap<_, _> = reference
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    assert_eq!(directory.tensors.len(), reference.len());
    let (mut a, mut b) = (vec![0; 34 << 20], vec![0; 34 << 20]);
    let (mut different, mut reading, mut last_bits) = (Vec::new(), 0., 0);
    let mut farthest = (0f64, String::new());
    // `LWIE_TEST_TENSORS` keeps the names that contain it.
    let only = env::var("LWIE_TEST_TENSORS").unwrap_or_default();
    for tensor in directory.tensors.iter().filter(|t| t.name.contains(&only)) {
        let other = reference[tensor.name.as_str()];
        assert_eq!(
            (&tensor.dimensions, tensor.kind),
            (&other.dimensions, other.kind),
            "{}",
            tensor.name
        );
        ours.seek(SeekFrom::Start(tensor.offset)).unwrap();
        let (mut done, mut wrong, mut error, mut power) = (0, 0, 0f64, 0f64);
        while done < tensor.bytes {
            let part = (tensor.bytes - done).min(a.len() as u64) as usize;
            let start = Instant::now();
            ours.read_exact(&mut a[..part]).unwrap();
            reading += start.elapsed().as_secs_f64();
            theirs
                .read_exact_at(&mut b[..part], other.offset + done)
                .unwrap();
            wrong += a[..part]
                .iter()
                .zip(&b[..part])
                .filter(|(a, b)| a != b)
                .count();
            if tensor.name.ends_with("ssm_a") {
                // PyTorch's exponential misses the nearest FP32 by one step now and then.
                let steps = |bytes: &[u8]| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| i64::from(u32::from_le_bytes(*b)))
                        .collect::<Vec<_>>()
                };
                let pairs = steps(&a[..part]).into_iter().zip(steps(&b[..part]));
                let steps: Vec<_> = pairs
                    .map(|(a, b)| (a - b).abs())
                    .filter(|n| *n > 0)
                    .collect();
                assert!(rounded || steps.iter().all(|n| *n == 1), "{}", tensor.name);
                last_bits += steps.len();
                wrong = 0;
            }
            if rounded {
                let (x, y) = (
                    numbers(tensor.kind, &a[..part]),
                    numbers(tensor.kind, &b[..part]),
                );
                for (x, y) in x.into_iter().zip(y) {
                    error += f64::from(x - y).powi(2);
                    power += f64::from(y).powi(2);
                }
            }
            done += part as u64;
        }
        let distance = (error / power).sqrt();
        if distance > farthest.0 {
            farthest = (distance, tensor.name.clone());
        }
        if wrong > 0 {
            different.push(format!(
                "{}: {wrong} of {} bytes",
                tensor.name, tensor.bytes
            ));
        }
    }
    println!(
        "{} tensors, {length} bytes made in {reading:.1} s",
        directory.tensors.len()
    );
    println!(
        "{} tensors differ. {last_bits} numbers of ssm_a differ in the last bit",
        different.len()
    );
    different
        .iter()
        .take(40)
        .for_each(|line| println!("  {line}"));
    if rounded {
        // A wrong row, column or offset gives a distance near 1.
        println!(
            "The farthest tensor is {} with a relative RMS distance of {:.5}",
            farthest.1, farthest.0
        );
        assert!(farthest.0 < 0.2);
    } else {
        assert!(different.is_empty());
    }
}
