//! The forms of the chained expert pass that change no arithmetic return the same
//! bits, and the others stay close. On any Mac with Apple silicon, in the matrix units
//! only on an Apple M5 Pro.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::expert::{arrange, Layout, Matrix, BYTES, MATRICES};
use lwie_qwen4_metal::metal::{Device, HARDWARE};

const SOURCE: &str = include_str!("../src/expert_pass.metal");
const EXPERTS: usize = 4;
/// The chosen form. `STEP` and the others below change one thing in it.
const CHOSEN: [(&str, i64); 10] = [
    ("LAYOUT", 4),
    ("METHOD", 1),
    ("LOCAL_TABLE", 1),
    ("SHARED", 1),
    ("CHAINED", 2),
    ("PIECES", 2),
    ("SIMDS", 2),
    ("STAGED", 1),
    ("ROW_ONCE", 1),
    ("JOINED", 0),
];
const SAME_BITS: [&[(&str, i64)]; 3] = [
    &[("NARROW", 1)],
    &[("AHEAD", 1)],
    &[("NARROW", 1), ("AHEAD", 1)],
];
/// The default of `expert_step::Form`, but for the BF16 outputs.
const DEFAULT: [(&str, i64); 3] = [("NARROW", 1), ("AHEAD", 1), ("STEP", 32)];
const SHARED: [Matrix; 3] = [
    Matrix {
        format: Format::Q8_0,
        inputs: 2048,
        rows: 512,
    },
    Matrix {
        format: Format::Q8_0,
        inputs: 2048,
        rows: 512,
    },
    Matrix {
        format: Format::Q8_0,
        inputs: 512,
        rows: 2048,
    },
];

struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Blocks with any codes and with scales that give weights near 0.02.
    fn blocks(&mut self, matrix: Matrix) -> Vec<u8> {
        let mut bytes = Vec::new();
        for _ in 0..matrix.bytes() / matrix.format.block_bytes() {
            let start = bytes.len();
            bytes.extend((0..matrix.format.block_bytes()).map(|_| (self.next() >> 20) as u8));
            let scale = if matrix.format == Format::IQ4_XS {
                0x0150
            } else {
                0x0c00
            } + (self.next() & 63) as u16;
            bytes[start..start + 2].copy_from_slice(&scale.to_le_bytes());
            if matrix.format == Format::Q4_K {
                bytes[start + 2..start + 4].copy_from_slice(&(scale + 0x0e00).to_le_bytes());
            }
        }
        bytes
    }

    /// A value between -2 and 2 with the bits of a BF16.
    fn input(&mut self) -> u16 {
        (((self.next() >> 40) as f32 / 4_194_304.0 - 2.0).to_bits() >> 16) as u16
    }
}

fn halves(words: &[u32]) -> Vec<u16> {
    words
        .iter()
        .flat_map(|word| [*word as u16, (*word >> 16) as u16])
        .collect()
}

fn bf16(value: u32) -> u16 {
    ((value + 0x7fff + (value >> 16 & 1)) >> 16) as u16
}

#[test]
fn forms_of_the_chained_pass_agree() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(error) => panic!("{HARDWARE}: {error}"),
    };
    let mut numbers = Numbers(7);
    let expert: Vec<Vec<u8>> = (0..EXPERTS)
        .map(|_| MATRICES.iter().flat_map(|m| numbers.blocks(*m)).collect())
        .collect();
    let store: Vec<u8> = expert
        .iter()
        .flat_map(|bytes| arrange(Layout::Tiles, bytes).unwrap())
        .collect();
    assert_eq!(store.len(), EXPERTS * BYTES);
    let shared: Vec<u8> = SHARED
        .iter()
        .flat_map(|matrix| numbers.blocks(*matrix))
        .collect();
    let store = device.buffer_of(&store).unwrap();
    let shared = device.buffer_of(&shared).unwrap();
    let input: Vec<u16> = (0..8 * 2048).map(|_| numbers.input()).collect();
    let input = device.buffer_of(&input).unwrap();
    let values = [
        -127.0f32, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];
    // Each value is a small integer, so its FP16 bits follow from those of FP32.
    let half = |value: f32| {
        ((value.to_bits() >> 16 & 0x8000) | ((value.to_bits() >> 13 & 0x3_FFFF) - (112 << 10)))
            as u16
    };
    let pairs: Vec<u16> = (0..256)
        .flat_map(|code| [half(values[code & 15]), half(values[code >> 4])])
        .collect();
    let pairs = device.buffer_of(&pairs).unwrap();
    // One tile of each number of rows that a branch of the kernel has, and the shared expert's rows.
    let run = |macros: &[(&str, i64)], rows: usize| -> Vec<u32> {
        let counts = [1, 2, 3.min(rows), rows].map(|count| count.min(rows));
        let mut tiles = vec![0u32, 0, rows as u32, 1];
        let mut routes: Vec<u32> = (0..rows as u32).collect();
        for (slot, count) in counts.into_iter().enumerate() {
            tiles.extend([slot as u32, routes.len() as u32, count as u32, 0]);
            routes.extend((0..count as u32).map(|row| (row + slot as u32) % rows as u32));
        }
        // Other chips have no matrix units, and their compiler can refuse the products.
        let known = device.name() == HARDWARE;
        let own = [
            ("MATRIX_FROM", if known { 3 } else { 9 }),
            ("COHERENT_BF16", known.into()),
        ];
        let all: Vec<(&str, i64)> = CHOSEN.iter().chain(macros).copied().chain(own).collect();
        let pipeline = device
            .library_alike(SOURCE, &all)
            .unwrap()
            .pipeline("lwie_expert_pass", 64)
            .unwrap();
        let hidden = device.buffer((routes.len() + 15) * 512 * 2).unwrap();
        let narrow = macros.contains(&("OUTPUT_BF16", 1));
        let output = device
            .buffer_of(&vec![
                0u32;
                routes.len() * 2048 / if narrow { 2 } else { 1 }
            ])
            .unwrap();
        let states = device.buffer_of(&[0u32; 5 * 33]).unwrap();
        let tiles_buffer = device.buffer_of(&tiles).unwrap();
        let routes = device.buffer_of(&routes).unwrap();
        let mut command = device.command().unwrap();
        let views = [
            &store,
            &shared,
            &tiles_buffer,
            &routes,
            &input,
            &hidden,
            &pairs,
            &output,
            &states,
        ]
        .map(|b| b.whole());
        command.dispatch(
            &pipeline,
            &views.each_ref(),
            &[(tiles.len() / 4) as u32],
            tiles.len() / 4 * (16 + 32),
        );
        command.commit().wait().unwrap();
        output
            .whole()
            .words()
            .iter()
            .map(|word| word.load(std::sync::atomic::Ordering::Relaxed))
            .collect()
    };
    for rows in [1, 2, 3, 8] {
        let expected = run(&[], rows);
        assert!(expected.iter().any(|word| *word != 0));
        for macros in SAME_BITS {
            assert!(
                run(macros, rows) == expected,
                "{macros:?} changes a bit at {rows} rows"
            );
        }
        let rounded: Vec<u16> = expected.iter().map(|word| bf16(*word)).collect();
        assert!(
            halves(&run(&[("OUTPUT_BF16", 1)], rows)) == rounded,
            "BF16 outputs are not the rounded ones at {rows} rows"
        );
        // The sums of 32 products in one step may round apart from those of two steps.
        // On an Apple M5 Pro they do not.
        let steps = run(&[("STEP", 32)], rows);
        assert!(
            run(&DEFAULT, rows) == steps,
            "The default changes more than its steps do at {rows} rows"
        );
        let (mut error, mut size) = (0.0, 0.0);
        for (found, wanted) in steps.iter().zip(&expected) {
            let (found, wanted) = (
                f64::from(f32::from_bits(*found)),
                f64::from(f32::from_bits(*wanted)),
            );
            error += (found - wanted).powi(2);
            size += wanted.powi(2);
        }
        let error = (error / size).sqrt();
        println!("{rows} rows: steps of 32 inputs differ by {error:.1e}");
        assert!(
            error < 1e-5,
            "Steps of 32 inputs differ by {error} at {rows} rows"
        );
    }
}
