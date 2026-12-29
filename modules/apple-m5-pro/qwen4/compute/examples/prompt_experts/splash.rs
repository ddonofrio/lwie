//! Splash's own passes over the experts of a prompt chunk, from the library that
//! its build makes. The numbers follow its code at 4250b866: `runtime/ops/MoE.cpp`
//! (`addExperts`), `runtime/ops/KernelSelection.cpp` (`selectMoe`) and
//! `runtime/metal/abi/MoE.h`.
//!
//! At 2,048 rows an M5 Pro runs tiles of up to 32 rows that lie in place, gate with
//! up and down in two dispatches, and four column tiles in each group of down. The
//! int8 passes need experts and shared expert in one format, which this model lacks.
//! The shared expert has no tile here, but the kernels are those that also take it.

use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::{Buffer, Command, Device, Pipeline, View};
use std::io;

const WIDTH: usize = 2048;
const INNER: usize = 512;
const USED: usize = 8;
/// Rows of a tile (`MoeExpertTile::M32`).
const TILE_ROWS: usize = 32;
/// Threads of a group (`GGUF_STAGED_THREADS`).
const THREADS: usize = 64;
/// Outputs of a group of gate and up (`GGUF_STAGED_COLUMNS`).
const GATE_UP_COLUMNS: usize = 32;
/// Outputs of a column tile of down, and how many a group runs in turn
/// (`GGUF_TILE_COLUMNS`, `kMoeDownColumnTiles`).
const DOWN_COLUMNS: usize = 64;
const DOWN_TILES: usize = 4;
/// `GGUF_FMT_*`.
const Q4_K: u32 = 0;
const IQ4_XS: u32 = 1;
const Q8_0: u32 = 6;
/// Words of `MoeTileCount`.
const COUNTS: usize = 23;
/// Threads of a group of the repack. Each converts 32 inputs of a row.
const REPACK_THREADS: usize = 256;

/// A projection: its place in the bytes of an expert, its size and its format.
struct Projection {
    start: usize,
    outputs: usize,
    inputs: usize,
    format: u32,
    /// Bytes of a row in the file, and those of its codes.
    row: usize,
    codes: usize,
}

const GATE_BYTES: usize = INNER * 1088;
const ROUTED: [Projection; 3] = [
    Projection {
        start: 0,
        outputs: INNER,
        inputs: WIDTH,
        format: IQ4_XS,
        row: 1088,
        codes: 1024,
    },
    Projection {
        start: GATE_BYTES,
        outputs: INNER,
        inputs: WIDTH,
        format: IQ4_XS,
        row: 1088,
        codes: 1024,
    },
    Projection {
        start: 2 * GATE_BYTES,
        outputs: WIDTH,
        inputs: INNER,
        format: Q4_K,
        row: 288,
        codes: 256,
    },
];

/// A matrix of every expert in Splash's order: all codes, then all headers.
struct Planes {
    codes: View,
    headers: View,
}

impl Planes {
    fn new(
        device: &Device,
        repack: &Pipeline,
        projection: &Projection,
        experts: &[Vec<u8>],
    ) -> io::Result<Self> {
        let &Projection {
            start,
            outputs,
            inputs,
            format,
            row,
            codes,
        } = projection;
        let (count, length) = (experts.len(), outputs * row);
        let rows = count * outputs;
        let [source, target] = [device.buffer(rows * row)?, device.buffer(rows * row)?]
            .map(|buffer: Buffer| buffer.whole());
        for (index, expert) in experts.iter().enumerate() {
            // SAFETY: no command has this memory yet.
            unsafe { source.write(index * length, &expert[start..start + length]) };
        }
        // No format here has a second plane, so its place is that of the headers.
        let headers = rows * codes;
        let parameters =
            [rows, inputs, format as usize, row, headers, headers].map(|value| value as u32);
        let mut command = device.command()?;
        command.dispatch(
            repack,
            &[&source, &target],
            &parameters,
            (rows * inputs / 32).div_ceil(REPACK_THREADS),
        );
        command.commit().wait()?;
        Ok(Self {
            codes: target.part(0, headers)?,
            headers: target.part(headers, rows * (row - codes))?,
        })
    }
}

/// The routes of a chunk in tiles, as Splash's grouping writes them: by expert, and
/// those of an expert by row.
pub struct Routes {
    tiles: usize,
    list: View,
    counts: View,
    routes: View,
    /// For each output row its route: 8 times its row in the chunk, plus its place there.
    pub order: Vec<u32>,
}

/// The gate and up pass and the down pass over the experts of a block.
pub struct Splash {
    gate_up: Pipeline,
    down: Pipeline,
    experts: usize,
    /// It holds the memory that `addresses` names.
    _planes: [Planes; 3],
    /// Gate, up and down: the codes, the second plane and the headers of each.
    addresses: Vec<u64>,
    /// Which slot an expert has. It also stands for the shared expert, which no tile reads.
    slots: View,
    /// Those of gate, up and down, all one.
    scales: View,
    gate_up_words: View,
    down_words: View,
}

impl Splash {
    /// `metallib` is the path of splash.metallib. Each of `experts` has gate, up and
    /// down as the file has them.
    pub fn new(device: &Device, metallib: &str, experts: &[Vec<u8>]) -> io::Result<Self> {
        assert!(
            !experts.is_empty()
                && experts
                    .iter()
                    .all(|expert| expert.len() as u64 == EXPERT_BYTES),
            "These are no whole experts"
        );
        let library = device.compiled_library(metallib)?;
        let repack = library.pipeline("gguf_repack", REPACK_THREADS)?;
        let [gate, up, down] = &ROUTED;
        let planes = [
            Planes::new(device, &repack, gate, experts)?,
            Planes::new(device, &repack, up, experts)?,
            Planes::new(device, &repack, down, experts)?,
        ];
        let mut addresses = Vec::new();
        for Planes { codes, headers } in &planes {
            addresses.extend([codes.address()?, headers.address()?, headers.address()?]);
        }
        let [width, inner, count, used] =
            [WIDTH, INNER, experts.len(), USED].map(|value| value as u32);
        // All tiles, in one chunk of slots. The kernel finds a row through its route, and
        // asks of the number of rows only that it is not zero.
        let gate_up_words = [
            width, inner, count, IQ4_XS, Q8_0, IQ4_XS, Q8_0, count, count, 0, 1, used,
        ];
        let down_words = [inner, width, count, Q4_K, Q8_0, count, count, 0];
        // The formats of a pass once each in ascending order, the last one repeated.
        let gate_up_formats = [IQ4_XS, Q8_0, Q8_0, Q8_0];
        let down_formats = [Q4_K, Q8_0, 0, 0, 0, 0, DOWN_TILES as u32];
        Ok(Self {
            gate_up: library.pipeline_with(
                "moe_expert_gguf_matrix_gate_up",
                &gate_up_formats,
                THREADS,
            )?,
            down: library.pipeline_with("moe_expert_gguf_matrix_down", &down_formats, THREADS)?,
            experts: experts.len(),
            _planes: planes,
            addresses,
            slots: device.buffer_of(&(0..count).collect::<Vec<_>>())?.whole(),
            scales: device.buffer_of(&vec![1.0f32; 3 * experts.len()])?.whole(),
            gate_up_words: device.buffer_of(&gate_up_words)?.whole(),
            down_words: device.buffer_of(&down_words)?.whole(),
        })
    }

    /// `chosen` has the 8 experts of each row. Splash writes these lists on the device,
    /// and its time for that is not measured.
    pub fn routes(&self, device: &Device, chosen: &[u16]) -> io::Result<Routes> {
        assert!(
            !chosen.is_empty() && chosen.len().is_multiple_of(USED),
            "These are no whole rows"
        );
        let mut own = vec![Vec::new(); self.experts];
        for (route, &expert) in chosen.iter().enumerate() {
            own[usize::from(expert)].push(route as u32);
        }
        let (mut list, mut order) = (Vec::new(), Vec::<u32>::new());
        for (expert, own) in own.iter().enumerate() {
            for tile in own.chunks(TILE_ROWS) {
                list.extend([expert, tile.len(), order.len()].map(|value| value as u32));
                order.extend(tile);
            }
        }
        let tiles = list.len() / 3;
        // Every expert is resident. The kernels read only these two words of the counts.
        let mut counts = [0; COUNTS];
        counts[..2].fill(tiles as u32);
        Ok(Routes {
            tiles,
            list: device.buffer_of(&list)?.whole(),
            counts: device.buffer_of(&counts)?.whole(),
            routes: device.buffer_of(&order)?.whole(),
            order,
        })
    }

    /// Gate with up. `input` has the rows of the chunk, and `hidden` a row for each
    /// route, in the order of `Routes::order`. Both are BF16.
    pub fn encode_inputs(
        &self,
        command: &mut Command,
        input: &View,
        routes: &Routes,
        hidden: &View,
    ) {
        let Routes {
            tiles,
            list,
            counts,
            routes,
            ..
        } = routes;
        let none = &self.slots;
        command.dispatch_grid(
            &self.gate_up,
            &[
                input,
                list,
                counts,
                none,
                none,
                none,
                none,
                none,
                none,
                hidden,
                &self.slots,
                &self.scales,
                routes,
                &self.gate_up_words,
            ],
            &self.addresses,
            [INNER / GATE_UP_COLUMNS, *tiles],
        );
    }

    /// Down after it. `output` has the order and the format of `hidden`.
    pub fn encode_outputs(
        &self,
        command: &mut Command,
        routes: &Routes,
        hidden: &View,
        output: &View,
    ) {
        let Routes {
            tiles,
            list,
            counts,
            ..
        } = routes;
        let none = &self.slots;
        command.dispatch_grid(
            &self.down,
            &[
                hidden,
                list,
                counts,
                none,
                none,
                none,
                output,
                &self.slots,
                &self.scales,
                &self.down_words,
            ],
            &self.addresses,
            [WIDTH / DOWN_COLUMNS / DOWN_TILES, *tiles],
        );
    }
}
