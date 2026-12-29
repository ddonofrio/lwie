//! Splash's own kernels for the recurrent state of a prompt chunk, from the library that
//! its build makes. The numbers follow its code at 4250b866: `GDN::addPrefill` in
//! `runtime/ops/GDN.cpp`, `runtime/metal/abi/GDN.h` and
//! `runtime/metal/kernels/prefill/gdn.metal` and `gdn_blocks.metal`.

use super::run::{Rows, HEAD, HEADS, KEYS, KEY_HEADS, VALUES};
use lwie_qwen4_metal::decode::to_bf16;
use lwie_qwen4_metal::metal::{Command, Device, Pipeline, View};
use lwie_qwen4_metal::prompt::attention::Ends;
use std::io;

/// Values of a packed row (`kCompiledGdn`): the inputs of the convolution, the gates of
/// the output, beta and alpha of each value head, and some that nothing reads.
const PACKED: usize = 12544;
const CONVOLUTION: usize = 2 * KEYS + VALUES;
/// `SPLASH_GDN_BLOCK_ROWS`, `SPLASH_GDN_KEY_BLOCK_BYTES` and the size of `GDNBlockSolution`.
const BLOCK: usize = 16;
const KEY_BLOCK_BYTES: usize = 2 * BLOCK * HEAD * 2;
const SOLUTION_BYTES: usize = 2256;
/// `GDN_TILED_HEADS` and `GDN_SIGMOID_GATE`, as for Qwen4.
const FLAGS: u32 = 3;

pub struct Splash {
    prepare: Pipeline,
    solve: Pipeline,
    scan: Pipeline,
    gate: Pipeline,
    rows: usize,
    packed: View,
    convolution: View,
    carried: View,
    next_carried: View,
    a: View,
    bias: View,
    norm: View,
    /// The keys and queries of each block. The last block is a view of its own.
    keys: View,
    last_keys: View,
    values: View,
    decays: View,
    betas: View,
    solutions: View,
    lines: View,
    pub output: View,
}

/// Which of our value heads each of Splash's is. Its value heads of one key head are
/// neighbours, and ours are 16 apart, as in the file.
fn head_of(head: usize) -> usize {
    head / 2 + head % 2 * KEY_HEADS
}

/// A row of values, `width` for each value head, in the order of Splash.
fn reorder(values: &[f32], width: usize) -> impl Iterator<Item = u16> + '_ {
    (0..HEADS).flat_map(move |head| {
        values[head_of(head) * width..][..width]
            .iter()
            .map(|&value| to_bf16(value))
    })
}

impl Splash {
    /// `metallib` is the path of splash.metallib.
    pub fn new(device: &Device, metallib: &str, rows: &Rows) -> io::Result<Self> {
        let count = rows.count;
        assert!(
            count >= 2 * BLOCK && count.is_multiple_of(BLOCK),
            "Splash scans two whole blocks at least here"
        );
        let library = device.compiled_library(metallib)?;
        let mut packed = Vec::with_capacity(count * PACKED);
        for (projected, gates) in rows
            .projected
            .chunks(CONVOLUTION + VALUES)
            .zip(rows.gates.chunks(2 * HEADS))
        {
            packed.extend(projected[..2 * KEYS].iter().map(|&value| to_bf16(value)));
            packed.extend(reorder(&projected[2 * KEYS..CONVOLUTION], HEAD));
            packed.extend(reorder(&projected[CONVOLUTION..], HEAD));
            packed.extend(reorder(&gates[..HEADS], 1));
            packed.extend(reorder(&gates[HEADS..], 1));
            packed.resize(packed.len().next_multiple_of(PACKED), 0);
        }
        let mut convolution: Vec<u16> = rows.convolution[..4 * 2 * KEYS]
            .iter()
            .map(|&value| to_bf16(value))
            .collect();
        convolution.extend(reorder(&rows.convolution[4 * 2 * KEYS..], 4 * HEAD));
        let a: Vec<f32> = (0..HEADS).map(|head| rows.a[head_of(head)]).collect();
        let view = |bytes: usize| device.buffer(bytes).map(|buffer| buffer.whole());
        let (blocks, bytes) = (count / BLOCK, KEY_HEADS * KEY_BLOCK_BYTES);
        let keys = view(blocks * bytes)?;
        Ok(Self {
            prepare: library.pipeline("prefill_gdn_prepare_vh32", 128)?,
            solve: library.pipeline("prefill_gdn_solve_vh32", 64)?,
            scan: library.pipeline("prefill_gdn_scan_blocks_vh32", 64)?,
            gate: library.pipeline("prefill_gdn_gate_vh32_f32", 128)?,
            rows: count,
            packed: device.buffer_of(&packed)?.whole(),
            convolution: device.buffer_of(&convolution)?.whole(),
            carried: view(3 * CONVOLUTION * 2)?,
            next_carried: view(3 * CONVOLUTION * 2)?,
            a: device.buffer_of(&a)?.whole(),
            bias: device
                .buffer_of(&reorder(&rows.bias, 1).collect::<Vec<_>>())?
                .whole(),
            norm: device.buffer_of(&rows.norm)?.whole(),
            last_keys: keys.part((blocks - 1) * bytes, bytes)?,
            keys: keys.part(0, (blocks - 1) * bytes)?,
            values: view(count * VALUES * 2)?,
            decays: view(count * HEADS * 4)?,
            betas: view(count * HEADS * 2)?,
            solutions: view(blocks * HEADS * SOLUTION_BYTES)?,
            lines: view(count * VALUES * 2)?,
            output: view(count * VALUES * 2)?,
        })
    }

    /// Advances `state` in place and gives the output rows, after a barrier.
    pub fn encode(&self, command: &mut Command, state: &View, ends: &Ends<'_>) -> io::Result<()> {
        let Self {
            keys,
            last_keys,
            values,
            decays,
            betas,
            solutions,
            lines,
            ..
        } = self;
        // The keys and queries go to blocks.
        let words = [self.rows as u32, 1];
        command.dispatch(
            &self.prepare,
            &[
                &self.packed,
                &self.convolution,
                &self.carried,
                &self.next_carried,
                last_keys,
                keys,
                values,
                &self.a,
                &self.bias,
                decays,
                betas,
            ],
            &words,
            self.rows * KEY_HEADS,
        );
        command.barrier();
        ends(command, "inputs")?;
        command.dispatch_grid(
            &self.solve,
            &[last_keys, keys, decays, betas, solutions],
            &words,
            [KEY_HEADS, self.rows / BLOCK],
        );
        command.barrier();
        ends(command, "solve")?;
        // Two SIMD groups of 16 state rows in each threadgroup.
        command.dispatch(
            &self.scan,
            &[last_keys, keys, values, solutions, state, state, lines],
            &words,
            HEADS * HEAD / 32,
        );
        command.barrier();
        ends(command, "scan")?;
        command.dispatch(
            &self.gate,
            &[lines, &self.packed, &self.norm, &self.output],
            &[FLAGS],
            self.rows * HEADS,
        );
        command.barrier();
        ends(command, "outputs")
    }
}
