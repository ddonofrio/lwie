//! Bit-exactness and in-place timing of the multi-position projections on the
//! real model: every projection tensor of all 32 layers and the vocabulary.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf cargo test --release --lib \
//!   --features speculative,recurrent-gates-fused,kv-shared -- --ignored --nocapture \
//!   every_column_of_every_projection measure_multi_position
//! ```
use super::*;
use crate::{
    metal::{Encoder, Kernel, SpecLayout, SpecWidth, SPEC_SOURCE},
    model_bindings::BoundMixer,
    native_encoder::raw,
    spec_q8::{instance, Projection, Shape},
};
use std::{collections::HashMap, env, fs::File, io::BufReader};

pub(super) const X_STRIDE: usize = 12_288;
pub(super) const Y_STRIDE: usize = 248_320;
/// Columns of the scratch: the exact kernels fill 16, the matrix kernels up to 48.
pub(super) const MAX_N: usize = 48;
const TABLE_N: usize = 16;
const HIGH_BYTES: usize = 248_320 * 128 * 18;
pub(super) const X_AT: usize = 0;
pub(super) const REF_AT: usize = X_AT + MAX_N * X_STRIDE * 4;
pub(super) const Y_AT: usize = REF_AT + MAX_N * Y_STRIDE * 4;
const BOUNDS_AT: usize = Y_AT + MAX_N * Y_STRIDE * 4;
const EXACT_AT: usize = BOUNDS_AT + Y_STRIDE * 4;
const SCRATCH: usize = EXACT_AT + 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Group {
    GateUp,
    Down,
    Recurrent,
    Attention,
    Vocabulary,
}
pub(super) const GROUPS: [Group; 5] = [
    Group::GateUp,
    Group::Down,
    Group::Recurrent,
    Group::Attention,
    Group::Vocabulary,
];

/// How today's single-position step launches this tensor: alone, or alpha
/// with its beta partner in one `recurrent-gates-fused` dispatch.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "recurrent-gates-fused"), allow(dead_code))]
enum Base {
    Own,
    Pair(Slice),
    Skip,
}

pub(super) struct Item {
    pub(super) group: Group,
    pub(super) layout: SpecLayout,
    pub(super) weights: Vec<Slice>,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) barrier: bool,
    base: Base,
}

impl Item {
    fn fma(&self, n: usize) -> f64 {
        let pair = if self.layout == SpecLayout::GateUp {
            2.0
        } else {
            1.0
        };
        f64::from(self.rows) * f64::from(self.columns) * pair * n as f64
    }
    fn weight_bytes(&self) -> f64 {
        let pair = if self.layout == SpecLayout::GateUp {
            2.0
        } else {
            1.0
        };
        f64::from(self.rows) * f64::from(self.columns) / 32.0 * 34.0 * pair
    }
}

fn items(model: &NativeModel) -> Vec<Item> {
    let mut all = Vec::new();
    let w = 4096;
    let mut push = |group, layout, weights: Vec<Slice>, rows, columns, barrier, base| {
        all.push(Item {
            group,
            layout,
            weights,
            rows,
            columns,
            barrier,
            base,
        })
    };
    for layer in model.bindings.layers() {
        match &layer.mixer {
            BoundMixer::Recurrent { weights: m, .. } => {
                push(
                    Group::Recurrent,
                    SpecLayout::RowBlocks,
                    vec![m.qkv],
                    8192,
                    w,
                    false,
                    Base::Own,
                );
                push(
                    Group::Recurrent,
                    SpecLayout::RowBlocks,
                    vec![m.z],
                    4096,
                    w,
                    false,
                    Base::Own,
                );
                let fused = cfg!(feature = "recurrent-gates-fused");
                push(
                    Group::Recurrent,
                    SpecLayout::RowBlocks,
                    vec![m.alpha],
                    32,
                    w,
                    false,
                    if fused { Base::Pair(m.beta) } else { Base::Own },
                );
                push(
                    Group::Recurrent,
                    SpecLayout::RowBlocks,
                    vec![m.beta],
                    32,
                    w,
                    true,
                    if fused { Base::Skip } else { Base::Own },
                );
                push(
                    Group::Recurrent,
                    SpecLayout::RowBlocks,
                    vec![m.output],
                    4096,
                    w,
                    true,
                    Base::Own,
                );
            }
            BoundMixer::Attention { weights: m, .. } => {
                push(
                    Group::Attention,
                    SpecLayout::RowBlocks,
                    vec![m.query_gate],
                    8192,
                    w,
                    false,
                    Base::Own,
                );
                push(
                    Group::Attention,
                    SpecLayout::RowBlocks,
                    vec![m.key],
                    1024,
                    w,
                    false,
                    Base::Own,
                );
                push(
                    Group::Attention,
                    SpecLayout::RowBlocks,
                    vec![m.value],
                    1024,
                    w,
                    true,
                    Base::Own,
                );
                push(
                    Group::Attention,
                    SpecLayout::RowBlocks,
                    vec![m.output],
                    4096,
                    w,
                    true,
                    Base::Own,
                );
            }
        }
        push(
            Group::GateUp,
            SpecLayout::GateUp,
            vec![layer.ffn_gate, layer.ffn_up],
            12_288,
            w,
            true,
            Base::Own,
        );
        push(
            Group::Down,
            SpecLayout::DownTile,
            vec![layer.ffn_down],
            4096,
            12_288,
            true,
            Base::Own,
        );
    }
    let high = model.bindings.output;
    let low = Slice {
        byte_offset: high.byte_offset + HIGH_BYTES,
        ..high
    };
    push(
        Group::Vocabulary,
        SpecLayout::Vocab,
        vec![high, low],
        248_320,
        w,
        true,
        Base::Own,
    );
    all
}

pub(super) struct Rig {
    pub(super) model: NativeModel,
    _scratch: OwnedMetal,
    handles: Vec<*const c_void>,
    s: usize,
    pub(super) items: Vec<Item>,
}

impl Rig {
    pub(super) fn load() -> Self {
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let len = file.metadata().unwrap().len();
        let model = NativeModel::load(BufReader::new(file), len, 32).unwrap();
        let scratch = object(
            unsafe { lwie_metal_shared_buffer(model.device.0, SCRATCH) },
            "No scratch",
        )
        .unwrap();
        let mut handles = model.handles.clone();
        let s = handles.len();
        handles.push(scratch.0);
        let items = items(&model);
        let mut rig = Self {
            model,
            _scratch: scratch,
            handles,
            s,
            items,
        };
        rig.fill_inputs(0x9E37_79B9_7F4A_7C15, 2.0);
        rig
    }

    pub(super) fn bytes(&mut self, at: usize, len: usize) -> &mut [u8] {
        let raw = unsafe { lwie_metal_buffer_range(self.handles[self.s], at, len) };
        unsafe { slice::from_raw_parts_mut(raw, len) }
    }

    pub(super) fn fill_inputs(&mut self, mut seed: u64, amplitude: f32) {
        let x = self.bytes(X_AT, MAX_N * X_STRIDE * 4);
        for value in x.chunks_exact_mut(4) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Uniform in [-amplitude, amplitude) with a full 24-bit mantissa spread.
            let v = (((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * amplitude;
            value.copy_from_slice(&v.to_le_bytes());
        }
        self.bytes(EXACT_AT, 16).copy_from_slice(&[0xff; 16]); // NaN: score every vocabulary row
    }

    pub(super) fn at(&self, byte_offset: usize) -> Slice {
        Slice {
            buffer: self.s,
            byte_offset,
        }
    }

    pub(super) fn time(&self, f: impl FnOnce(&mut MetalEncoder) -> io::Result<()>) -> f64 {
        let command = Pending::begin(&self.model.queue).unwrap();
        {
            let mut e = unsafe {
                MetalEncoder::new(command.encoder.0, &self.model.pipelines, &self.handles).unwrap()
            };
            f(&mut e).unwrap();
        }
        command.finish_timed().unwrap()
    }

    /// Today's single-position kernel for column `n`, written to `out`.
    fn single(&self, e: &mut MetalEncoder, item: &Item, n: usize, out: usize) -> io::Result<()> {
        let x = self.at(X_AT + n * X_STRIDE * 4);
        let y = self.at(out + n * Y_STRIDE * 4);
        let mut params = [0u8; 8];
        params[..4].copy_from_slice(&item.rows.to_le_bytes());
        params[4..].copy_from_slice(&(item.columns / 32).to_le_bytes());
        let w = &item.weights;
        match item.layout {
            SpecLayout::RowBlocks => e.dispatch(
                Kernel::Q8MatVec,
                item.rows / 4,
                128,
                &[w[0], x, y],
                Some((3, &params)),
            ),
            SpecLayout::GateUp => e.dispatch(
                Kernel::FfnGateUp,
                item.rows / 4,
                128,
                &[w[0], w[1], x, y],
                Some((4, &params)),
            ),
            SpecLayout::DownTile => e.dispatch(
                Kernel::FfnDownTile,
                item.rows / 16,
                128,
                &[w[0], x, y],
                None,
            ),
            SpecLayout::Vocab => e.dispatch(
                Kernel::VocabExactKept,
                item.rows / 4,
                128,
                &[w[0], w[1], x, self.at(BOUNDS_AT), self.at(EXACT_AT), y],
                None,
            ),
        }
    }

    /// The single-position step as the engine launches it (column 0).
    pub(super) fn base(&self, e: &mut MetalEncoder, item: &Item) -> io::Result<()> {
        match item.base {
            Base::Own => self.single(e, item, 0, REF_AT)?,
            #[cfg(feature = "recurrent-gates-fused")]
            Base::Pair(beta) => e.dispatch(
                Kernel::RecurrentGatePair,
                16,
                128,
                &[
                    item.weights[0],
                    beta,
                    self.at(X_AT),
                    self.at(REF_AT),
                    self.at(REF_AT + 128),
                ],
                None,
            )?,
            #[cfg(not(feature = "recurrent-gates-fused"))]
            Base::Pair(_) => unreachable!(),
            Base::Skip => {}
        }
        if item.barrier {
            e.buffer_barrier()?;
        }
        Ok(())
    }

    /// Whether `shape` covers the item's rows for `n` positions.
    fn covers(item: &Item, n: usize, shape: Shape) -> bool {
        shape.hold <= 1
            && n % shape.split as usize == 0
            && shape.simds % shape.split == 0
            && item.rows % shape.rows_per_group() == 0
    }

    fn projection(item: &Item, width: SpecWidth) -> Projection {
        Projection {
            layout: item.layout,
            width,
            rows: item.rows,
            columns: item.columns,
            x_stride: X_STRIDE as u32,
            y_stride: Y_STRIDE as u32,
        }
    }

    pub(super) fn table(
        &self,
        e: &mut MetalEncoder,
        item: &Item,
        width: SpecWidth,
    ) -> io::Result<()> {
        Self::projection(item, width).encode(e, &item.weights, self.at(X_AT), self.at(Y_AT))?;
        if item.barrier {
            e.buffer_barrier()?;
        }
        Ok(())
    }

    fn variant(
        &self,
        e: &mut MetalEncoder,
        item: &Item,
        pipeline: &OwnedMetal,
        shape: Shape,
    ) -> io::Result<()> {
        let mut params = [0u8; 16];
        for (i, v) in [
            item.rows,
            item.columns / 32,
            X_STRIDE as u32,
            Y_STRIDE as u32,
        ]
        .into_iter()
        .enumerate()
        {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut buffers = item.weights.clone();
        buffers.extend([self.at(X_AT), self.at(Y_AT)]);
        e.dispatch_raw(
            pipeline,
            item.rows / shape.rows_per_group(),
            shape.threads(),
            &buffers,
            &params,
        )?;
        if item.barrier {
            e.buffer_barrier()?;
        }
        Ok(())
    }

    /// Compare columns 0..n of Y with the single-position references.
    fn mismatches(&mut self, item: &Item, n: usize) -> usize {
        let rows = item.rows as usize;
        let mut bad = 0;
        for c in 0..n {
            let reference = self.bytes(REF_AT + c * Y_STRIDE * 4, rows * 4).to_vec();
            let got = self.bytes(Y_AT + c * Y_STRIDE * 4, rows * 4);
            bad += reference
                .chunks_exact(4)
                .zip(got.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
        }
        bad
    }

    pub(super) fn references(&mut self, item: &Item, n: usize) {
        self.time(|e| {
            for c in 0..n {
                self.single(e, item, c, REF_AT)?;
            }
            Ok(())
        });
    }

    pub(super) fn poison_output(&mut self, item: &Item, n: usize) {
        for c in 0..n {
            self.bytes(Y_AT + c * Y_STRIDE * 4, item.rows as usize * 4)
                .fill(0x7f);
        }
    }
}

#[test]
#[ignore = "loads OmniCoder and runs every projection on the GPU; requires exclusive machine access"]
fn every_column_of_every_projection_matches_the_single_position_kernel_bit_for_bit() {
    let mut rig = Rig::load();
    let items = std::mem::take(&mut rig.items);
    let mut checked = 0;
    let mut failures = Vec::new();
    // Activations of ordinary size, then tiny and large ones to reach SiLU's tails.
    let rounds = [
        (0x9E37_79B9_7F4A_7C15_u64, 2.0),
        (0xD1B5_4A32_D192_ED03, 2.0),
        (0x2545_F491_4F6C_DD1D, 0.05),
        (0x5851_F42D_4C95_7F2D, 30.0),
    ];
    for (round, (seed, amplitude)) in rounds.into_iter().enumerate() {
        rig.fill_inputs(seed, amplitude);
        for item in &items {
            rig.references(item, TABLE_N);
            for width in SpecWidth::ALL {
                let n = width.positions();
                rig.poison_output(item, n);
                rig.time(|e| rig.table(e, item, width));
                let bad = rig.mismatches(item, n);
                if bad != 0 {
                    failures.push(format!(
                        "round {round}: {:?} {}x{} N={n}: {bad} values differ",
                        item.layout, item.rows, item.columns
                    ));
                }
                checked += item.rows as usize * n;
            }
        }
    }
    println!("SPEC_EXACT values={checked} failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

pub(super) fn stats(times: &mut [f64]) -> (f64, f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0], times[times.len() - 1])
}

/// Kinds of pass timed per group: today's kernels, a table instance, or an
/// experimental instantiation with N positions, R rows per SIMD group and hold mode H.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Pass {
    Base,
    Table(usize),
    Raw(usize, Shape),
}

fn list<T: std::str::FromStr>(name: &str, default: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    let text = env::var(name).unwrap_or_else(|_| default.into());
    text.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

/// Environment: LWIE_SPEC_ROUNDS (timed rounds, default 9, after 2 warm-ups);
/// LWIE_SPEC_SWEEP, experimental R:H[:S[:G]] shapes (rows per SIMD group, hold
/// mode, SIMD groups per threadgroup, position groups) such as `2:0,8:1,2:0:8:2`; LWIE_SPEC_NS,
/// the N of those variants; LWIE_SPEC_TABLE=0 to time only today's kernels and
/// the variants; LWIE_SPEC_PROBE, `NO_X` and/or `NO_W` defined in the variants'
/// library (diagnostic: their results are not checked).
#[test]
#[ignore = "loads OmniCoder and times every projection in place; requires exclusive machine access"]
fn measure_multi_position_projections_in_place() {
    let mut rig = Rig::load();
    let items = std::mem::take(&mut rig.items);
    let rounds: usize = list("LWIE_SPEC_ROUNDS", "9")[0];
    let sweep: Vec<Shape> = list::<String>("LWIE_SPEC_SWEEP", "")
        .iter()
        .map(|text| {
            let parts: Vec<u32> = text.split(':').map(|v| v.parse().unwrap()).collect();
            Shape::new(
                parts[0],
                parts[1],
                parts.get(2).copied().unwrap_or(4),
                parts.get(3).copied().unwrap_or(1),
            )
        })
        .collect();
    let width = |n: usize| SpecWidth::ALL.into_iter().find(|w| w.positions() == n);
    let sweep_n: Vec<usize> = list("LWIE_SPEC_NS", "1,2,4,8,16");
    let probes: Vec<String> = list("LWIE_SPEC_PROBE", "");
    let table = env::var("LWIE_SPEC_TABLE").as_deref() != Ok("0");

    let mut names = Vec::new();
    let mut source = String::new();
    for probe in &probes {
        source.push_str(&format!("#define LWIE_SPEC_PROBE_{probe} 1\n"));
    }
    source.push_str(SPEC_SOURCE);
    let mut keys = Vec::new();
    for layout in SpecLayout::ALL {
        for &n in &sweep_n {
            for &var in sweep.iter().filter(|v| n % v.split as usize == 0) {
                // One instantiation per template shape; one pipeline per launch width.
                let name = format!(
                    "x_{}_{n}_{}_{}_{}",
                    layout.index(),
                    var.rows,
                    var.hold,
                    var.split
                );
                if !names.iter().any(|(known, _)| *known == name) {
                    source.push_str(&instance(&name, layout, n, var));
                }
                names.push((name, var.threads()));
                keys.push((layout.index(), n, var));
            }
        }
    }
    let (_library, pipelines) =
        unsafe { raw::library(rig.model.device.0, &source, &names).unwrap() };
    let raw_pipelines: HashMap<_, &OwnedMetal> = keys
        .into_iter()
        .zip(pipelines.iter())
        .filter_map(|(key, p)| p.as_ref().map(|p| (key, p)))
        .collect();
    let fits = |item: &Item, n: usize, var: Shape| {
        raw_pipelines.contains_key(&(item.layout.index(), n, var)) && Rig::covers(item, n, var)
    };
    // Every experimental instantiation is checked bit for bit before it is timed.
    let mut shapes = Vec::new();
    for item in items.iter().filter(|_| probes.is_empty()) {
        let shape = (item.layout, item.rows, item.columns);
        if shapes.contains(&shape) {
            continue;
        }
        shapes.push(shape);
        rig.references(item, TABLE_N);
        for &n in &sweep_n {
            for &var in sweep.iter().filter(|&&v| fits(item, n, v)) {
                rig.poison_output(item, n);
                let p = raw_pipelines[&(item.layout.index(), n, var)];
                rig.time(|e| rig.variant(e, item, p, var));
                let bad = rig.mismatches(item, n);
                println!(
                    "SPEC_VARIANT_EXACT layout={:?} item={}x{} n={n} shape={var:?} differing={bad}",
                    item.layout, item.rows, item.columns
                );
            }
        }
    }

    let mut passes = vec![Pass::Base];
    if table {
        passes.extend(SpecWidth::ALL.map(|w| Pass::Table(w.positions())));
    }
    for &n in &sweep_n {
        for &var in sweep.iter().filter(|v| n % v.split as usize == 0) {
            passes.push(Pass::Raw(n, var));
        }
    }
    let encode = |rig: &Rig,
                  e: &mut MetalEncoder,
                  pass: Pass,
                  group: Option<Group>|
     -> io::Result<()> {
        for item in items.iter().filter(|i| group.is_none_or(|g| i.group == g)) {
            match pass {
                Pass::Base => rig.base(e, item)?,
                Pass::Table(n) => rig.table(e, item, width(n).unwrap())?,
                Pass::Raw(n, var) => {
                    // A shape the variant cannot cover falls back to the table's instance.
                    if fits(item, n, var) {
                        rig.variant(e, item, raw_pipelines[&(item.layout.index(), n, var)], var)?;
                    } else if let Some(w) = width(n) {
                        rig.table(e, item, w)?;
                    } else {
                        rig.base(e, item)?;
                    }
                }
            }
        }
        Ok(())
    };

    let mut times: HashMap<(Pass, Option<Group>), Vec<f64>> = HashMap::new();
    let scopes: Vec<Option<Group>> = GROUPS.iter().copied().map(Some).chain([None]).collect();
    for round in 0..rounds + 2 {
        let mut order = passes.clone();
        order.rotate_left(round % passes.len());
        if round % 2 == 1 {
            order.reverse();
        }
        for &pass in &order {
            for &scope in &scopes {
                let t = rig.time(|e| encode(&rig, e, pass, scope));
                if round >= 2 {
                    times.entry((pass, scope)).or_default().push(t * 1e3);
                }
            }
        }
    }

    let base_total = stats(&mut times.get(&(Pass::Base, None)).unwrap().clone()).0;
    for &pass in &passes {
        let n = match pass {
            Pass::Base => 1,
            Pass::Table(n) | Pass::Raw(n, _) => n,
        };
        for &scope in &scopes {
            let (median, min, max) = stats(times.get_mut(&(pass, scope)).unwrap());
            let fma: f64 = items
                .iter()
                .filter(|i| scope.is_none_or(|g| i.group == g))
                .map(|i| i.fma(n))
                .sum();
            let bytes: f64 = items
                .iter()
                .filter(|i| scope.is_none_or(|g| i.group == g))
                .map(Item::weight_bytes)
                .sum();
            let ratio = if scope.is_none() {
                median / base_total
            } else {
                f64::NAN
            };
            println!("SPEC_TIME pass={pass:?} scope={scope:?} n={n} median_ms={median:.3} min_ms={min:.3} max_ms={max:.3} \
                ratio_total={ratio:.3} tfma_s={:.3} weight_gb_s={:.1}", fma / median / 1e9, bytes / median / 1e6);
        }
    }
}

#[cfg(feature = "sequences")]
#[test]
#[ignore = "requires OmniCoder on Metal and exclusive machine access"]
fn plain_pairs_reuse_layer_zero_outputs_and_survive_prefill_reuse() {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let block = crate::prefill::min_prompt().max(64);
    let mut model = NativeModel::load_sequences(BufReader::new(file), len, block + 32, 2).unwrap();
    model.enable_speculation().unwrap();
    model.allocate_blocked_prefill(None).unwrap();
    assert!(
        model
            .blocked_prefill
            .as_ref()
            .unwrap()
            .first_projection
            .is_some(),
        "A fresh pair owns its first projection cache"
    );
    let pairs = [
        [42, 99],
        [99, 42],
        [42, 311],
        [311, 311],
        [99, 42],
        [42, 99],
    ];
    let drive = |model: &mut NativeModel| {
        let mut results = Vec::new();
        for (i, [a, b]) in pairs.into_iter().enumerate() {
            if i == 4 {
                model.set_blocked_prefill(true).unwrap();
                model.select(0).unwrap();
                model.greedy(&vec![42; block]).unwrap();
            }
            results.push(model.step_sequences(&[(0, a), (1, b)]).unwrap());
            if let Some(cache) = model
                .blocked_prefill
                .as_ref()
                .and_then(|b| b.first_projection.as_ref())
            {
                if i == 1 {
                    assert!(
                        cache.contains(42) && cache.contains(99),
                        "both cold rows must be reusable"
                    );
                }
                if i == 4 {
                    assert!(
                        !cache.contains(311),
                        "prefill must invalidate every previous slot"
                    );
                }
            }
        }
        results
    };
    model.blocked_prefill.as_mut().unwrap().first_projection = None;
    let baseline = drive(&mut model);
    assert_eq!(model.pair_optimization_counts(), (0, 0, 0));
    model.reset_sequence(0).unwrap();
    model.reset_sequence(1).unwrap();
    model.blocked_prefill.as_mut().unwrap().first_projection = Some(Box::default());
    let allocated = model.metal_allocated_bytes();
    assert_eq!(drive(&mut model), baseline);
    assert_eq!(model.metal_allocated_bytes(), allocated);
    let (hits, saves, screened) = model.pair_optimization_counts();
    assert_eq!((hits + saves, screened), (pairs.len(), 0));
    assert!(hits > 0 && saves > 0);
    println!(
        "FIRST_CACHE_METAL_BYTES baseline={allocated} candidate={}",
        model.metal_allocated_bytes()
    );
}

#[test]
#[ignore = "requires OmniCoder on Metal and exclusive machine access"]
fn fused_plain_gate_projections_preserve_alpha_and_beta_bits() {
    let mut rig = Rig::load();
    let gates: Vec<_> = rig
        .model
        .bindings
        .layers()
        .iter()
        .filter_map(|layer| match &layer.mixer {
            BoundMixer::Recurrent { weights, .. } => Some((weights.alpha, weights.beta)),
            _ => None,
        })
        .collect();
    let shape = Projection {
        layout: SpecLayout::RowBlocks,
        width: SpecWidth::Two,
        rows: 32,
        columns: 4096,
        x_stride: 4096,
        y_stride: 64,
    };
    for (seed, amplitude) in [(0x1245, 0.05), (0x4213, 2.0), (0x6528, 30.0)] {
        rig.fill_inputs(seed, amplitude);
        for (i, &(alpha, beta)) in gates.iter().enumerate() {
            rig.time(|e| {
                shape.encode(e, &[alpha], rig.at(X_AT), rig.at(REF_AT))?;
                shape.encode(e, &[beta], rig.at(X_AT), rig.at(REF_AT + 4096))?;
                Ok(())
            });
            rig.bytes(Y_AT, 8192).fill(0x7f);
            rig.time(|e| {
                e.dispatch(
                    Kernel::SpecRankPair,
                    64,
                    32,
                    &[alpha, beta, rig.at(X_AT), rig.at(Y_AT), rig.at(Y_AT + 4096)],
                    Some((5, &shape.params_bytes())),
                )
            });
            for offset in [0, 256, 4096, 4352] {
                let expected = rig.bytes(REF_AT + offset, 128).to_vec();
                assert_eq!(
                    rig.bytes(Y_AT + offset, 128),
                    expected,
                    "Recurrent layer {i}, offset {offset}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires OmniCoder on Metal and exclusive machine access"]
fn greedy_pair_keeps_both_winners_and_exact_scores() {
    let mut rig = Rig::load();
    let item = rig.items.pop().unwrap();
    check_greedy_group(&mut rig, &item, SpecWidth::Two, 2);
}

#[cfg(feature = "sequences")]
#[test]
#[ignore = "requires OmniCoder on Metal and exclusive machine access"]
fn greedy_verdicts_keep_live_winners_and_exact_scores() {
    // All widths share one model and the same scratch, like consecutive passes.
    let mut rig = Rig::load();
    let item = rig.items.pop().unwrap();
    for live in 3..=8 {
        let width = crate::speculate::width_for(live).unwrap();
        check_greedy_group(&mut rig, &item, width, live);
    }
}

/// Check all retained scores against dense projection at the same width.
/// Ties and a single unsafe live column force every row to be evaluated.
fn check_greedy_group(rig: &mut Rig, item: &Item, width: SpecWidth, live: usize) {
    use crate::output::reference_greedy;
    let shape = Projection {
        layout: SpecLayout::Vocab,
        width,
        rows: Y_STRIDE as u32,
        columns: 4096,
        x_stride: 4096,
        y_stride: Y_STRIDE as u32,
    };
    let bytes = 4 * Y_STRIDE;
    let floats = |data: &[u8]| {
        data.chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    for case in 0..5 {
        rig.fill_inputs(0x9e37 + case, 1.0);
        match case {
            0 => rig.bytes(0, live * 4096 * 4).fill(0),
            1 => rig
                .bytes((live - 1) * 4096 * 4, 4)
                .copy_from_slice(&100_000.0f32.to_le_bytes()),
            4 => rig.bytes(0, 4096 * 4).fill(0),
            _ => {}
        }
        rig.time(|e| {
            shape.encode(e, &item.weights, rig.at(0), rig.at(REF_AT))?;
            e.buffer_barrier()?;
            #[cfg(feature = "sequences")]
            if width != SpecWidth::Two {
                return crate::speculate::greedy_verdict(
                    e,
                    item.weights[0],
                    rig.model.bindings.vocab_prune.unwrap(),
                    rig.at(0),
                    rig.at(Y_AT),
                    rig.at(Y_AT + 8 * bytes),
                    rig.at(Y_AT + 9 * bytes),
                    rig.at(Y_AT + 10 * bytes),
                    live,
                );
            }
            crate::speculate::greedy_pair(
                e,
                item.weights[0],
                rig.model.bindings.vocab_prune.unwrap(),
                rig.at(0),
                rig.at(Y_AT),
                rig.at(Y_AT + 8 * bytes),
                rig.at(Y_AT + 9 * bytes),
            )
        });
        let mut discarded = 0;
        for i in 0..live {
            let dense = floats(rig.bytes(REF_AT + i * bytes, bytes));
            let kept = floats(rig.bytes(Y_AT + i * bytes, bytes));
            let winner = reference_greedy(&dense).unwrap();
            let id = u32::from_le_bytes(rig.bytes(Y_AT + 9 * bytes + i * 4, 4).try_into().unwrap());
            assert_eq!(id, winner);
            assert_eq!(reference_greedy(&kept), Some(winner));
            for (&score, &actual) in dense.iter().zip(&kept) {
                if actual == f32::NEG_INFINITY {
                    assert!(case >= 2 && score < dense[winner as usize]);
                    discarded += 1;
                } else {
                    assert_eq!(score.to_bits(), actual.to_bits());
                }
            }
        }
        if case == 4 && width == SpecWidth::Eight {
            // Column zero is tied across every row. Other columns still prune independently.
            assert!(discarded > 0);
        }
    }
}
