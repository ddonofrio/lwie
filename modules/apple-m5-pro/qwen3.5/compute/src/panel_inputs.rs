//! The feed-forward products that pass their FP16 plane in panels of 64 positions
//! (`PromptForms::panel_inputs`), and the check that they leave the bits of the usual ones.
//! They hold their operands in another order, so how the system's library maps a result to
//! lanes, or orders its sums, could tell them apart. They serve only where it does not.
use super::{entry, lwie_metal_dispatch, Binding, Kernel, OwnedMetal, Pipelines};
use std::{ffi::c_void, mem::size_of, slice};

extern "C" {
    fn lwie_metal_shared_buffer(device: *const c_void, len: usize) -> *const c_void;
    fn lwie_metal_buffer_range(buffer: *const c_void, offset: usize, len: usize) -> *mut u8;
    fn lwie_metal_begin(queue: *const c_void, concurrent: i32, cb: *mut *const c_void, ce: *mut *const c_void) -> i32;
    fn lwie_metal_end(encoder: *const c_void);
    fn lwie_metal_submit(command: *const c_void, error: *mut u8, capacity: usize) -> i32;
}

/// The up product that writes the plane, and the down products that read it.
pub(super) const KERNELS: [Kernel; 3] = [Kernel::PrefillPanelUp, Kernel::PrefillPanelDown, Kernel::PrefillPanelDownAdded];
const SOURCE: &str = include_str!("prefill_panel_inputs.metal");

/// Rows and positions of the products of the check: two tiles each way.
const SIDE: usize = 128;
/// Inputs of the two products, those of the served ones.
const UP: usize = crate::qwen35::WIDTH as usize;
const DOWN: usize = crate::qwen35::FFN as usize;
const HALVES: usize = SIDE * DOWN * size_of::<u16>();
const FLOATS: usize = SIDE * SIDE * size_of::<f32>();
/// Where each plane starts in the buffer of the check, and its length.
const WEIGHTS: usize = 0;
const INPUT: usize = WEIGHTS + HALVES;
const PANELS: usize = INPUT + HALVES;
const GATE: usize = PANELS + HALVES;
const RESULTS: usize = GATE + FLOATS;
const LENGTH: usize = RESULTS + 5 * FLOATS;

/// Where a plane in panels holds `column` at `position`, for `columns` in all.
fn panel_index(position: usize, column: usize, columns: usize) -> usize {
    position / 64 * 64 * columns + column * 64 + position % 64
}

impl Pipelines {
    /// Compile the three kernels and check them against the usual ones, in some milliseconds.
    ///
    /// # Safety
    /// The caller must pass the live device and its queue.
    pub(crate) unsafe fn try_enable_panel_inputs(&mut self, device: *const c_void, queue: *const c_void) {
        if self.panel_checked { return; }
        self.panel_checked = true;
        self.panel_inputs = unsafe { self.panel_kernels(device, queue, SOURCE) };
    }

    pub(crate) fn supports_panel_inputs(&self) -> bool { self.panel_inputs.is_some() }

    /// The kernels of `source`, if they leave the bits of the usual ones.
    unsafe fn panel_kernels(&self, device: *const c_void, queue: *const c_void, source: &str) -> Option<[OwnedMetal; 3]> {
        if self.cooperative_up() != Some(true) { return None; }
        let compile = |kernel| unsafe { Self::compile_alone(device, source, entry(kernel), 64) };
        let [up, down, added] = KERNELS;
        let kernels = [compile(up)?, compile(down)?, compile(added)?];
        unsafe { self.panels_agree(device, queue, &kernels) }.then_some(kernels)
    }

    unsafe fn panels_agree(&self, device: *const c_void, queue: *const c_void, panels: &[OwnedMetal; 3]) -> bool {
        let buffer = OwnedMetal(unsafe { lwie_metal_shared_buffer(device, LENGTH) });
        if buffer.0.is_null() { return false; }
        let bytes = unsafe { lwie_metal_buffer_range(buffer.0, 0, LENGTH) };
        if bytes.is_null() { return false; }

        // SAFETY: the planes lie apart in the buffer, no command uses it yet, and a Metal
        // buffer is aligned to its page.
        unsafe {
            bytes.write_bytes(0, LENGTH);
            let halves = |at: usize| slice::from_raw_parts_mut(bytes.add(at).cast::<u16>(), SIDE * DOWN);
            let floats = |at: usize| slice::from_raw_parts_mut(bytes.add(at).cast::<f32>(), SIDE * SIDE);
            let mut random = 0x9E37_79B9_u32;
            let mut next = || {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                random
            };
            // Both signs and seven exponents below 1, so that another order of sums rounds otherwise.
            let mut half = || { let bits = next(); (bits & 0x83FF) as u16 | ((8 + (bits >> 20) % 7) << 10) as u16 };
            halves(WEIGHTS).fill_with(&mut half);
            let (input, plane) = (halves(INPUT), halves(PANELS));
            input.fill_with(&mut half);
            for (position, row) in input.chunks_exact(DOWN).enumerate() {
                for (column, &value) in row.iter().enumerate() { plane[panel_index(position, column, DOWN)] = value; }
            }
            // The gate, and what the added product finds in its output.
            floats(GATE).fill_with(|| (next() >> 8) as f32 / (1 << 20) as f32 - 8.0);
            floats(RESULTS + 4 * FLOATS).copy_from_slice(floats(GATE));
        }

        let args = |inputs: usize| [SIDE, inputs / 32, inputs, SIDE, SIDE / 32].map(|v| v as u32);
        let result = |index: usize| RESULTS + index * FLOATS;
        let [up, down] = [Kernel::PrefillHalfUp, Kernel::PrefillHalfTile64].map(|kernel| self.get(kernel));
        let done = unsafe {
            run(queue, buffer.0, &[
                (up, &[WEIGHTS, INPUT, GATE, result(0)], args(UP)),
                (panels[0].0, &[WEIGHTS, INPUT, GATE, result(1)], args(UP)),
                (down, &[WEIGHTS, INPUT, result(2)], args(DOWN)),
                (panels[1].0, &[WEIGHTS, PANELS, result(3)], args(DOWN)),
                (panels[2].0, &[WEIGHTS, PANELS, result(4)], args(DOWN)),
            ])
        };
        if !done { return false; }

        // SAFETY: the command has ended.
        let halves = |index: usize| unsafe { slice::from_raw_parts(bytes.add(result(index)).cast::<u16>(), SIDE * SIDE) };
        let floats = |at: usize| unsafe { slice::from_raw_parts(bytes.add(at).cast::<f32>(), SIDE * SIDE) };
        let (usual, plane) = (halves(0), halves(1));
        let (product, held) = (floats(result(2)), floats(GATE));
        // A product that did not run would leave zeros in both.
        usual.iter().any(|&v| v != 0) && product.iter().any(|&v| v != 0.0)
            && usual.iter().enumerate().all(|(i, &v)| v == plane[panel_index(i / SIDE, i % SIDE, SIDE)])
            && product.iter().zip(floats(result(3))).all(|(a, b)| a.to_bits() == b.to_bits())
            && product.iter().zip(held).zip(floats(result(4))).all(|((a, held), b)| (held + a).to_bits() == b.to_bits())
    }
}

/// Run each kernel over the four tiles of the check, with its planes and its shape.
unsafe fn run(queue: *const c_void, buffer: *const c_void, kernels: &[(*const c_void, &[usize], [u32; 5])]) -> bool {
    let (mut command, mut encoder) = (OwnedMetal(std::ptr::null()), OwnedMetal(std::ptr::null()));
    if unsafe { lwie_metal_begin(queue, 0, &mut command.0, &mut encoder.0) } != 0 { return false; }
    let encoded = kernels.iter().all(|(pipeline, planes, args)| {
        let bindings: Vec<_> = planes.iter().map(|&offset| Binding { buffer, offset }).collect();
        !pipeline.is_null() && unsafe {
            lwie_metal_dispatch(encoder.0, *pipeline, (SIDE / 64 * (SIDE / 64)) as u32, 64, bindings.as_ptr(), bindings.len(),
                args.as_ptr().cast(), size_of_val(args)) == 0
        }
    });
    unsafe { lwie_metal_end(encoder.0) };
    let mut error = [0; 1024];
    encoded && unsafe { lwie_metal_submit(command.0, error.as_mut_ptr(), error.len()) } == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panel_holds_each_value_once_and_its_positions_side_by_side() {
        let mut held: Vec<_> = (0..SIDE).flat_map(|p| (0..96).map(move |c| panel_index(p, c, 96))).collect();
        assert_eq!((panel_index(0, 1, 96), panel_index(1, 0, 96), panel_index(64, 0, 96)), (64, 1, 64 * 96));
        held.sort_unstable();
        assert!(held.into_iter().eq(0..SIDE * 96));
    }

    #[test]
    #[ignore = "requires an M5 Pro and exclusive GPU access"]
    fn panel_kernels_serve_only_with_the_bits_of_the_usual_ones() {
        extern "C" {
            fn lwie_metal_device() -> *const c_void;
            fn lwie_metal_queue(device: *const c_void) -> *const c_void;
        }
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        let queue = OwnedMetal(unsafe { lwie_metal_queue(device.0) });
        let mut pipelines = unsafe { Pipelines::compile(device.0) }.unwrap();
        unsafe { pipelines.try_enable_half_prefill(device.0, queue.0, false) };
        let begin = std::time::Instant::now();
        unsafe { pipelines.try_enable_panel_inputs(device.0, queue.0) };
        println!("PANEL_CHECK ms={:.2}", begin.elapsed().as_secs_f64() * 1e3);
        assert!(pipelines.supports_panel_inputs());
        // A fault in each kernel alone: its gate, its input and its residual.
        for (usual, fault) in [("(pos + at[0]) * ys + row + at[1]", "(pos + at[1]) * ys + row + at[0]"),
            ("auto A = tensor(x + pos * xs,", "auto A = tensor(x,"), ("+ row + at[0]] + accum[i]", "+ row + at[0]] - accum[i]")]
        {
            assert_eq!(SOURCE.matches(usual).count(), 1, "{usual}");
            let source = SOURCE.replace(usual, fault);
            assert!(unsafe { pipelines.panel_kernels(device.0, queue.0, &source) }.is_none(), "{fault}");
        }
    }
}
