use lwie_qwen4_metal::dense::{Layout, Part};
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::memory::{extent_bytes, Limits, Parts, Plan, ALL_EXPERTS, EXPERT_BYTES, EXTENT_TOKENS};
use lwie_qwen4_metal::metal::{footprint, memory_use, Buffer, Pipeline};
use lwie_qwen4_metal::model::Model;
use lwie_qwen4_metal::qwen4::{self, EXPERTS, LAYERS};
use std::error::Error;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Slots that share a buffer.
const CHUNK: usize = 32;
const SLOT: usize = EXPERT_BYTES as usize;
const READERS: usize = 16;
const LONGEST_WAIT: Duration = Duration::from_secs(30);

/// Each group sums 1 MiB. Without the sum the compiler could leave out the reads.
const READ: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void read_all(device const uint4 *words [[buffer(0)]], device uint *sums [[buffer(1)]],
                     uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = lane; i < 65536; i += 256) sum += words[group * 65536 + i];
    sums[lane] = sum.x + sum.y + sum.z + sum.w;
}";
const READ_BYTES: usize = 1 << 20;
const READ_THREADS: usize = 256;

pub fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let path = arguments.next().ok_or("Pass the first file of the model")?;
    let (mut context, mut slots, mut seconds) = (0_u64, None, 600);
    let mut fill = Fill::default();
    while let Some(option) = arguments.next() {
        let value: u64 = arguments.next().ok_or_else(|| format!("{option} needs a number"))?.parse()?;
        match option.as_str() {
            "--context" => context = value,
            "--slots" => slots = Some(value),
            "--seconds" => seconds = value,
            "--step" => fill.step = Some(value.max(1) as usize),
            "--free" => fill.free = Some(value * 1_000_000),
            _ => return Err(format!("Unknown option {option}").into()),
        }
    }

    let swap = swap_used()?;
    let start = Instant::now();
    let directory = gguf::open(Path::new(&path))?;
    let dense = Layout::new(&qwen4::bind(&directory)?.trunk).total();
    let plan = Plan::new(Limits::default(), Parts::planned(dense))?;
    let model = Model::load(directory, plan)?;
    println!("# load {:.2} s", start.elapsed().as_secs_f64());
    let dense: u64 = Part::ALL.iter().map(|&part| {
        let bytes = model.dense.buffer(part).length() as u64;
        println!("# dense {:<10} {bytes:>12}", part.name());
        bytes
    }).sum();
    let mut held = Held { buffers: Vec::new(), bytes: dense };
    held.report("load", &model)?;

    for (name, bytes) in plan.parts.named() {
        // The dense weights are loaded, and the process takes its own part.
        if !matches!(name, "dense" | "process") {
            held.add(&model, bytes as usize)?;
            held.report(name, &model)?;
        }
    }
    for _ in 0..context.div_ceil(EXTENT_TOKENS) {
        held.add(&model, extent_bytes() as usize)?;
    }
    held.report("key_values", &model)?;
    let slots = slots.unwrap_or(plan.slots(context)).min(ALL_EXPERTS) as usize;
    let read = model.device.library(READ, &[])?.pipeline("read_all", READ_THREADS)?;
    let filled = Instant::now();
    let done = AtomicBool::new(false);
    println!("fill_ms\tpressure\tswap\town_compressed\tfree\tfiles\tcompressor\tswapped_out");
    let store = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if let (Ok(pressure), Ok(swap), Ok(now)) = (pressure(), swap_used(), memory_use()) {
                    println!("{}\t{pressure}\t{swap}\t{}\t{}\t{}\t{}\t{}", filled.elapsed().as_millis(),
                        now.compressed, now.free, now.files, now.compressor, now.swapped_out);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        let store = store(&model, slots, &fill, &read);
        done.store(true, Ordering::Relaxed);
        store
    })?;
    println!("# after the fill: {:?}", memory_use()?);
    println!("# store {slots} slots in {:.2} s", filled.elapsed().as_secs_f64());
    held.bytes += (slots * SLOT) as u64;
    held.report("store", &model)?;

    let limit = plan.limits.ceiling - plan.limits.image_reserve;
    println!("second\tfootprint\tdevice\tpressure\tswap\tread_ms\twall_ms");
    let start = Instant::now();
    for second in 0..=seconds {
        std::thread::sleep(Duration::from_secs(second).saturating_sub(start.elapsed()));
        let (busy, wall) = read_store(&model, &read, &store)?;
        let (footprint, now) = (footprint()?, swap_used()?);
        println!("{second}\t{footprint}\t{}\t{}\t{now}\t{busy:.1}\t{wall:.1}", model.device.allocated(), pressure()?);
        if now > swap {
            println!("# at the failure: {:?}", memory_use()?);
            return Err(format!("Swap grew from {swap} to {now} bytes").into());
        }
        if footprint > limit {
            return Err(format!("The footprint of {footprint} bytes passes {limit}").into());
        }
    }
    println!("# at the end: {:?}", memory_use()?);
    println!("# held {slots} slots at {context} tokens for {seconds} s");
    Ok(())
}

/// How the store is filled. Without options, all at once and as fast as the SSD gives it.
#[derive(Default)]
struct Fill {
    /// Buffers that the device reads before the next are allocated.
    step: Option<usize>,
    /// The readers wait while fewer bytes are free or the pressure is not normal.
    free: Option<u64>,
}

impl Fill {
    fn wait(&self) -> io::Result<()> {
        let Some(free) = self.free else { return Ok(()) };
        let start = Instant::now();
        while pressure()? > 1 || memory_use()?.free < free {
            if start.elapsed() > LONGEST_WAIT {
                return Err(io::Error::other(format!("{free} bytes were not free within {LONGEST_WAIT:?}")));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }
}

struct Held {
    buffers: Vec<Buffer>,
    /// In all the buffers of the process.
    bytes: u64,
}

impl Held {
    /// A buffer of bytes that do not compress.
    fn add(&mut self, model: &Model, bytes: usize) -> io::Result<()> {
        let buffer = model.device.buffer(bytes)?;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ self.bytes;
        // SAFETY: nothing else uses the new buffer.
        for word in unsafe { buffer.whole().bytes_mut() }.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            word.copy_from_slice(&state.to_le_bytes()[..word.len()]);
        }
        self.buffers.push(buffer);
        self.bytes += bytes as u64;
        Ok(())
    }

    fn report(&self, name: &str, model: &Model) -> io::Result<()> {
        let footprint = footprint()?;
        println!("# after {name:<11} buffers {:>12} device {:>12} footprint {footprint:>12} rest {:>11}",
            self.bytes, model.device.allocated(), footprint as i64 - self.bytes as i64);
        Ok(())
    }
}

/// Buffers of up to `CHUNK` slots, filled with as many experts of each block.
fn store(model: &Model, slots: usize, fill: &Fill, read: &Pipeline) -> Result<Vec<Buffer>, Box<dyn Error>> {
    let layout = qwen4::bind(&model.directory)?;
    let mut store = Vec::new();
    let step = fill.step;
    for first in (0..slots).step_by(step.map_or(slots, |step| step * CHUNK)) {
        let end = step.map_or(slots, |step| slots.min(first + step * CHUNK));
        let chunks = (first..end).step_by(CHUNK)
            .map(|first| model.device.buffer(CHUNK.min(end - first) * SLOT))
            .collect::<io::Result<Vec<_>>>()?;
        let next = AtomicUsize::new(first);
        let read_slots = || {
            loop {
                let slot = next.fetch_add(1, Ordering::Relaxed);
                if slot >= end {
                    return io::Result::Ok(());
                }
                fill.wait()?;
                let experts = &layout.trunk.layers[slot % LAYERS].experts;
                let expert = (slot / LAYERS) as u64;
                let mut start = slot % CHUNK * SLOT;
                for tensor in [experts.gate, experts.up, experts.down] {
                    let bytes = tensor.bytes / EXPERTS;
                    let view = chunks[(slot - first) / CHUNK].view(start, bytes as usize)?;
                    // SAFETY: each slot goes to one thread, and no command uses these buffers yet.
                    model.files.read(tensor, expert * bytes, unsafe { view.bytes_mut() })?;
                    start += bytes as usize;
                }
            }
        };
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..READERS).map(|_| scope.spawn(read_slots)).collect();
            readers.into_iter().try_for_each(|reader| reader.join().expect("a reader does not panic"))
        })?;
        if step.is_some() {
            read_store(model, read, &chunks)?;
        }
        store.extend(chunks);
    }
    Ok(store)
}

/// Reads the whole store on the device. Gives the milliseconds on the device and
/// from the commit to the end, which include any wait for memory to be resident.
fn read_store(model: &Model, read: &Pipeline, store: &[Buffer]) -> io::Result<(f64, f64)> {
    let sums = model.device.buffer(READ_THREADS * size_of::<u32>())?;
    let mut command = model.device.command()?;
    for chunk in store {
        command.dispatch::<u32>(read, &[&chunk.whole(), &sums.whole()], &[], chunk.length() / READ_BYTES);
    }
    let start = Instant::now();
    let times = command.commit().wait()?;
    Ok(((times.end - times.start) * 1000.0, start.elapsed().as_secs_f64() * 1000.0))
}

unsafe extern "C" {
    fn sysctlbyname(name: *const c_char, value: *mut c_void, length: *mut usize, new: *mut c_void, new_length: usize) -> c_int;
}

/// Reads a value of up to `N` words of 64 bits.
fn system<const N: usize>(name: &CStr) -> io::Result<[u64; N]> {
    let (mut value, mut length) = ([0_u64; N], N * 8);
    // SAFETY: the array has `length` bytes, and nothing is set.
    let result = unsafe {
        sysctlbyname(name.as_ptr(), value.as_mut_ptr().cast(), &mut length, std::ptr::null_mut(), 0)
    };
    if result == 0 { Ok(value) } else { Err(io::Error::last_os_error()) }
}

/// 1 is normal, 2 a warning and 4 critical.
fn pressure() -> io::Result<u64> {
    system::<1>(c"kern.memorystatus_vm_pressure_level").map(|value| value[0])
}

/// `struct xsw_usage` holds the total, the available and the used bytes, and two flags.
fn swap_used() -> io::Result<u64> {
    system::<4>(c"vm.swapusage").map(|value| value[2])
}
