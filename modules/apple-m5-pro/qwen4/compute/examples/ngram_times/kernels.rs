use super::summary;
use lwie_qwen4_metal::dense::{Layout, Weights};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::Directory;
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::ngram::kernels::{Kernels, State, Tensors};
use lwie_qwen4_metal::ngram::store::{Reads, RowStore, Window, TOKEN_BYTES};
use lwie_qwen4_metal::qwen4::{Trunk, STREAM_WIDTH};
use std::error::Error;

/// Stages that follow one another in a command, so that the device stays awake.
const REPEATS: usize = 50;
const COMMANDS: usize = 40;

/// Device time of the whole stage, of its part beside block 0 and of the rest.
pub fn times(directory: &Directory, trunk: &Trunk<'_>) -> Result<(), Box<dyn Error>> {
    let device = Device::open()?;
    let weights = Weights::load(&device, &ModelFiles::open(directory)?, &Layout::new(trunk))?;
    let (kernels, tensors) = (
        Kernels::new(&device)?,
        Tensors::new(&weights, &trunk.ngram)?,
    );
    let mut store = RowStore::open(directory, &trunk.ngram, 1 << 20, Reads::default())?;
    println!("{}. Microseconds of one stage: median, 95th percentile and largest of {COMMANDS} commands of {REPEATS}.\n", device.name());
    println!("{:>5} {:<20} {:<29}", "rows", "part", "time");
    for rows in [1, 2, 4, 8, 16] {
        let mut state = State::new(&device, rows)?;
        let windows: Vec<_> = (0..rows as u32)
            .map(|row| Window::START.then(1000 + row).then(2000 + row))
            .collect();
        let parents: Vec<_> = (0..rows).map(|row| row.checked_sub(1)).collect();
        // SAFETY: no command of this state has started.
        unsafe {
            state.place(&parents);
            store.fetch(
                &windows,
                state.packed.part(0, rows * TOKEN_BYTES)?.bytes_mut(),
            )?;
        }
        let streams = device
            .buffer_of(&vec![1.0_f32; rows * STREAM_WIDTH as usize])?
            .whole();
        let parts = [
            ("whole stage", true, true),
            ("decode, products", true, false),
            ("gate, add", false, true),
        ];
        let mut times = [const { Vec::new() }; 3];
        for round in 0..COMMANDS {
            for turn in 0..parts.len() {
                let part = if round % 2 == 0 {
                    turn
                } else {
                    parts.len() - 1 - turn
                };
                let (_, first, second) = parts[part];
                let mut command = device.command()?;
                for _ in 0..REPEATS {
                    if first {
                        kernels.decode(&mut command, &state, rows);
                        command.barrier();
                        kernels.products(&mut command, &tensors, &state, rows);
                        command.barrier();
                    }
                    if second {
                        kernels.gate(&mut command, &tensors, &state, &streams, rows);
                        command.barrier();
                        kernels.add(&mut command, &tensors, &state, &streams, rows);
                        command.barrier();
                    }
                }
                let ran = command.commit().wait()?;
                times[part].push((ran.end - ran.start) * 1e6 / REPEATS as f64);
            }
        }
        for ((name, ..), times) in parts.iter().zip(times) {
            println!("{rows:>5} {name:<20} {}", summary(times));
        }
    }
    Ok(())
}
