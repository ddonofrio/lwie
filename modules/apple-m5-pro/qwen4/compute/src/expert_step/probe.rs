//! Whether a running kernel sees what the host writes. The memory scope that
//! this takes is not in Metal's public headers, so each load tries it.

use crate::metal::{Device, Library};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const ROUNDS: usize = 4;
const GROUPS: usize = 64;
/// Vectors of 16 bytes that each round writes again, 1 MiB.
const VECTORS: usize = 1 << 16;
/// Between the call of the kernel and the answer, as long as a read of an expert.
const DELAY: Duration = Duration::from_micros(200);
const PATIENCE: Duration = Duration::from_secs(1);
/// What a probe that has to stop still waits for the first call, in which one on an
/// idle device is over. Without it a probe between two close requests never ends well.
const GRACE: Duration = Duration::from_millis(10);

fn pattern(round: usize, vector: usize) -> [u32; 4] {
    let first = (round as u32 + 1) << 24 | vector as u32;
    [first, !first, first.rotate_left(7), first ^ 0x5555_5555]
}

/// In each round the kernels read a room of memory, call the host and wait. The
/// host writes the room again and answers. The kernels of the same command then
/// have to find the new bytes. An error says what did not work,
/// and has the kind `Interrupted` if `stop` cut the wait for the kernels short.
pub fn host_writes_reach_a_running_kernel(
    device: &Device,
    library: &Library,
    polls: u32,
    stop: &AtomicBool,
) -> io::Result<()> {
    let kernel = library.pipeline("lwie_expert_probe", 128)?;
    let bytes = VECTORS * 16;
    // The two cells lie on lines of their own.
    let (room, cells, found) = (
        device.buffer(bytes)?,
        device.buffer(1024)?,
        device.buffer((ROUNDS + 1) * bytes)?,
    );
    let (arrival, called, stalled) = (cells.view(0, 4)?, cells.view(256, 4)?, cells.view(512, 4)?);
    let mut command = device.command()?;
    for round in 0..ROUNDS {
        for waits in 0..2 {
            let output = found.view(if waits == 1 { round } else { ROUNDS } * bytes, bytes)?;
            let constants = [round as u32 + 1, polls, VECTORS as u32, waits];
            command.dispatch(
                &kernel,
                &[&room.whole(), &arrival, &called, &output, &stalled],
                &constants,
                GROUPS,
            );
            command.barrier();
        }
    }
    let running = command.commit();
    let start = Instant::now();
    let (mut heard, mut cut) = (true, false);
    for round in 0..ROUNDS {
        while called.words()[0].load(Ordering::Acquire) != round as u32 + 1 {
            cut = stop.load(Ordering::Relaxed) && start.elapsed() > GRACE;
            heard = !cut && !running.ended() && start.elapsed() < PATIENCE;
            if !heard {
                break;
            }
            std::hint::spin_loop();
        }
        if !heard {
            // Kernels that start later leave at once.
            stalled.words()[0].store(1, Ordering::Release);
            break;
        }
        std::thread::sleep(DELAY);
        let words: Vec<_> = (0..VECTORS)
            .flat_map(|vector| pattern(round, vector))
            .collect();
        // SAFETY: the kernels wait for the answer before they read the room.
        unsafe { room.whole().write(0, &words) };
        arrival.words()[0].store(round as u32 + 1, Ordering::Release);
    }
    running.wait()?;
    let fail = |message: &str| {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            message.to_owned(),
        ))
    };
    if cut {
        return Err(io::ErrorKind::Interrupted.into());
    }
    if !heard {
        return fail("the host does not see what a running kernel writes");
    }
    if stalled.words()[0].load(Ordering::Acquire) != 0 {
        return fail("a running kernel does not see what the host writes");
    }
    let mut wrong = [0; ROUNDS];
    for (round, wrong) in wrong.iter_mut().enumerate() {
        // SAFETY: the command has ended.
        let words = unsafe { found.whole().read::<u32>(round * VECTORS * 4, VECTORS * 4) };
        *wrong = words
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(vector, words)| **words != pattern(round, *vector))
            .count();
    }
    if wrong != [0; ROUNDS] {
        return fail(&format!("a running kernel reads old bytes after the host has changed them, {wrong:?} of {VECTORS} vectors a round"));
    }
    Ok(())
}
