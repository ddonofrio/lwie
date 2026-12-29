use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::ngram::kernels::{Kernels, State, Tensors};
use lwie_qwen4_metal::ngram::store::{Reads, RowStore, Window, TOKEN_BYTES};
use lwie_qwen4_metal::qwen4::STREAM_WIDTH;
use lwie_qwen4_metal::reference::Stage;
use std::io;

const LIMIT: f64 = 1e-5;
const WIDE: usize = STREAM_WIDTH as usize;
/// Rows of the longest chain.
const CHAIN: usize = 16;

struct Streams {
    kernels: Kernels,
    tensors: Tensors,
    store: RowStore,
}

pub fn check(setup: &Setup<'_>) -> io::Result<Box<dyn Check>> {
    let ngram = &setup.model.trunk.ngram;
    Ok(Box::new(Streams {
        kernels: Kernels::new(setup.device)?,
        tensors: Tensors::new(setup.weights, ngram)?,
        store: RowStore::open(setup.directory, ngram, 1 << 20, Reads::default())?,
    }))
}

impl Check for Streams {
    /// Goes through the text in single rows and then in chains.
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let Stage::Ngrams {
            tokens,
            before,
            after,
        } = stage
        else {
            return Ok(());
        };
        for chain in [1, CHAIN] {
            let mut state = State::new(setup.device, chain)?;
            let mut window = Window::START;
            let mut found = Vec::with_capacity(after.len());
            for (tokens, before) in tokens.chunks(chain).zip(before.chunks(chain * WIDE)) {
                let rows = tokens.len();
                let windows: Vec<_> = tokens
                    .iter()
                    .map(|&token| {
                        window = window.then(token);
                        window
                    })
                    .collect();
                let parents: Vec<_> = (0..rows).map(|row| row.checked_sub(1)).collect();
                // SAFETY: the command of the pass before has ended.
                unsafe {
                    state.place(&parents);
                    self.store.fetch(
                        &windows,
                        state.packed.part(0, rows * TOKEN_BYTES)?.bytes_mut(),
                    )?;
                }
                let streams = setup.device.buffer_of(before)?.whole();
                let mut command = setup.device.command()?;
                self.kernels.decode(&mut command, &state, rows);
                command.barrier();
                self.kernels
                    .products(&mut command, &self.tensors, &state, rows);
                command.barrier();
                self.kernels
                    .gate(&mut command, &self.tensors, &state, &streams, rows);
                command.barrier();
                self.kernels
                    .add(&mut command, &self.tensors, &state, &streams, rows);
                command.commit().wait()?;
                // SAFETY: the only command that uses the streams has ended.
                found.extend(unsafe { streams.read::<f32>(0, before.len()) });
                state.history.keep(0..rows);
            }
            report.compare(format!("ngram, passes of {chain}"), LIMIT, after, &found);
        }
        Ok(())
    }
}
