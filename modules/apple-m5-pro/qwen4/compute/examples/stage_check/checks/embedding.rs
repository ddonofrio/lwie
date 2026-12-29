use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::embedding::{Embedding, ROW_BYTES};
use lwie_qwen4_metal::reference::Stage;
use std::io;

/// The kernel rounds once, as the scalar decoder does, so equal bits are expected.
const LIMIT: f64 = 0.0;

struct Rows(Embedding);

pub fn check(setup: &Setup<'_>, zeros: bool) -> io::Result<Box<dyn Check>> {
    let macros: &[_] = if zeros { &[("ZEROS", 1)] } else { &[] };
    Ok(Box::new(Rows(Embedding::compile(setup.device, macros)?)))
}

impl Check for Rows {
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let Stage::Embedding { tokens, streams } = stage else {
            return Ok(());
        };
        let (input, output) = (
            setup.device.buffer_of(tokens)?,
            setup.device.buffer(tokens.len() * ROW_BYTES)?,
        );
        let matrix = setup.weights.view(setup.model.trunk.embedding)?;
        let mut command = setup.device.command()?;
        self.0.encode(
            &mut command,
            matrix,
            &input.whole(),
            &output.whole(),
            tokens.len(),
        );
        command.commit().wait()?;
        // SAFETY: the only command that uses the output has ended.
        let found = unsafe { output.whole().read(0, streams.len()) };
        report.compare("embedding", LIMIT, streams, &found);
        Ok(())
    }
}
