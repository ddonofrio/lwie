// Appended only to the throwaway copy of native_model.rs by instrument.py.
impl NativeModel {
    /// Read the actual greedy logits and rescore these two rows with the unchanged
    /// VocabExactSeed entry point and the exact same normalized hidden vector.
    pub fn diagnostic_vocab_scores(&mut self, ids: [u32; 2]) -> io::Result<([u32; 2], [u32; 2])> {
        use crate::metal::{Encoder, Kernel};

        if self.bindings.vocab_prune.is_none() || ids.iter().any(|&id| u64::from(id) >= VOCABULARY) {
            return Err(io::Error::other("Score probe requires the ordinary pruned Q8_0 head"));
        }
        let work = self.bindings.workspace.output();
        let read_bits = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("Four score bytes"));
        let mut kept = [0; 2];
        for (i, id) in ids.into_iter().enumerate() {
            let at = Slice { byte_offset: work.logits.byte_offset + id as usize * 4, ..work.logits };
            kept[i] = read_bits(buffer_bytes(&mut self.buffers, at, 4)?);
        }
        let scratch = object(
            unsafe { lwie_metal_shared_buffer(self.device.0, 272) },
            "Could not allocate diagnostic vocabulary scratch",
        )?;
        let seed = Slice { buffer: self.handles.len(), byte_offset: 0 };
        let exact = Slice { byte_offset: 256, ..seed };
        let mut scratch_buffers = [scratch];
        let seed_data = buffer_bytes(&mut scratch_buffers, Slice { buffer: 0, ..seed }, 16)?;
        for (dest, id) in seed_data.chunks_exact_mut(4).zip([ids[0], ids[1], u32::MAX, u32::MAX]) {
            dest.copy_from_slice(&id.to_le_bytes());
        }
        let mut handles = self.handles.clone();
        handles.push(scratch_buffers[0].0);
        let high = self.bindings.output;
        let high_bytes = VOCABULARY as usize * (crate::qwen35::WIDTH as usize / 32) * 18;
        let low = Slice { byte_offset: high.byte_offset + high_bytes, ..high };
        let command = Pending::begin(&self.queue)?;
        {
            // SAFETY: the session and diagnostic buffers are alive through synchronous completion.
            let mut encoder = unsafe { MetalEncoder::new(command.encoder.0, &self.pipelines, &handles)? };
            encoder.dispatch(Kernel::VocabExactSeed, 1, 128, &[high, low, work.normalized, seed, exact], None)?;
        }
        command.finish()?;
        let scores = buffer_bytes(&mut scratch_buffers, Slice { buffer: 0, ..exact }, 8)?;
        let exact = [read_bits(&scores[..4]), read_bits(&scores[4..])];
        let discarded = f32::NEG_INFINITY.to_bits();
        if (0..2).any(|i| !f32::from_bits(exact[i]).is_finite() || (kept[i] != discarded && kept[i] != exact[i])) {
            return Err(io::Error::other("Probe disagrees with the original kept logit"));
        }
        Ok((kept, exact))
    }
}
