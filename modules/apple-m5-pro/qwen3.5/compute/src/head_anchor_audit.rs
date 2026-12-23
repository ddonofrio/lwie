use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub lane: usize,
    pub start: usize,
    pub kept: usize,
    pub reused: bool,
}

thread_local! {
    static AUDIT: std::cell::RefCell<Option<(bool, Vec<Row>)>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn start(force_recompute: bool) {
    AUDIT.with(|audit| {
        assert!(audit
            .borrow_mut()
            .replace((force_recompute, Vec::new()))
            .is_none())
    });
}

pub(crate) fn finish() -> Vec<Row> {
    AUDIT.with(|audit| audit.borrow_mut().take().unwrap().1)
}

pub(crate) fn record(lane: usize, start: usize, kept: usize, reuse: bool) -> bool {
    AUDIT.with(|audit| {
        let mut audit = audit.borrow_mut();
        let Some((force, rows)) = audit.as_mut() else {
            return reuse;
        };
        let reused = reuse && !*force;
        rows.push(Row {
            lane,
            start,
            kept,
            reused,
        });
        reused
    })
}

impl MtpHead {
    pub(crate) fn joint_anchor_test_state(&mut self, through: usize) -> io::Result<[Vec<u8>; 3]> {
        let slots = through
            .checked_sub(self.origin)
            .ok_or_else(|| bad("Test prefix before head origin"))?;
        if slots > self.capacity {
            return Err(bad("Test prefix outside head cache"));
        }
        let work = *self.plan.work();
        let bytes = slots * crate::attention_inputs::KV_SLOT_BYTES;
        let key = buffer_bytes(&mut self.buffers, work.key_cache, bytes)?.to_vec();
        let value = buffer_bytes(&mut self.buffers, work.value_cache, bytes)?.to_vec();
        Ok([key, value, self.pending_row()?])
    }
}

impl MtpHead {
    pub(crate) fn catch_up_test_guard_slot(
        &mut self,
        position: usize,
        pattern: Option<u8>,
    ) -> io::Result<[Vec<u8>; 2]> {
        use crate::attention_inputs::KV_SLOT_BYTES;
        let slot = self.slot(position)?;
        let work = self.plan.work();
        let mut words = [Vec::new(), Vec::new()];
        for (out, cache) in words.iter_mut().zip([work.key_cache, work.value_cache]) {
            let bytes = buffer_bytes(
                &mut self.buffers,
                Self::at(cache, slot.byte_offset),
                KV_SLOT_BYTES,
            )?;
            if let Some(value) = pattern {
                bytes.fill(value);
            }
            *out = bytes.to_vec();
        }
        Ok(words)
    }
}
