use super::{
    lwie_metal_is_m5_pro, lwie_metal_max_buffer, lwie_metal_shared_buffer, lwie_metal_working_set,
    object, BlockedPrefill, NativeModel,
};
use crate::prefill::Plan;
use std::io;

#[cfg(feature = "prefill-fp16")]
pub(super) struct HalfStaging {
    _buffers: [super::OwnedMetal; 2],
    pub(super) handles: Vec<*const std::ffi::c_void>,
    pub(super) bytes: usize,
}

#[cfg(test)]
thread_local! {
    static FAIL_ALLOCATION_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(super) struct PreparedPair {
    widths: [Option<usize>; 2],
    #[cfg(feature = "prefill-hybrid")]
    other_plan: Option<Plan>,
    #[cfg(feature = "prefill-fp16")]
    pub(super) staging: Option<HalfStaging>,
}

impl PreparedPair {
    pub(super) fn select(&mut self, current: &mut Plan, width: Option<usize>) -> bool {
        let Some(width) = width else {
            return true;
        };
        #[cfg(feature = "prefill-hybrid")]
        {
            if current.has_wide_hybrid(width) {
                return true;
            }
            if let Some(plan) = self
                .other_plan
                .as_mut()
                .filter(|p| p.has_wide_hybrid(width))
            {
                std::mem::swap(plan, current);
                return true;
            }
        }
        let _ = (current, width);
        false
    }
}

fn fits_prepared_pair(
    resident: u64,
    arena: usize,
    limit: usize,
    recommended: u64,
    other: [usize; 4],
) -> bool {
    arena <= limit
        && std::iter::once(arena)
            .chain(other)
            .try_fold(resident, |total, bytes| total.checked_add(bytes as u64))
            .is_some_and(|total| recommended == 0 || total <= recommended)
}

impl NativeModel {
    /// Reserve scratch for the configured plain pair at its readiness boundary.
    /// Call after configuring an empty two-sequence model and before submitting
    /// either prompt. The context capacity and block policy determine the
    /// supported layouts. Submitted token contents play no role.
    ///
    /// Returns false when this mode does not need preparation or a reservation
    /// is unavailable. Requests still use the ordinary allocation path.
    pub fn prepare_plain_pair(&mut self) -> io::Result<bool> {
        if self.sequences() != 2
            || self.speculation.is_none()
            || !self.prefill_enabled
            || self.position_of(0) != Some(0)
            || self.position_of(1) != Some(0)
            || self.capacity() < crate::prefill::min_prompt()
        {
            return Ok(false);
        }
        #[cfg(feature = "sampling")]
        if self.sampling().is_some() {
            return Ok(false);
        }

        let widest = self.blocked_wide_width(self.capacity())?;
        #[cfg(feature = "prefill-hybrid")]
        let minimum = if widest.is_some() {
            self.blocked_wide_width(crate::prefill::MIN_WIDE_HYBRID_PROMPT)?
        } else {
            None
        };
        #[cfg(not(feature = "prefill-hybrid"))]
        let minimum = None;
        let widths = [minimum, widest];
        if self
            .prepared_pair
            .as_ref()
            .is_some_and(|pair| pair.widths == widths)
        {
            #[cfg(feature = "prefill-fp16")]
            self.prepare_device_queries(widths);
            #[cfg(feature = "prefill-fp16")]
            self.prepare_pair_recurrent_inputs();
            return Ok(true);
        }

        let current = self.blocked_prefill.as_ref();
        let replacing = current.is_some();
        let slot = self.handles.len() - usize::from(replacing);
        let wide_rows = unsafe { lwie_metal_is_m5_pro(self.device.0) };
        let base = || Plan::new(slot, wide_rows);
        #[cfg(feature = "prefill-hybrid")]
        let with_width = |width| match width {
            Some(crate::prefill::HALF_FULL_WIDTH) => base().with_prepared_full_ffn(),
            Some(n) => base().with_wide_hybrid(n),
            None => base(),
        };
        #[cfg(feature = "prefill-hybrid")]
        let plan = with_width(widths[1]);
        #[cfg(not(feature = "prefill-hybrid"))]
        let plan = base();
        #[cfg(feature = "prefill-hybrid")]
        let other_plan = widths[0]
            .filter(|&n| Some(n) != widths[1])
            .map(|n| with_width(Some(n)));
        let allocation_bytes = plan.bytes();
        #[cfg(feature = "prefill-hybrid")]
        let allocation_bytes = allocation_bytes.max(other_plan.as_ref().map_or(0, Plan::bytes));
        #[cfg(feature = "prefill-hybrid")]
        let working_set_bytes = plan
            .working_set_bytes()
            .max(other_plan.as_ref().map_or(0, Plan::working_set_bytes));
        #[cfg(not(feature = "prefill-hybrid"))]
        let working_set_bytes = allocation_bytes;
        #[cfg(feature = "prefill-hybrid")]
        let uses_hybrid =
            self.hybrid_enabled && self.capacity() >= super::hybrid::min_prompt(false);
        #[cfg(feature = "prefill-hybrid")]
        let dense_words = if uses_hybrid {
            self.hybrid_dense_words()
        } else {
            0
        };
        #[cfg(feature = "prefill-hybrid")]
        let additional_host_bytes =
            self.hybrid_dense.capacity().max(dense_words) * size_of::<f32>();
        #[cfg(not(feature = "prefill-hybrid"))]
        let additional_host_bytes = 0;
        let limit = unsafe { lwie_metal_max_buffer(self.device.0) };
        let recommended = unsafe { lwie_metal_working_set(self.device.0) };

        #[cfg(feature = "prefill-fp16")]
        let half_sizes = if self.half_prefill && uses_hybrid {
            Some(super::hybrid::half_staging_sizes(plan.widest()))
        } else {
            None
        };
        #[cfg(feature = "prefill-fp16")]
        let half_bytes = half_sizes.map_or(0, |sizes| sizes.into_iter().sum::<usize>());
        #[cfg(not(feature = "prefill-fp16"))]
        let half_bytes = 0;

        #[cfg(feature = "prefill-hybrid")]
        let old_plan = current.map_or(0, |p| p.working_set_bytes);
        #[cfg(not(feature = "prefill-hybrid"))]
        let old_plan = current.map_or(0, |p| p.plan.bytes());
        #[cfg(feature = "prefill-fp16")]
        let old_stage = self
            .prepared_pair
            .as_ref()
            .and_then(|p| p.staging.as_ref())
            .map_or(0, |p| p.bytes);
        #[cfg(not(feature = "prefill-fp16"))]
        let old_stage = 0;
        if !fits_prepared_pair(
            self.resident_bytes,
            working_set_bytes,
            limit,
            recommended,
            [old_plan, half_bytes, old_stage, additional_host_bytes],
        ) {
            return Ok(false);
        }
        #[cfg(feature = "prefill-fp16")]
        if half_sizes.is_some_and(|sizes| sizes.into_iter().any(|n| n > limit)) {
            return Ok(false);
        }

        let allocate = |bytes| {
            #[cfg(test)]
            if FAIL_ALLOCATION_AFTER.with(|counter| {
                let left = counter.get();
                counter.set(left.and_then(|n| n.checked_sub(1)));
                left == Some(0)
            }) {
                return None;
            }
            object(
                unsafe { lwie_metal_shared_buffer(self.device.0, bytes) },
                "Could not reserve configured prefill scratch",
            )
            .ok()
        };
        let Some(buffer) = allocate(allocation_bytes) else {
            return Ok(false);
        };
        #[cfg(feature = "prefill-fp16")]
        let staging = if let Some([w, x]) = half_sizes {
            let Some(weights) = allocate(w) else {
                return Ok(false);
            };
            let Some(inputs) = allocate(x) else {
                return Ok(false);
            };
            let mut handles = self.handles.clone();
            if replacing {
                handles[slot] = buffer.0;
            } else {
                handles.push(buffer.0);
            }
            handles.extend([weights.0, inputs.0]);
            Some(HalfStaging {
                _buffers: [weights, inputs],
                handles,
                bytes: half_bytes,
            })
        } else {
            None
        };
        // Do not change any live handles before all reservations succeed.
        #[cfg(feature = "prefill-hybrid")]
        if self.reserve_hybrid_dense(dense_words).is_err() {
            return Ok(false);
        }

        if replacing {
            self.handles[slot] = buffer.0;
        } else {
            self.handles.push(buffer.0);
        }
        self.blocked_prefill = Some(BlockedPrefill {
            #[cfg(feature = "prefill-hybrid")]
            working_set_bytes,
            bytes: allocation_bytes,
            _buffer: Some(buffer),
            plan,
            slot,
            first_projection: self
                .pair_options
                .first_projection_cache
                .then(Default::default),
        });
        #[cfg(feature = "prefill-fp16")]
        {
            self.half_skipped_host_workspace |= staging.is_some();
        }
        self.prepared_pair = Some(PreparedPair {
            widths,
            #[cfg(feature = "prefill-hybrid")]
            other_plan,
            #[cfg(feature = "prefill-fp16")]
            staging,
        });
        #[cfg(feature = "prefill-fp16")]
        self.prepare_device_queries(widths);
        #[cfg(feature = "prefill-fp16")]
        self.prepare_pair_recurrent_inputs();
        Ok(true)
    }

    #[cfg(feature = "prefill-fp16")]
    fn prepare_device_queries(&mut self, widths: [Option<usize>; 2]) {
        let width = crate::prefill::HALF_FULL_WIDTH;
        let last_end = (self.capacity().saturating_sub(1) / width * width)
            .min(super::hybrid::DEVICE_QUERY_LAST_END);
        if !cfg!(feature = "kv-fp16")
            || !self.half_prefill
            || !crate::prefill::device_query_capacity(self.capacity())
            || !widths.contains(&Some(width))
            || !self.prefill_attention.block(last_end as u32)
        {
            return;
        }
        #[cfg(test)]
        let (attempts, bytes, started) = (
            self.pipelines.device_q_setup_attempts,
            self.metal_allocated_bytes(),
            std::time::Instant::now(),
        );
        unsafe {
            self.pipelines
                .try_enable_prefill_device_q(self.device.0, self.queue.0);
        }
        #[cfg(test)]
        if self.pipelines.device_q_setup_attempts != attempts {
            eprintln!("device-query optional_config_ms={:.3} allocated_before={bytes} allocated_after={} ready={}",
                started.elapsed().as_secs_f64() * 1e3, self.metal_allocated_bytes(),
                self.pipelines.supports_prefill_device_q());
        }
    }

    #[cfg(feature = "prefill-fp16")]
    fn prepare_pair_recurrent_inputs(&mut self) {
        if self.capacity() <= crate::prefill::HALF_FULL_WIDTH
            || self.prefill_attention == crate::attention_dispatch::PrefillAttention::Query
            || !self.pipelines.supports_half_delta_four()
        {
            return;
        }
        let Some(pair) = self
            .prepared_pair
            .as_ref()
            .filter(|pair| pair.staging.is_some())
        else {
            return;
        };
        let compatible = self
            .blocked_prefill
            .as_ref()
            .is_some_and(|plan| plan.plan.has_recurrent_source())
            || pair
                .other_plan
                .as_ref()
                .is_some_and(Plan::has_recurrent_source);
        if compatible {
            // Successful FP16 staging already passed the native M5 Pro gate.
            unsafe {
                self.pipelines.try_enable_recurrent_inputs(self.device.0);
            }
        }
    }
}

#[cfg(all(test, feature = "prefill-fp16"))]
mod checks {
    use super::*;
    use std::{env, fs::File, io::BufReader};

    #[test]
    fn compact_owner_preserves_configured_pair_budget_boundaries() {
        let resident = 11 * 1024 * 1024 * 1024;
        let original = Plan::new(0, true).with_wide_hybrid(crate::prefill::HALF_FULL_WIDTH);
        let compact = Plan::new(0, true).with_prepared_full_ffn();
        assert_eq!(original.bytes() - compact.bytes(), 32 * 1024 * 1024);
        let booked = original.bytes();
        assert_eq!(compact.working_set_bytes(), booked);

        let staging = super::super::hybrid::half_staging_sizes(crate::prefill::HALF_FULL_WIDTH)
            .into_iter()
            .sum::<usize>();
        for (old_plan, old_stage) in [(0, 0), (booked, staging), (booked, 0)] {
            let other = [old_plan, staging, old_stage, 0];
            let threshold = resident + (booked + other.into_iter().sum::<usize>()) as u64;
            for plan in [&original, &compact] {
                let arena = plan.working_set_bytes();
                assert!(!fits_prepared_pair(
                    resident,
                    arena,
                    booked,
                    threshold - 1,
                    other
                ));
                assert!(fits_prepared_pair(
                    resident, arena, booked, threshold, other
                ));
                assert!(fits_prepared_pair(
                    resident,
                    arena,
                    booked,
                    threshold + 1,
                    other
                ));
                assert!(!fits_prepared_pair(resident, arena, booked - 1, 0, other));
                assert!(fits_prepared_pair(resident, arena, booked, 0, other));
                assert!(fits_prepared_pair(resident, arena, booked + 1, 0, other));
                assert!(!fits_prepared_pair(u64::MAX, arena, booked + 1, 0, other));
            }
        }
    }

    #[test]
    #[ignore = "loads the pinned model and requires exclusive GPU access"]
    fn configured_pair_reserves_supported_widths_without_consuming_tokens() {
        let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
        let size = file.metadata().unwrap().len();
        let mut model = NativeModel::load_sequences(BufReader::new(file), size, 2304, 2).unwrap();
        model.enable_speculation().unwrap();
        assert!(!model.prepare_plain_pair().unwrap());
        assert!(model.blocked_prefill.is_none());
        assert!(model.prepared_pair.is_none());

        model.set_fp16_prefill(true).unwrap();
        let before_failed_allocation = model.metal_allocated_bytes();
        FAIL_ALLOCATION_AFTER.set(Some(2)); // Plan and W succeed; X fails.
        assert!(!model.prepare_plain_pair().unwrap());
        assert_eq!(model.metal_allocated_bytes(), before_failed_allocation);
        assert!(model.blocked_prefill.is_none());
        assert!(model.hybrid_dense.is_empty());
        assert!(model.prepared_pair.is_none());

        assert!(model.prepare_plain_pair().unwrap());
        let plan = model.blocked_prefill.as_ref().unwrap();
        let id = plan._buffer.as_ref().unwrap().0;
        let bytes = plan.working_set_bytes;
        assert_eq!(bytes, 339 * 1024 * 1024);
        let capacity = 307 * 1024 * 1024;
        assert!(!unsafe { super::super::lwie_metal_buffer_range(id, 0, capacity) }.is_null());
        assert!(unsafe { super::super::lwie_metal_buffer_range(id, 0, capacity + 1) }.is_null());
        let stage = &model
            .prepared_pair
            .as_ref()
            .unwrap()
            .staging
            .as_ref()
            .unwrap();
        let stage_handles: Vec<_> = stage._buffers.iter().map(|b| b.0).collect();
        assert_eq!(model.hybrid_dense.capacity(), 0);
        assert!(model.prepare_plain_pair().unwrap());
        for width in [1024, 2048, 1024, 2048] {
            model.allocate_blocked_prefill(Some(width)).unwrap();
            let plan = model.blocked_prefill.as_ref().unwrap();
            assert!(plan.plan.has_wide_hybrid(width));
            assert_eq!(plan._buffer.as_ref().unwrap().0, id);
            assert_eq!(plan.working_set_bytes, bytes);
            let stage = &model
                .prepared_pair
                .as_ref()
                .unwrap()
                .staging
                .as_ref()
                .unwrap();
            assert_eq!(
                stage._buffers.iter().map(|b| b.0).collect::<Vec<_>>(),
                stage_handles
            );
        }
        assert_eq!(model.position_of(0), Some(0));
        assert_eq!(model.position_of(1), Some(0));
        model.set_blocked_prefill(false).unwrap();
        assert!(model.blocked_prefill.is_none());
        assert!(model.prepared_pair.is_none());
        assert!(model.hybrid_dense.is_empty());
    }

    #[test]
    #[ignore = "loads the pinned model and requires exclusive GPU access"]
    fn configured_mixed_pair_keeps_ids_across_resets_and_shape_misses() {
        let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
        let size = file.metadata().unwrap().len();
        let mut model = NativeModel::load_sequences(BufReader::new(file), size, 2304, 2).unwrap();
        model.enable_speculation().unwrap();
        model.set_fp16_prefill(true).unwrap();
        let prompt_a = vec![283; 2081];
        let prompt_b = vec![284; 1057];
        let run = |model: &mut NativeModel| {
            model.reset_sequence(0).unwrap();
            model.reset_sequence(1).unwrap();
            model.select(0).unwrap();
            let a = model.greedy(&prompt_a).unwrap();
            model.select(1).unwrap();
            let b = model.greedy(&prompt_b).unwrap();
            let mut ids = vec![[a, b]];
            for _ in 1..33 {
                let [a, b] = *ids.last().unwrap();
                ids.push(
                    model
                        .step_sequences(&[(0, a), (1, b)])
                        .unwrap()
                        .try_into()
                        .unwrap(),
                );
            }
            assert_eq!(model.position_of(0), Some(2081 + 32));
            assert_eq!(model.position_of(1), Some(1057 + 32));
            ids
        };
        let expected = run(&mut model);
        model.reset_sequence(0).unwrap();
        model.reset_sequence(1).unwrap();
        assert!(model.prepare_plain_pair().unwrap());
        for _ in 0..2 {
            assert_eq!(run(&mut model), expected);
            assert!(model.prepared_pair.is_some());
        }
        // Explicitly changing the width after readiness uses the ordinary allocator.
        model.allocate_blocked_prefill(Some(4096)).unwrap();
        assert!(model.prepared_pair.is_none());
    }
}
