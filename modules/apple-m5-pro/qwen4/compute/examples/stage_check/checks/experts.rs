use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::expert::{arrange, Layout};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots};
use lwie_qwen4_metal::qwen4::EXPERTS;
use lwie_qwen4_metal::reference::Stage;
use lwie_qwen4_metal::routing::store::{Load, Use};
use std::collections::BTreeMap;
use std::io;

/// Few enough that the blocks of a pass take slots from one another.
const SLOTS: usize = 1024;

/// Brings the experts that the reference routes to into a small store, and
/// compares each slot with the scalar arrangement of the bytes of the file.
struct Store(Slots);

pub fn check(setup: &Setup<'_>) -> io::Result<Box<dyn Check>> {
    let files = ExpertFiles::open(setup.directory, &setup.model.trunk, Reading::default())?;
    let mut store = Slots::new(setup.device, files, SLOTS, Box::new(Recent::new(SLOTS)))?;
    store.fill(&[])?;
    Ok(Box::new(Store(store)))
}

impl Check for Store {
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let Stage::Experts { block, experts, .. } = stage else {
            return Ok(());
        };
        let mut rows = BTreeMap::new();
        for &expert in &experts.chosen {
            *rows.entry(expert).or_insert(0) += 1;
        }
        let first = block as u32 * EXPERTS as u32;
        let uses: Vec<_> = rows
            .into_iter()
            .map(|(expert, rows)| Use {
                key: first + expert,
                rows,
            })
            .collect();
        let load = Load {
            uses: 0..uses.len(),
            session: 0,
            token: 0,
            rows: experts.chosen.len() / setup.reference.config().experts_used,
            block,
            counted: true,
            clock: 0,
        };
        // SAFETY: no command uses this store.
        unsafe { self.0.serve(&load, &uses)? };

        let layer = &setup.model.trunk.layers[block].experts;
        let mut wrong = Vec::new();
        for one in &uses {
            let mut stored = Vec::new();
            for tensor in [layer.gate, layer.up, layer.down] {
                let bytes = tensor.bytes / EXPERTS;
                let mut span = vec![0; bytes as usize];
                setup
                    .files
                    .read(tensor, u64::from(one.key - first) * bytes, &mut span)?;
                stored.extend(span);
            }
            let expected = arrange(Layout::Tiles, &stored)?;
            let slot = self
                .0
                .expert(one.key)
                .expect("the store has every expert of the load");
            // SAFETY: no command uses the store.
            let found = unsafe { slot.read::<u8>(0, slot.length()) };
            wrong.push(expected.iter().zip(&found).filter(|(a, b)| a != b).count() as f32);
        }
        report.compare(
            format!("wrong bytes, block {block}"),
            0.0,
            &vec![0.0; wrong.len()],
            &wrong,
        );
        Ok(())
    }
}
