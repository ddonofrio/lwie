//! The resident model: its directory, its memory plan and its weights on the device.

use crate::dense::{Layout, Weights};
use crate::draft::{Draft, Folder, Tuning};
use crate::embedding::Table;
use crate::files::ModelFiles;
use crate::gguf::Directory;
use crate::memory::Plan;
use crate::metal::{Device, HARDWARE};
use crate::qwen4;
use crate::token_rows::Embeddings;
use std::io;
use std::sync::{Arc, Mutex};

#[derive(Debug)]
pub struct Model {
    pub plan: Plan,
    pub dense: Weights,
    pub embedding: Table,
    pub draft: Option<Draft>,
    pub files: ModelFiles,
    pub directory: Directory,
    pub device: Device,
}

impl Model {
    /// Reads the dense weights of `directory` into device memory. The caller has
    /// made `plan` for them.
    pub fn load(directory: Directory, plan: Plan) -> io::Result<Self> {
        let device = Device::open()?;
        let name = device.name();
        if name != HARDWARE {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("This module needs {HARDWARE}, and this is {name}"),
            ));
        }
        let files = ModelFiles::open(&directory)?;
        let model = qwen4::bind(&directory).map_err(io::Error::other)?;
        let layout = Layout::with(&model.trunk, plan.limits.stream_embedding);
        let dense = Weights::load(&device, &files, &layout)?;
        let embedding = match layout.streamed {
            Some(matrix) => {
                Table::Streamed(Arc::new(Mutex::new(Embeddings::open(&directory, matrix)?)))
            }
            None => Table::Resident(dense.view(model.trunk.embedding)?.clone()),
        };
        Ok(Self {
            plan,
            dense,
            embedding,
            draft: None,
            files,
            directory,
            device,
        })
    }

    /// Reads a draft into device memory. The plan holds `draft::Sizes::of_plan`
    /// for it. A run needs the head in its two parts, and
    /// `output::parts::prepare` may split it after this call.
    pub fn add_draft(&mut self, folder: &Folder) -> io::Result<()> {
        let model = qwen4::bind(&self.directory).map_err(io::Error::other)?;
        let head = self.dense.view(model.trunk.output)?;
        let tuning = Tuning {
            stream_books: self.plan.limits.stream_draft,
            ..Tuning::default()
        };
        self.draft = Some(Draft::load(
            &self.device,
            folder,
            &self.embedding,
            head,
            tuning,
        )?);
        Ok(())
    }
}
