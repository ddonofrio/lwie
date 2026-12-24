//! The resident model: its directory, its memory plan and its weights on the device.

use crate::dense::{Layout, Weights};
use crate::files::ModelFiles;
use crate::gguf::Directory;
use crate::memory::Plan;
use crate::metal::{Device, HARDWARE};
use crate::qwen4;
use std::io;

#[derive(Debug)]
pub struct Model {
    pub plan: Plan,
    pub dense: Weights,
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
            return Err(io::Error::new(io::ErrorKind::Unsupported, format!("This module needs {HARDWARE}, and this is {name}")));
        }
        let files = ModelFiles::open(&directory)?;
        let model = qwen4::bind(&directory).map_err(io::Error::other)?;
        let dense = Weights::load(&device, &files, &Layout::new(&model.trunk))?;
        Ok(Self { plan, dense, files, directory, device })
    }
}
