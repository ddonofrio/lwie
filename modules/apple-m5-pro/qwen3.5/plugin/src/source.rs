//! Where a model is read from: a GGUF, or a folder of safetensors that is read as one.

use lwie_checkpoint::{qwen35, Checkpoint};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub enum Source {
    Gguf(BufReader<File>),
    Checkpoint(Box<Checkpoint>),
}

impl Source {
    /// The source and the bytes of the GGUF that it gives.
    pub fn open(path: &str) -> io::Result<(Self, u64)> {
        if Path::new(path).is_dir() {
            let checkpoint = qwen35::open(Path::new(path))?;
            let length = checkpoint.length();
            return Ok((Self::Checkpoint(Box::new(checkpoint)), length));
        }
        let file = File::open(path)?;
        let length = file.metadata()?.len();
        Ok((Self::Gguf(BufReader::new(file)), length))
    }
}

impl Read for Source {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Gguf(file) => file.read(out),
            Self::Checkpoint(checkpoint) => checkpoint.read(out),
        }
    }
    // The header is read in small pieces, and the default loops over `read` for each.
    fn read_exact(&mut self, out: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Gguf(file) => file.read_exact(out),
            Self::Checkpoint(checkpoint) => checkpoint.read_exact(out),
        }
    }
}

impl Seek for Source {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        match self {
            Self::Gguf(file) => file.seek(to),
            Self::Checkpoint(checkpoint) => checkpoint.seek(to),
        }
    }
    // The buffer of a file survives a relative seek.
    fn seek_relative(&mut self, by: i64) -> io::Result<()> {
        match self {
            Self::Gguf(file) => file.seek_relative(by),
            Self::Checkpoint(checkpoint) => checkpoint.seek_relative(by),
        }
    }
}
