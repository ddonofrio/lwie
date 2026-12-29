//! Reads the directory of the two-part Qwen4 GGUF without touching its weights.

use crate::decode::Format;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const ARCHITECTURE: &str = "qwen4exp";
/// Files of the supported model.
pub const PARTS: u64 = 2;

const FIRST_SUFFIX: &str = "-00001-of-00002.gguf";
const SECOND_SUFFIX: &str = "-00002-of-00002.gguf";
const MAX_DIRECTORY: u64 = 32 * 1024 * 1024;
const MAX_STRING: u64 = 1024 * 1024;
const MAX_ITEMS: u64 = 1_000_000;
/// The longest array kept in memory. The tokenizer's tables are longer and are skipped.
const MAX_KEPT: u64 = 64;

/// A metadata value. Signed integers are kept when they are not negative.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Integer(u64),
    Float(f64),
    Text(String),
    /// A short array of integers or booleans.
    Integers(Vec<u64>),
    /// Any other value. The reader steps over it.
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    /// In GGUF order: the first dimension is the row width.
    pub dimensions: Vec<u64>,
    pub format: Format,
    /// Index of the file that holds it.
    pub part: usize,
    /// From the start of that file.
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub path: PathBuf,
    /// Length of the file.
    pub bytes: u64,
    /// Where the tensor data starts. The header fingerprint covers the bytes before it.
    pub data_offset: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Directory {
    pub parts: Vec<Part>,
    /// Metadata of the first file.
    pub metadata: HashMap<String, Value>,
    /// The total that both files declare in `split.tensors.count`.
    pub declared_tensors: u64,
    pub tensors: Vec<Tensor>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// A bounded read of the header region. The [tokenizer](crate::tokenizer) walks it too.
pub(crate) struct Header<R> {
    reader: R,
    position: u64,
    limit: u64,
}

impl<R: Read + Seek> Header<R> {
    /// Reads from `position`, where `reader` stands.
    pub(crate) fn new(reader: R, position: u64, file_bytes: u64) -> Self {
        Self {
            reader,
            position,
            limit: file_bytes.min(MAX_DIRECTORY),
        }
    }

    pub(crate) fn position(&self) -> u64 {
        self.position
    }

    fn advance(&mut self, count: u64) -> io::Result<()> {
        self.position = self
            .position
            .checked_add(count)
            .filter(|&end| end <= self.limit)
            .ok_or_else(|| invalid("GGUF directory exceeds its bound or file length"))?;
        Ok(())
    }

    fn read<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.advance(N as u64)?;
        self.reader.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }

    pub(crate) fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }

    fn skip(&mut self, count: u64) -> io::Result<()> {
        // MAX_DIRECTORY bounds the header, so an accepted count fits i64.
        self.advance(count)?;
        self.reader.seek_relative(count as i64)
    }

    fn length(&mut self) -> io::Result<u64> {
        let length = self.u64()?;
        if length > MAX_STRING {
            return Err(invalid("GGUF string exceeds the supported size"));
        }
        Ok(length)
    }

    pub(crate) fn string(&mut self) -> io::Result<String> {
        let length = self.length()?;
        self.advance(length)?;
        let mut bytes = vec![0; length as usize];
        self.reader.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| invalid("Invalid UTF-8 in GGUF directory"))
    }

    pub(crate) fn value(&mut self, kind: u32) -> io::Result<Value> {
        let signed = |value: i64| u64::try_from(value).map_or(Value::Skipped, Value::Integer);
        Ok(match kind {
            0 | 7 => Value::Integer(self.read::<1>()?[0].into()),
            1 => signed(i8::from_le_bytes(self.read()?).into()),
            2 => Value::Integer(u16::from_le_bytes(self.read()?).into()),
            3 => signed(i16::from_le_bytes(self.read()?).into()),
            4 => Value::Integer(self.u32()?.into()),
            5 => signed(i32::from_le_bytes(self.read()?).into()),
            6 => Value::Float(f32::from_le_bytes(self.read()?).into()),
            8 => Value::Text(self.string()?),
            9 => self.array()?,
            10 => Value::Integer(self.u64()?),
            11 => signed(i64::from_le_bytes(self.read()?)),
            12 => Value::Float(f64::from_le_bytes(self.read()?)),
            _ => return Err(invalid(format!("Unsupported GGUF metadata type {kind}"))),
        })
    }

    fn array(&mut self) -> io::Result<Value> {
        let kind = self.u32()?;
        let count = self.u64()?;
        if count > MAX_ITEMS {
            return Err(invalid("GGUF array has too many items"));
        }
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..count {
                    let length = self.length()?;
                    self.skip(length)?;
                }
                return Ok(Value::Skipped);
            }
            _ => return Err(invalid(format!("Unsupported GGUF array type {kind}"))),
        };
        if count > MAX_KEPT {
            self.skip(width * count)?;
            return Ok(Value::Skipped);
        }
        // Read every item before deciding, so the position stays right.
        let items = (0..count)
            .map(|_| self.value(kind))
            .collect::<io::Result<Vec<_>>>()?;
        let integers = items.iter().map(|item| match item {
            Value::Integer(value) => Some(*value),
            _ => None,
        });
        Ok(integers
            .collect::<Option<_>>()
            .map_or(Value::Skipped, Value::Integers))
    }
}

/// The codes of `enum ggml_type` in llama.cpp's `ggml.h`.
pub fn format(code: u32) -> Option<Format> {
    Some(match code {
        0 => Format::F32,
        1 => Format::F16,
        8 => Format::Q8_0,
        12 => Format::Q4_K,
        13 => Format::Q5_K,
        14 => Format::Q6_K,
        20 => Format::IQ4_NL,
        23 => Format::IQ4_XS,
        30 => Format::BF16,
        _ => return None,
    })
}

type Metadata = HashMap<String, Value>;

fn text(metadata: &Metadata, key: &str) -> String {
    match metadata.get(key) {
        Some(Value::Text(value)) => value.clone(),
        Some(_) => "a value that is not text".into(),
        None => "no value".into(),
    }
}

/// An integer key that has to be present.
fn integer(metadata: &Metadata, key: &str) -> io::Result<u64> {
    match metadata.get(key) {
        Some(Value::Integer(value)) => Ok(*value),
        Some(_) => Err(invalid(format!(
            "Metadata {key} is not a non-negative integer"
        ))),
        None => Err(invalid(format!("Missing metadata {key}"))),
    }
}

/// Checks the identity of part `index` before its tensors are read, so a file of
/// another model is named as such whatever formats it holds.
fn identify(metadata: &Metadata, index: usize) -> io::Result<()> {
    let number = metadata.get("split.no");
    if index == 0 && number != Some(&Value::Integer(1)) {
        let found = text(metadata, "general.architecture");
        if found != ARCHITECTURE {
            return Err(invalid(format!(
                "general.architecture has {found}; this module expects {ARCHITECTURE}"
            )));
        }
    }
    for (key, expected) in [("split.no", index as u64), ("split.count", PARTS)] {
        let found = integer(metadata, key)
            .map_err(|error| invalid(format!("{error}; expected {expected}")))?;
        if found != expected {
            let hint = if key == "split.no" && index == 0 {
                ". Open the first file of the model"
            } else {
                ""
            };
            return Err(invalid(format!(
                "{key} is {found}; expected {expected}{hint}"
            )));
        }
    }
    Ok(())
}

fn read_part<R: Read + Seek>(
    mut reader: R,
    file_bytes: u64,
    index: usize,
) -> io::Result<(Metadata, u64, Vec<Tensor>)> {
    reader.seek(SeekFrom::Start(0))?;
    let mut header = Header::new(reader, 0, file_bytes);
    if header.read::<4>()? != *b"GGUF" || header.u32()? != 3 {
        return Err(invalid("LWIE requires a little-endian GGUF v3 file"));
    }
    let count = header.u64()?;
    let entries = header.u64()?;
    if count == 0 || count > 4096 || entries > 4096 {
        return Err(invalid("Unsupported GGUF directory counts"));
    }

    let mut metadata = HashMap::with_capacity(entries as usize);
    for _ in 0..entries {
        let key = header.string()?;
        let kind = header.u32()?;
        let value = header.value(kind)?;
        if metadata.contains_key(&key) {
            return Err(invalid(format!("Duplicate metadata {key}")));
        }
        metadata.insert(key, value);
    }
    identify(&metadata, index)?;

    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(Value::Integer(value)) if (8..=4096).contains(value) && value.is_power_of_two() => {
            *value
        }
        Some(_) => return Err(invalid("Unsupported general.alignment")),
    };

    let mut tensors = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name = header.string()?;
        let bad = |reason: String| invalid(format!("Tensor {name} {reason}"));
        let rank = header.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(bad(format!("has an unsupported rank of {rank}")));
        }
        let dimensions = (0..rank)
            .map(|_| header.u64())
            .collect::<io::Result<Vec<_>>>()?;
        let code = header.u32()?;
        let format =
            format(code).ok_or_else(|| bad(format!("has the unsupported GGUF type {code}")))?;
        let offset = header.u64()?;
        if !offset.is_multiple_of(alignment) {
            return Err(bad("has a misaligned offset".into()));
        }
        let bytes = dimensions[1..]
            .iter()
            .try_fold(1_u64, |rows, &size| rows.checked_mul(size))
            .filter(|&rows| rows > 0)
            .and_then(|rows| format.row_bytes(dimensions[0], 0..rows).ok())
            .ok_or_else(|| {
                bad(format!(
                    "has unsupported dimensions {dimensions:?} for {format:?}"
                ))
            })?
            .end;
        tensors.push(Tensor {
            name,
            dimensions,
            format,
            part: index,
            offset,
            bytes,
        });
    }

    let data_offset = header.position.next_multiple_of(alignment);
    for tensor in &mut tensors {
        tensor.offset = data_offset
            .checked_add(tensor.offset)
            .filter(|start| {
                start
                    .checked_add(tensor.bytes)
                    .is_some_and(|end| end <= file_bytes)
            })
            .ok_or_else(|| invalid(format!("Tensor {} extends past the file", tensor.name)))?;
    }
    let mut spans: Vec<_> = tensors.iter().collect();
    spans.sort_unstable_by_key(|tensor| tensor.offset);
    if let Some(pair) = spans
        .windows(2)
        .find(|pair| pair[0].offset + pair[0].bytes > pair[1].offset)
    {
        return Err(invalid(format!(
            "Tensors {} and {} overlap",
            pair[0].name, pair[1].name
        )));
    }
    Ok((metadata, data_offset, tensors))
}

/// The second file beside the first, as named or behind a symbolic link.
fn second_path(first: &Path) -> io::Result<PathBuf> {
    let beside = |path: &Path| {
        let stem = path.file_name()?.to_str()?.strip_suffix(FIRST_SUFFIX)?;
        Some(path.with_file_name(format!("{stem}{SECOND_SUFFIX}")))
    };
    let candidates: Vec<_> = [Some(first.to_owned()), first.canonicalize().ok()]
        .into_iter()
        .flatten()
        .filter_map(|path| beside(&path))
        .collect();
    if let Some(found) = candidates.iter().find(|path| path.is_file()) {
        return Ok(found.clone());
    }
    Err(match candidates.first() {
        Some(expected) => io::Error::new(
            io::ErrorKind::NotFound,
            format!("Missing the second file of the model: expected {}", expected.display()),
        ),
        None => invalid(format!(
            "{} is the first of two files. End its name with {FIRST_SUFFIX} and place the file that ends with {SECOND_SUFFIX} beside it",
            first.display()
        )),
    })
}

/// Reads both directories of the model whose first file is `path`.
pub fn open(path: &Path) -> io::Result<Directory> {
    let read = |path: PathBuf, index| {
        let read = || {
            let file = File::open(&path)?;
            let bytes = file.metadata()?.len();
            Ok((bytes, read_part(BufReader::new(file), bytes, index)?))
        };
        let (bytes, (metadata, data_offset, tensors)) = read().map_err(|error: io::Error| {
            io::Error::new(error.kind(), format!("{}: {error}", path.display()))
        })?;
        io::Result::Ok((
            Part {
                path,
                bytes,
                data_offset,
            },
            metadata,
            tensors,
        ))
    };
    let (first, metadata, mut tensors) = read(path.to_owned(), 0)?;
    let (second, second_metadata, more) = read(second_path(path)?, 1)?;

    const COUNT: &str = "split.tensors.count";
    let declared_tensors = integer(&metadata, COUNT)
        .map_err(|error| invalid(format!("{}: {error}", first.path.display())))?;
    let other = integer(&second_metadata, COUNT)
        .map_err(|error| invalid(format!("{}: {error}", second.path.display())))?;
    if declared_tensors != other {
        return Err(invalid(format!(
            "{}: {COUNT} is {other}; the first file has {declared_tensors}",
            second.path.display()
        )));
    }
    tensors.extend(more);
    let mut names = HashSet::with_capacity(tensors.len());
    if let Some(tensor) = tensors
        .iter()
        .find(|tensor| !names.insert(tensor.name.as_str()))
    {
        return Err(invalid(format!("Duplicate tensor {}", tensor.name)));
    }
    Ok(Directory {
        parts: vec![first, second],
        metadata,
        declared_tensors,
        tensors,
    })
}
