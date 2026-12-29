//! Inspects the supported GGUF directory without materializing model weights.

use std::collections::HashSet;
use std::io::{self, Read, Seek, SeekFrom};

const MAX_DIRECTORY: u64 = 32 * 1024 * 1024;
const MAX_STRING: u64 = 1024 * 1024;
const MAX_ITEMS: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    F32,
    Q8_0,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub kind: TensorType,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Directory {
    pub data_offset: u64,
    pub tensors: Vec<Tensor>,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct Header<R> {
    reader: R,
    position: u64,
    limit: u64,
}

impl<R: Read + Seek> Header<R> {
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

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }

    fn skip(&mut self, count: u64) -> io::Result<()> {
        self.advance(count)?;
        // Both metadata readers bound the header to MAX_DIRECTORY, so the
        // offset fits i64. Buffered readers can retain bytes past this skip.
        if self.reader.seek_relative(count as i64).is_err() {
            self.reader.seek(SeekFrom::Start(self.position))?;
        }
        Ok(())
    }

    fn string(&mut self, read: bool) -> io::Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(invalid("GGUF string exceeds the supported size"));
        }
        if !read {
            self.skip(len)?;
            return Ok(String::new());
        }
        self.advance(len)?;
        let mut bytes = vec![0; len as usize];
        self.reader.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| invalid("Invalid UTF-8 in GGUF directory"))
    }

    fn skip_value(&mut self, kind: u32) -> io::Result<()> {
        if kind == 8 {
            self.string(false)?;
        } else if kind == 9 {
            let element = self.u32()?;
            let count = self.u64()?;
            if count > MAX_ITEMS {
                return Err(invalid("GGUF array has too many items"));
            }
            if element == 8 {
                for _ in 0..count {
                    self.string(false)?;
                }
            } else {
                self.skip(
                    width(element)?
                        .checked_mul(count)
                        .ok_or_else(|| invalid("GGUF array size overflows"))?,
                )?;
            }
        } else {
            self.skip(width(kind)?)?;
        }
        Ok(())
    }
}

fn width(kind: u32) -> io::Result<u64> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(invalid("Unsupported GGUF metadata type")),
    }
}

fn span(kind: TensorType, dimensions: &[u64]) -> io::Result<u64> {
    let (block, bytes) = match kind {
        TensorType::F32 => (1, 4),
        TensorType::Q8_0 => (32, 34),
    };
    if dimensions[0] % block != 0 || dimensions.contains(&0) {
        return Err(invalid("Unsupported GGUF tensor dimensions"));
    }
    dimensions[1..]
        .iter()
        .try_fold(dimensions[0] / block, |n, d| n.checked_mul(*d))
        .and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| invalid("GGUF tensor size overflows"))
}

/// Reads the supported model directory from offset zero and validates every tensor span.
pub fn inspect<R: Read + Seek>(mut reader: R, file_len: u64) -> io::Result<Directory> {
    reader.seek(SeekFrom::Start(0))?;
    let mut r = Header {
        reader,
        position: 0,
        limit: file_len.min(MAX_DIRECTORY),
    };
    if r.read::<4>()? != *b"GGUF" || r.u32()? != 3 {
        return Err(invalid("LWIE requires a little-endian GGUF v3 file"));
    }

    let count = r.u64()?;
    let metadata = r.u64()?;
    if count == 0 || count > 4096 || metadata > 4096 {
        return Err(invalid("Unsupported GGUF directory counts"));
    }

    let mut architecture = None;
    let mut file_type = None;
    let mut alignment = None;
    for _ in 0..metadata {
        let key = r.string(true)?;
        let ty = r.u32()?;
        match key.as_str() {
            "general.architecture" if ty == 8 && architecture.is_none() => {
                architecture = Some(r.string(true)?);
            }
            "general.file_type" if ty == 4 && file_type.is_none() => file_type = Some(r.u32()?),
            "general.alignment" if ty == 4 && alignment.is_none() => alignment = Some(r.u32()?),
            "general.architecture" | "general.file_type" | "general.alignment" => {
                return Err(invalid("Invalid or duplicate GGUF model metadata"));
            }
            _ => r.skip_value(ty)?,
        }
    }
    if architecture.as_deref() != Some("qwen35") || file_type != Some(7) {
        return Err(invalid("LWIE requires Qwen3.5 GGUF with Q8_0 weights"));
    }

    let alignment = u64::from(alignment.unwrap_or(32));
    if alignment < 8 || alignment > 4096 || !alignment.is_power_of_two() {
        return Err(invalid("Unsupported GGUF tensor alignment"));
    }

    let mut tensors = Vec::with_capacity(count as usize);
    let mut names = HashSet::with_capacity(count as usize);
    for _ in 0..count {
        let name = r.string(true)?;
        if name.is_empty() || !names.insert(name.clone()) {
            return Err(invalid("Missing or duplicate GGUF tensor name"));
        }
        let rank = r.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(invalid("Unsupported GGUF tensor rank"));
        }
        let dimensions = (0..rank).map(|_| r.u64()).collect::<io::Result<Vec<_>>>()?;
        let kind = match r.u32()? {
            0 => TensorType::F32,
            8 => TensorType::Q8_0,
            _ => return Err(invalid("LWIE supports only F32 and Q8_0 tensors")),
        };
        let relative = r.u64()?;
        if relative % alignment != 0 {
            return Err(invalid("Misaligned GGUF tensor offset"));
        }
        let bytes = span(kind, &dimensions)?;
        tensors.push(Tensor {
            name,
            dimensions,
            kind,
            offset: relative,
            bytes,
        });
    }

    let data_offset = r
        .position
        .checked_add(alignment - 1)
        .ok_or_else(|| invalid("GGUF data offset overflows"))?
        & !(alignment - 1);
    let mut spans = Vec::with_capacity(tensors.len());
    for tensor in &mut tensors {
        tensor.offset = data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid("GGUF tensor offset overflows"))?;
        let end = tensor
            .offset
            .checked_add(tensor.bytes)
            .filter(|&end| end <= file_len)
            .ok_or_else(|| invalid("GGUF tensor extends past the file"))?;
        spans.push((tensor.offset, end));
    }
    spans.sort_unstable();
    if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(invalid("Overlapping GGUF tensor spans"));
    }
    Ok(Directory {
        data_offset,
        tensors,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub struct TokenizerData {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub eos: u32,
}

impl<R: Read + Seek> Header<R> {
    fn array_len(&mut self, expected_type: u32) -> io::Result<usize> {
        if self.u32()? != expected_type {
            return Err(invalid("Unexpected GGUF tokenizer array element type"));
        }
        let len = self.u64()?;
        if len == 0 || len > MAX_ITEMS {
            return Err(invalid("Unsupported GGUF tokenizer array count"));
        }
        Ok(len as usize)
    }
}

/// Reads the embedded Qwen byte-BPE tables. The raw-text MVP does not apply a chat template.
pub fn read_tokenizer<R: Read + Seek>(mut reader: R, file_len: u64) -> io::Result<TokenizerData> {
    reader.seek(SeekFrom::Start(0))?;
    let mut r = Header {
        reader,
        position: 0,
        limit: file_len.min(MAX_DIRECTORY),
    };
    if r.read::<4>()? != *b"GGUF" || r.u32()? != 3 {
        return Err(invalid("LWIE requires a little-endian GGUF v3 file"));
    }
    r.u64()?;
    let metadata = r.u64()?;
    if metadata > 4096 {
        return Err(invalid("Unsupported GGUF metadata count"));
    }

    let (mut model, mut pre, mut tokens, mut token_types, mut merges, mut eos) =
        (None, None, None, None, None, None);
    let mut names = HashSet::new();
    for _ in 0..metadata {
        let key = r.string(true)?;
        let ty = r.u32()?;
        if key.starts_with("tokenizer.ggml.") && !names.insert(key.clone()) {
            return Err(invalid("Duplicate GGUF tokenizer entry"));
        }
        match key.as_str() {
            "tokenizer.ggml.model" if ty == 8 => model = Some(r.string(true)?),
            "tokenizer.ggml.pre" if ty == 8 => pre = Some(r.string(true)?),
            "tokenizer.ggml.tokens" if ty == 9 => {
                let len = r.array_len(8)?;
                tokens = Some(
                    (0..len)
                        .map(|_| r.string(true))
                        .collect::<io::Result<Vec<_>>>()?,
                );
            }
            "tokenizer.ggml.token_type" if ty == 9 => {
                let len = r.array_len(5)?;
                token_types = Some(
                    (0..len)
                        .map(|_| r.read::<4>().map(i32::from_le_bytes))
                        .collect::<io::Result<Vec<_>>>()?,
                );
            }
            "tokenizer.ggml.merges" if ty == 9 => {
                let len = r.array_len(8)?;
                merges = Some(
                    (0..len)
                        .map(|_| r.string(true))
                        .collect::<io::Result<Vec<_>>>()?,
                );
            }
            "tokenizer.ggml.eos_token_id" if ty == 4 => eos = Some(r.u32()?),
            _ => r.skip_value(ty)?,
        }
    }
    if model.as_deref() != Some("gpt2") || pre.as_deref() != Some("qwen35") {
        return Err(invalid("LWIE requires the Qwen3.5 byte-BPE tokenizer"));
    }
    let data = TokenizerData {
        tokens: tokens.ok_or_else(|| invalid("GGUF tokenizer tokens are missing"))?,
        token_types: token_types
            .ok_or_else(|| invalid("GGUF tokenizer token types are missing"))?,
        merges: merges.ok_or_else(|| invalid("GGUF tokenizer merges are missing"))?,
        eos: eos.ok_or_else(|| invalid("GGUF tokenizer EOS is missing"))?,
    };
    if data.tokens.len() != data.token_types.len() || data.eos as usize >= data.tokens.len() {
        return Err(invalid("Inconsistent GGUF tokenizer vocabulary"));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    struct AbsoluteOnly {
        inner: Cursor<Vec<u8>>,
        absolute_seeks: usize,
        relative_failures: usize,
    }

    impl Read for AbsoluteOnly {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            self.inner.read(out)
        }
    }

    impl Seek for AbsoluteOnly {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            if let SeekFrom::Start(_) = position {
                self.absolute_seeks += 1;
                return self.inner.seek(position);
            }
            self.relative_failures += 1;
            // A failed seek need not preserve the old physical cursor.
            self.inner.set_position(1);
            Err(io::Error::new(io::ErrorKind::Unsupported, "relative seek"))
        }
    }

    #[test]
    fn metadata_skip_keeps_buffered_data_and_recovers_absolute_position() {
        let reader = AbsoluteOnly {
            inner: Cursor::new((0..32).collect()),
            absolute_seeks: 0,
            relative_failures: 0,
        };
        let mut header = Header {
            reader: BufReader::with_capacity(16, reader),
            position: 0,
            limit: 32,
        };
        assert_eq!(header.read::<1>().unwrap(), [0]);
        header.skip(0).unwrap();
        header.skip(5).unwrap();
        assert_eq!(header.reader.get_ref().absolute_seeks, 0);
        assert_eq!(header.read::<1>().unwrap(), [6]);

        header.skip(16).unwrap();
        assert_eq!(header.reader.get_ref().absolute_seeks, 1);
        assert_eq!(header.reader.get_ref().relative_failures, 1);
        assert_eq!(header.read::<1>().unwrap(), [23]);
        assert_eq!(
            header.skip(9).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(header.reader.get_ref().absolute_seeks, 1);
    }

    #[test]
    fn metadata_skip_checks_declared_bound_overflow_and_actual_eof() {
        let reader = Cursor::new([7u8, 11]);
        let mut header = Header {
            reader,
            position: 0,
            limit: MAX_DIRECTORY,
        };
        header.skip(0).unwrap();
        assert_eq!(header.read::<1>().unwrap(), [7]);
        header.skip(MAX_DIRECTORY - 1).unwrap();
        assert_eq!(header.reader.position(), MAX_DIRECTORY);
        assert_eq!(
            header.skip(1).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            header.skip(u64::MAX).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(header.reader.position(), MAX_DIRECTORY);

        let reader = Cursor::new([7u8, 11]);
        let mut truncated = Header {
            reader,
            position: 0,
            limit: 8,
        };
        truncated.skip(4).unwrap();
        assert_eq!(
            truncated.read::<1>().unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
}
