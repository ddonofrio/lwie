//! Qwen 3.5 Unicode segmentation via the platform's ICU regex engine.
use crate::bpe::ByteBpe;
use std::io;

extern "C" {
    fn lwie_qwen_piece_ends(
        bytes: *const u8,
        len: usize,
        ends: *mut usize,
        capacity: usize,
    ) -> usize;
}

pub fn pieces(text: &str) -> io::Result<Vec<&str>> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "Invalid Qwen text segmentation");
    let mut ends = vec![0; text.len()];
    let count =
        unsafe { lwie_qwen_piece_ends(text.as_ptr(), text.len(), ends.as_mut_ptr(), ends.len()) };
    let ends = ends.get(..count).ok_or_else(bad)?;
    let mut parts = Vec::with_capacity(count);
    let mut cursor = text.char_indices();
    let mut units = 0;
    let mut start = 0;
    for &target in ends {
        if target <= units {
            return Err(bad());
        }
        let mut end = start;
        while units < target {
            let (index, ch) = cursor.next().ok_or_else(bad)?;
            units += ch.len_utf16();
            end = index + ch.len_utf8();
        }
        if units != target {
            return Err(bad());
        }
        parts.push(&text[start..end]);
        start = end;
    }
    if start != text.len() {
        return Err(bad());
    }
    Ok(parts)
}

pub fn encode(tokenizer: &ByteBpe, text: &str) -> io::Result<Vec<u32>> {
    let mut ids = Vec::new();
    for piece in pieces(text)? {
        ids.extend(tokenizer.encode_piece(piece)?);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn segments_letters_punctuation_digits_and_final_space() {
        assert_eq!(
            pieces("En un lugar de la mancha, de cuyo nombre no ").unwrap(),
            [
                "En", " un", " lugar", " de", " la", " mancha", ",", " de", " cuyo", " nombre",
                " no", " "
            ]
        );
        assert_eq!(
            pieces("¡Qué alegría! 12 🐋 ").unwrap(),
            ["¡Qué", " alegría", "!", " ", "1", "2", " 🐋", " "]
        );
    }
}
