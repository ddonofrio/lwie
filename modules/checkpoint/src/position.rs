//! Reads at an offset of a file that several threads share.

use std::fs::File;
use std::io;

/// Fills `out` from `offset` on. Threads can call it on one file at the same time.
#[cfg(unix)]
pub fn read_exact_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, offset)
}

#[cfg(windows)]
pub fn read_exact_at(file: &File, mut out: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        match file.seek_read(out, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(count) => {
                out = &mut out[count..];
                offset += count as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, fs, process, thread};

    #[test]
    fn threads_read_their_own_offsets_and_the_end_is_an_error() {
        let path = env::temp_dir().join(format!("lwie-position-{}", process::id()));
        let bytes: Vec<u8> = (0..1 << 20).map(|i: u32| (i % 251) as u8).collect();
        fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        thread::scope(|scope| {
            for start in 0..8 {
                let (file, bytes) = (&file, &bytes);
                scope.spawn(move || {
                    let mut part = [0; 1000];
                    for at in (start * 1000..bytes.len() - part.len()).step_by(8000) {
                        read_exact_at(file, &mut part, at as u64).unwrap();
                        assert_eq!(part, bytes[at..at + part.len()]);
                    }
                });
            }
        });
        let end = bytes.len() as u64;
        read_exact_at(&file, &mut [], end).unwrap();
        for offset in [end - 1, end, end + 1] {
            let error = read_exact_at(&file, &mut [0; 2], offset).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        }
        drop(file);
        fs::remove_file(path).unwrap();
    }
}
