//! Prints what a folder of safetensors holds and the fingerprint that a profile names.

use lwie_checkpoint::qwen35;

fn main() -> std::io::Result<()> {
    for folder in std::env::args_os().skip(1) {
        let checkpoint = qwen35::open(folder.as_ref())?;
        println!(
            "{}  {}  {}",
            checkpoint.fingerprint()?,
            checkpoint.formats().join(", "),
            folder.display()
        );
    }
    Ok(())
}
