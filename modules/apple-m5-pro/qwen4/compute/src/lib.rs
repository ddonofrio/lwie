//! Qwen4-35B-A3B on Apple M5 Pro: the file reader, the binder, the scalar
//! decoders, the scalar reference and the replay of expert routes. No kernel
//! exists yet.

pub mod decode;
pub mod gguf;
pub mod qwen4;
pub mod reference;
pub mod routing;
