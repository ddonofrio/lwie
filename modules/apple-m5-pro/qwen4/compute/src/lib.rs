//! Qwen4-35B-A3B on Apple M5 Pro: the file reader, the binder, the scalar
//! decoders and the replay of expert routes. No kernel or inference path
//! exists yet.

pub mod decode;
pub mod gguf;
pub mod qwen4;
pub mod routing;
