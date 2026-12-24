//! Qwen4-35B-A3B on Apple M5 Pro: the file reader, the binder, the scalar
//! decoders and the scalar reference of the trunk and the bounds on the output head. No kernel exists yet.

pub mod decode;
pub mod gguf;
pub mod head;
pub mod qwen4;
pub mod reference;
