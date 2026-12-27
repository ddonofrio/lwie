//! Times the recurrent step in short code, with 8 and 16 SIMD groups, in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::dense_product::Sizes;
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::recurrent::Recurrent;
use std::error::Error;

pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (device, kernels) = (engine.device(), Sizes::default());
    let mut arms = [
        ("usual", None),
        ("again", None),
        ("short", Some(Recurrent::short(device, 8, kernels)?)),
        ("wide", Some([Recurrent::compile(device, 16, kernels)?, Recurrent::into_bf16(device, 16, kernels)?])),
        ("short, wide", Some(Recurrent::short(device, 16, kernels)?)),
    ];
    compare(engine, text, &sizes(arguments)?, &mut arms, |engine, arm, _| {
        if let Some(recurrent) = arm {
            engine.exchange_recurrent(recurrent);
        }
    })
}
