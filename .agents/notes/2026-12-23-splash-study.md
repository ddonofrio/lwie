# Study Splash and decide what LWIE adopts

[Issue #21](https://github.com/ddonofrio/lwie/issues/21) asked which Splash techniques LWIE should take. The [Splash study](../../modules/splash/README.md) reads LWIE at `ea92652` and Splash 1.9.1 at `4250b86` and gives each candidate a verdict, a hypothesis record and an implementation plan.

The study derives from the v0.0.1 report that plain decode already reads weights at about 84% of the stated M5 Pro memory bandwidth. Generation therefore gains from verifying several tokens per pass, and the compute library already measures 2.8× with the model's own prediction head. Serving that head in the standard build is the first adoption. Int8 prompt operands for Q8_0 follow as an experiment that needs a measurement and maintainer approval of its numerical contract. Weight reordering and the 8-bit K/V cache wait for a stage profile. Expert streaming waits for a Qwen4 module.

The work ran on a Linux host without the model or the device. Every derived figure is an estimate, and each note names the measurement that confirms or refutes it. The version moves to `0.1.2-alpha`.

The first step of the int8 prompt experiment is included: a [scalar reference](../../modules/apple-m5-pro/qwen3.5/compute/src/int8_operands.rs) for activation quantization and the int8 Q8_0 product, with unit tests. No execution path calls it.

Validation: `python3 -B scripts/check_docs.py` and `./scripts/check` on Linux. The macOS job runs the compute library tests. No device run applies, since execution paths are unchanged.
