# Design the Qwen4-35B-A3B module

The maintainer named Qwen4-35B-A3B as the next model: it runs on the 24 GiB Mac mini under Splash, and LWIE is to run it faster there. The [Qwen4 design](../../modules/apple-m5-pro/qwen4/README.md) holds the research and the plan.

The architecture reference is checked against two independent implementations, Splash 1.9.1 at `4250b866` and llama.cpp at `fb681a34`, which agree on every formula. The memory plan shows that 72% to 100% of the routed experts fit on the device and that the n-gram table streams from the SSD. The speed plan names three advantages over Splash: draft with the model's own prediction block and keep the memory for experts, read a missed expert directly into the slot the kernel reads, and score only the vocabulary rows that can win. Ten work packages give the order of implementation.

The journal opens QWEN4-01 to QWEN4-07 and continues SPLASH-05. Two statements of the earlier Splash study note are corrected.

The work ran on a Linux host without the model, the device or a route to Hugging Face. Every figure is an estimate. The design lists four decisions for the maintainer and four measurements on the device. No code changed and the version stays as it is until a merge.

Validation: `python3 -B scripts/check_docs.py` on Linux. No device run applies to a documentation change.
