# Frame the Qwen4-35B-A3B design

The maintainer named Qwen4-35B-A3B as the next model: it runs on the 24 GiB Mac mini under Splash, and LWIE is to run it faster there. The [Qwen4 design](../../modules/apple-m5-pro/qwen4/README.md) holds the frame.

A first design verified the architecture against Splash and llama.cpp and proposed its own settings and levers. The maintainer withdrew it: it restated Splash's techniques, and it chose settings other than the ones he serves with. He fixed three points. The baseline is his Splash launch on this machine, recorded at 104 to 110 tokens/s on code. Every setting equals that launch: `UD-IQ4_XS`, 131,072 positions, int8 key/value cache, sampling at temperature 1.0. Fidelity is 98% agreement with Splash.

The frame now has three notes. Target and baseline lists the launch settings, defines how the 98% is counted on text both engines read, and specifies the baseline in three series with the noise determined by an A/A pilot and the run count derived from it. The opportunities note prices one request on this machine in bytes and ranks six places to look: more experts in memory, a cheaper miss, speculation fitted to a mixture of experts, the token path, the output head and the time to the first token. The architecture reference stays as the statement of what to compute.

The maintainer split the design. Each of the six places is a design task with a ticket, and the journal holds QWEN4-01 to QWEN4-09. Two questions wait for him: which draft to use, and whether the first version serves images. The memory plan, speed plan and work packages of the first design are removed.

The work ran on a Linux host without the model or the device. Every figure is an estimate on paper. No code changed and the version stays as it is until a merge.

Validation: `python3 -B scripts/check_docs.py` on Linux. No device run applies to a documentation change.
