# Prepare Windows for LWIE development

Native Windows builds and tests the parts that [the first NVIDIA module](https://github.com/ddonofrio/lwie/issues/299) starts from. The service, the terminal client and inference on an NVIDIA GPU are still to come. For a working installation today, use [a Mac](install.md).

## Tools

Verified on 2 January 2027 on Windows 11 Pro 26H2, build 26300.10251, 64-bit, with an NVIDIA GeForce RTX 3050 Ti Laptop GPU and driver 572.60.

| Tool | Verified version | winget package |
| --- | --- | --- |
| Rust, MSVC toolchain | 1.101.0 | `Rustlang.Rustup` |
| Visual Studio Build Tools 2022 | 17.14, compiler 19.44.35230 | `Microsoft.VisualStudio.2022.BuildTools` |
| Windows SDK | 10.0.26100 | Part of the C++ workload |
| CMake | 4.5.2 | `Kitware.CMake` |
| Lefthook | 2.3.3 | `evilmartians.lefthook` |
| Git for Windows | 2.55.0 | `Git.Git` |
| Python | 3.13.15 | `Python.Python.3.13` |
| CUDA Toolkit | 12.8.0, `nvcc` 12.8.61 | See below |

```powershell
winget install --id Rustlang.Rustup -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id Kitware.CMake -e
winget install --id evilmartians.lefthook -e
```

Open a new terminal afterwards, so that it has the new `PATH`.

### CUDA Toolkit 12.8.0

Only work on CUDA kernels needs the toolkit. The winget package 12.8 is 12.8.1, which ships a newer driver than 572.60. Take [the 12.8.0 installer](https://developer.download.nvidia.com/compute/cuda/12.8.0/local_installers/cuda_12.8.0_571.96_windows.exe) and compare it with [NVIDIA's checksums](https://developer.download.nvidia.com/compute/cuda/12.8.0/docs/sidebar/md5sum.txt). From an administrator terminal in its folder, this installs the compiler and the libraries, leaves `Display.Driver` out so that the installed driver stays, and does not restart the computer:

```powershell
.\cuda_12.8.0_571.96_windows.exe -s -n nvcc_12.8 cudart_12.8 cuobjdump_12.8 cuxxfilt_12.8 nvdisasm_12.8 nvfatbin_12.8 nvjitlink_12.8 nvml_dev_12.8 nvprune_12.8 nvrtc_12.8 nvrtc_dev_12.8 nvtx_12.8 opencl_12.8 cuda_profiler_api_12.8 cupti_12.8 thrust_12.8 cublas_12.8 cublas_dev_12.8 visual_studio_integration_12.8
```

Run `nvcc` in the "x64 Native Tools Command Prompt for VS 2022", where it finds the C++ compiler. A program for compute capability 8.6 compiled there and gave correct results on the GPU.

### Smart App Control

Smart App Control can block the programs that Cargo builds from source, because they are new and unsigned. Cargo then stops with `An Application Control policy has blocked this file. (os error 4551)`. This shows its state:

```powershell
(Get-MpComputerStatus).SmartAppControlState
```

Microsoft [documents](https://support.microsoft.com/en-us/windows/smart-app-control-frequently-asked-questions-285ea03d-fa88-4d56-882e-6698afdb7003) what it protects, that it has no exception for a single program, and how it is turned off and on.

## Build and test

```powershell
cargo clippy --locked -p lwie-module-api -p lwie -p lwie-checkpoint -p lwie-grammar -p lwie-module-qwen35 --all-targets --no-deps -- -D warnings
cargo test --locked -p lwie-module-api -p lwie -p lwie-checkpoint -p lwie-grammar -p lwie-module-qwen35
cargo test --locked -p lwie-module-api --example boundary
cargo test --locked -p lwie --example benchmark
python -B scripts/check_docs.py
```

On the machine above the second command passed 79 tests and ignored one, which needs published models. The examples passed 1 and 2. The SDK also found and opened `lwie_module_qwen35.dll` beside the program, and the module named the hardware that it requires.

## What remains

| Part | State on Windows |
| --- | --- |
| `lwie-control`, `lwied`, `lwie-cli`, `lwie-fan` | They use Unix sockets, file modes and owners, and do not compile |
| `lwie-module-qwen4` and its library | They use Unix file reads and `mmap`, and do not compile |
| `lwie`, `scripts/build`, `scripts/check` and the Git hooks | Shell scripts. `scripts/check` covers the whole workspace, so it does not pass yet. Run the commands above instead |
| `scripts/test_launcher.py` | Its two tests start the shell launcher and fail |
