use std::{env, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command
        .status()
        .expect("could not start the Apple toolchain");
    assert!(
        status.success(),
        "Apple toolchain command failed: {command:?}"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=src/native_encoder.m");
    if env::var("TARGET").as_deref() != Ok("aarch64-apple-darwin") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo provides OUT_DIR"));
    let object = out.join("native_encoder.o");
    // Match rustc's default deployment target for aarch64-apple-darwin.
    let deployment = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "11.0".into());
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_PREFILL_HYBRID");
    let hybrid = env::var_os("CARGO_FEATURE_PREFILL_HYBRID").is_some();
    let mut clang = Command::new("xcrun");
    clang.args([
        "--sdk",
        "macosx",
        "clang",
        "-arch",
        "arm64",
        "-fobjc-arc",
        "-O2",
    ]);
    if hybrid {
        clang.arg("-DLWIE_PREFILL_HYBRID");
    }
    clang
        .args(["-c", "src/native_encoder.m", "-o"])
        .arg(&object)
        .arg(format!("-mmacosx-version-min={deployment}"));
    run(&mut clang);
    if hybrid {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
    run(Command::new("xcrun")
        .args(["--sdk", "macosx", "ar", "crs"])
        .arg(out.join("liblwie_metal_bridge.a"))
        .arg(&object));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=lwie_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=dylib=objc");
}
