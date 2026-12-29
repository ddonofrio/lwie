//! Compiles the Metal bridge on Apple silicon. Other machines need no step.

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
    println!("cargo:rerun-if-changed=src/metal/bridge.m");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    if env::var("TARGET").as_deref() != Ok("aarch64-apple-darwin") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo provides OUT_DIR"));
    let object = out.join("bridge.o");
    // rustc's default deployment target for aarch64-apple-darwin.
    let deployment = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "11.0".into());
    run(Command::new("xcrun")
        .args([
            "--sdk",
            "macosx",
            "clang",
            "-arch",
            "arm64",
            "-fobjc-arc",
            "-O2",
            "-Wall",
            "-Werror",
        ])
        .arg(format!("-mmacosx-version-min={deployment}"))
        .args(["-c", "src/metal/bridge.m", "-o"])
        .arg(&object));
    run(Command::new("xcrun")
        .args(["--sdk", "macosx", "ar", "crs"])
        .arg(out.join("liblwie_qwen4_bridge.a"))
        .arg(&object));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=lwie_qwen4_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=dylib=objc");
}
