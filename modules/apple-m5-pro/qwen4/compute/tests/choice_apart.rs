//! The choice of 512 blocks on a processor, with the SIMD groups one after the other.
//!
//! A GPU can choose the right blocks for years with a missing `threadgroup_barrier`
//! (journal QWEN4-95). `apart/metal.h` runs each SIMD group alone up to the next wait of its
//! threadgroup, first in order and then backward, so a value that is read or overwritten too
//! early is wrong each time. The kernels are the sources that the module compiles, as C++.
#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::{env, fs, process};

const METAL: &str = include_str!("apart/metal.h");
const PROGRAM: &str = include_str!("apart/choice.cpp");
const KERNELS: [&str; 4] = [
    include_str!("../src/attention.metal"),
    include_str!("../src/attention/choice.metal"),
    include_str!("../src/attention/choice_units.metal"),
    include_str!("../src/attention/choice_sift.metal"),
];

/// Metal as C++: without its headers, and with the arrays of a threadgroup in one place.
fn rewritten(source: &str) -> String {
    let lines = source.lines().map(
        |line| match line.trim_start().strip_prefix("threadgroup ") {
            _ if line.starts_with("#include") => String::new(),
            // A declaration, and not a pointer or a parameter: `threadgroup uint before[3][8];`
            Some(rest)
                if rest.ends_with("];")
                    && rest
                        .split('[')
                        .next()
                        .is_some_and(|name| !name.contains(['=', '*', '&'])) =>
            {
                format!("GROUP_MEMORY {rest}")
            }
            _ => line.to_owned(),
        },
    );
    lines.collect::<Vec<_>>().join("\n")
}

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(name: &str, kernels: &str) -> Output {
    let folder = Folder(env::temp_dir().join(format!("lwie-{name}-{}", process::id())));
    fs::create_dir_all(&folder.0).unwrap();
    let (source, program): (PathBuf, PathBuf) =
        (folder.0.join("choice.cpp"), folder.0.join("choice"));
    // `CHAIN` leaves out the kernels of the attention itself.
    fs::write(
        &source,
        format!("{METAL}\n#define CHAIN 1\n{kernels}\n{PROGRAM}"),
    )
    .unwrap();
    compile(&source, &program);
    Command::new(&program).output().unwrap()
}

fn compile(source: &Path, program: &Path) {
    let compiler = env::var("CLANGXX").unwrap_or_else(|_| "clang++".into());
    // Metal compiles these kernels in safe math too.
    let flags = [
        "-std=c++20",
        "-O2",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
        "-Wno-unknown-attributes",
        "-Wno-unknown-pragmas",
    ];
    let output = Command::new(&compiler)
        .args(flags)
        .arg("-o")
        .args([program, source])
        .output();
    let output = output.unwrap_or_else(|e| {
        panic!("{compiler}: {e}. Install Clang 16 or newer, or name it in CLANGXX")
    });
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn kernels() -> String {
    KERNELS.map(rewritten).join("\n")
}

#[test]
fn simd_groups_that_run_apart_choose_the_scalar_blocks() {
    let output = run("apart", &kernels());
    let said = [output.stdout, output.stderr].concat();
    assert!(
        output.status.success(),
        "{}: {}",
        output.status,
        String::from_utf8_lossy(&said)
    );
}

/// The wait that QWEN4-95 missed. Without it the program has to notice.
#[test]
fn a_lost_wait_is_noticed() {
    let whole = kernels();
    let (before, after) = whole
        .split_once("tests/choice_apart.rs")
        .expect("the comment names this test");
    let less = format!(
        "{before}{}",
        after.replacen("threadgroup_barrier(mem_flags::mem_threadgroup);", "", 1)
    );
    let output = run("lost-wait", &less);
    let said = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.code() == Some(1) && said.contains("sifted") && !said.contains("exact"),
        "{}: {said}",
        output.status
    );
}
