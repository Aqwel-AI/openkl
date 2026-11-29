// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("kudane-cli-{}-{name}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn translates_to_output_file() {
    let d = scratch("ok");
    let input = d.join("add.cu");
    let output = d.join("add.metal");
    fs::write(
        &input,
        "__global__ void f(float* a, int n) { int i = threadIdx.x; if (i < n) { a[i] = 1.0f; } }",
    )
    .unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_kudane"))
        .args([
            "translate",
            input.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let text = fs::read_to_string(&output).unwrap();
    assert!(text.contains("kernel void f("), "{text}");
    fs::remove_dir_all(d).ok();
}

#[test]
fn failure_exits_nonzero_with_location_and_writes_nothing() {
    let d = scratch("bad");
    let input = d.join("bad.cu");
    let output = d.join("bad.metal");
    fs::write(&input, "__global__ void f(float* a) {\n  while (1) {}\n}\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_kudane"))
        .args([
            "translate",
            input.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("bad.cu:2:3: error:"), "{stderr}");
    assert!(!output.exists());
    fs::remove_dir_all(d).ok();
}
