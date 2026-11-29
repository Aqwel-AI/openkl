// SPDX-License-Identifier: Apache-2.0

//! Golden-file tests. Set `KUDANE_BLESS=1` to (re)write the expected `.metal` files.

use std::fs;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn check(name: &str) {
    let cu = dir().join(format!("{name}.cu"));
    let metal = dir().join(format!("{name}.metal"));
    let src = fs::read_to_string(&cu).unwrap();
    let got = kudane::translate(&src, &format!("{name}.cu")).unwrap_or_else(|e| panic!("{e}"));
    if std::env::var_os("KUDANE_BLESS").is_some() {
        fs::write(&metal, &got).unwrap();
    }
    let want = fs::read_to_string(&metal)
        .unwrap_or_else(|_| panic!("missing {}; run with KUDANE_BLESS=1", metal.display()));
    assert_eq!(got, want, "output differs from {}", metal.display());
}

#[test]
fn vector_add() {
    check("vector_add");
}

#[test]
fn saxpy() {
    check("saxpy");
}

#[test]
fn reduce_sum() {
    check("reduce_sum");
}
