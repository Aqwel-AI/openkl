// SPDX-License-Identifier: Apache-2.0

//! Unsupported or invalid input must fail with file:line:col, never produce output.

fn fail(src: &str) -> String {
    match kudane::translate(src, "t.cu") {
        Ok(out) => panic!("expected an error, got output:\n{out}"),
        Err(e) => e.to_string(),
    }
}

fn wrap(body: &str) -> String {
    format!("__global__ void k(float* a, int n) {{\n{body}\n}}\n")
}

#[test]
fn location_is_reported() {
    let e = fail(&wrap("    a[0] = threadIdx.y;"));
    assert!(e.starts_with("t.cu:2:22: error:"), "{e}");
    assert!(e.contains(".y"), "{e}");
}

#[test]
fn double_literal_rejected() {
    let e = fail(&wrap("    a[0] = 1.0;"));
    assert!(e.starts_with("t.cu:2:12:"), "{e}");
    assert!(e.contains("'f' suffix"), "{e}");
}

#[test]
fn unsupported_types_and_keywords() {
    assert!(fail(&wrap("    double x = 1;")).contains("type 'double'"));
    assert!(fail(&wrap("    while (n > 0) { n -= 1; }")).contains("'while' is not supported"));
    assert!(fail("#include <cuda.h>\n").contains("preprocessor"));
    assert!(fail("void host() {}").contains("__global__"));
}

#[test]
fn unknown_names_and_calls() {
    assert!(fail(&wrap("    a[0] = b;")).contains("undeclared identifier 'b'"));
    assert!(fail(&wrap("    a[0] = atomicAdd(a, 1);")).contains("unsupported function 'atomicAdd'"));
}

#[test]
fn writes_to_readonly_rejected() {
    assert!(fail(&wrap("    n = 3;")).contains("read-only"));
    let e = fail("__global__ void k(const float* a) { a[0] = 1.0f; }");
    assert!(e.contains("const pointer"), "{e}");
}

#[test]
fn shared_must_be_top_level_and_static() {
    assert!(fail(&wrap("    if (n > 0) { __shared__ float s[4]; }")).contains("top level"));
    assert!(fail(&wrap("    __shared__ float s[n];")).contains("integer literal"));
}

#[test]
fn pointer_misuse() {
    assert!(fail(&wrap("    int x = a;")).contains("only be used with indexing"));
    assert!(fail(&wrap("    int x = n[0];")).contains("cannot be indexed"));
}

#[test]
fn precedence_and_parens_preserved() {
    let out = kudane::translate(&wrap("    a[0] = (n + 1) * 2 - -n;"), "t.cu").unwrap();
    assert!(out.contains("a[0] = (n + 1) * 2 - -n;"), "{out}");
}
