# kudane (optional)

An optional Rust crate that translates a small subset of CUDA-style kernels (`.cu`)
into Metal Shading Language (`.metal`). It is independent of the CMake / pip build and
is only built when you run `cargo` inside this directory. `kudane` is a placeholder name.

```sh
cd rust
cargo run -p kudane-cli -- translate kernel.cu -o kernel.metal
cargo test
```

Layout: `kudane/` is the library (lexer, parser, Metal codegen); `kudane-cli/` builds the
`kudane` binary. Everything is written from scratch and uses no NVIDIA headers or code.

## Supported subset

- `__global__ void` kernels; params: `[const] T* [__restrict__]` buffers and scalar `T`,
  with `T` in `int`, `unsigned [int]`, `float`, `bool`.
- `threadIdx.x`, `blockIdx.x`, `blockDim.x` (the `.x` component only).
- Arithmetic, comparison, logical, bitwise and shift operators, `?:`, C-style casts to the
  types above, single-level indexing `p[i]`, a fixed set of math functions (`sqrtf`, `expf`, `min`, ...).
- Local scalar declarations, assignments (`=`, `+=`, ...), `++`/`--` statements,
  `if`/`else`, `for`, `break`, `continue`, `return;`.
- `__shared__ T name[N];` (literal `N`, top level of the kernel) and `__syncthreads()`.

Anything else is rejected with `file:line:col: error: ...` and no output file is written.
Notably unsupported: `double`/64-bit ints, `.y`/`.z`, `gridDim`, atomics, `while`, structs,
device functions, pointer arithmetic, dynamic shared memory, preprocessor directives.

## Mapping notes

Pointers become `device` buffers and scalars `constant T&`, numbered by parameter position
(`[[buffer(i)]]`). Launch with Metal threadgroups = CUDA blocks (`dispatchThreadgroups`).
`threadIdx`/`blockIdx`/`blockDim` become `uint3` kernel attributes (emitted only when used).
Kernel scalar parameters are read-only (copy to a local to modify).

Golden tests live in `kudane/tests/golden/`; regenerate with `KUDANE_BLESS=1 cargo test`.
