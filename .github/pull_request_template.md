## Description
<!-- Provide a clear and concise explanation of what this PR introduces, fixes, or refactors. -->

## Related Issue(s)
<!-- Reference issues addressed by this PR: e.g. Fixes #123, Closes #456 -->

## Changes Made
- [ ] Added / modified C++ kernel(s) in `src/` or `include/`
- [ ] Updated Python API or bindings in `python/openkl/` or `src/bindings/`
- [ ] Added comprehensive unit tests in `tests/python/` or `tests/cpp/`
- [ ] Updated API documentation / docstrings / type stubs

## Performance Impact
<!-- Did you run benchmarks? Please paste any comparative performance results. -->
```
Before: ...
After:  ...
```

## Checklist
- [ ] My code adheres to the project's coding standards and style guidelines (C++20, PEP 8).
- [ ] All new and existing tests pass locally (`pytest tests/python/` and `./build/openkl_cpp_tests`).
- [ ] I have verified that differential property tests still pass (`pytest tests/python/test_differential.py`).
- [ ] Performance gate test has been verified (`pytest tests/python/test_perf_gate.py`).
- [ ] I have added documentation and docstrings covering the changes.
- [ ] I have read and agree to the [Code of Conduct](CODE_OF_CONDUCT.md) and [Contributing Guidelines](CONTRIBUTING.md).
