Core reliability and usability roadmap
====================================

This roadmap follows the repository review of 2026-11-15. OpenKL remains
experimental; a completed task here does not qualify untested platforms.
The maturity map is in ``feature_maturity.rst``. Keep evidence and scope with
each completed item, including commit, platform, commands, failures and skips.

Phase 1: establish the contract
-------------------------------

* [x] Publish a feature maturity map linked from the README.
* [ ] Define a strict device policy for explicit CPU, Metal, CUDA and HIP
  requests, including nested contexts, asynchronous work, transfers, empty
  operations and errors. Inventory every public execution and fallback path.
  Initial inventory: ``strict_device_design.rst``.
* [ ] Implement the policy at execution boundaries, with fallback unchanged by
  default. Never claim strict coverage for paths that do not enforce it.
* [ ] Test unavailable devices, unsupported dtype/layout, native execution,
  context restoration, concurrency and profiler behavior. Document coverage.

Phase 2: hardware and releases
------------------------------

* [ ] Run the existing native GPU workflow on NVIDIA and AMD hardware. Record
  GPU model, driver, toolkit, OS, build flags, commit, results and skips.
* [ ] Extend parity cases for nulls, empty inputs, precision, transfers, memory
  lifetime and failures. Distinguish compilation from actual kernel execution.
* [ ] Verify built wheels in fresh environments on each claimed platform and
  Python version. Update the support matrix only when evidence exists.

Phase 3: core correctness and speed
-----------------------------------

* [ ] Expand differential tests against NumPy and pandas for nulls, empty
  inputs, integer boundaries, joins, groups, indexing and dtype behavior.
  Record intentional differences and test them explicitly.
* [ ] Profile ``checked_merge``, ``compare_rows`` and report materialization
  on representative inputs. Record time and peak memory before changes.
* [ ] Optimize measured bottlenecks, preserving existing results. Consider
  bounded or summary-only reports as explicit options, with parity tests.
* [ ] Repeat comparable benchmarks with hardware, versions, commit, warmups,
  repetitions, data and memory methodology recorded; report regressions too.

Phase 4: usability and disk-backed workloads
--------------------------------------------

* [ ] Add runnable tutorials for CSV cleaning and export, SQL and actual-device
  profiling, and streamed disk-backed analytics. State dependencies, outputs
  and limitations, and check examples in CI.
* [ ] Explain materialization and memory boundaries at relevant APIs. Measure
  actual workloads with the existing disk qualification harness; add targeted
  warnings only where they are actionable and do not imply a hard memory cap.

Phase 5: maintainability
------------------------

* [ ] Split native Python bindings by domain in small, behavior-preserving
  changes; retain exported symbols and run native and Python regression tests.
* [ ] Extract cohesive DataFrame implementation pieces incrementally while
  preserving public imports, signatures, behavior and serialization.
* [ ] Keep each refactor independently reviewable and compare installed-wheel
  behavior as well as checkout tests.

Completion criteria
-------------------

No phase substitutes for another: tests on one backend do not qualify another,
and benchmark gains do not establish correctness. Hardware-dependent items
remain open until the corresponding physical runners and evidence are available.
