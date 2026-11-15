Strict device execution: implementation inventory
=================================================

Status: design and groundwork, not an implemented strict mode. The current
default behavior and fallback rules remain in effect.

Device selection does not yet have a single enforcement point:

* ``DeviceContextManager`` stores a thread-local preference. The Python context
  also uses ``contextvars``. A strict policy must specify how it propagates to
  native calls, asynchronous tasks, worker threads and nested contexts.
* NDArray binary operations promote operand devices, use the cost dispatcher
  for ``auto``, and have native and CPU branches in ``src/core/ndarray.cpp``.
  Other array operations, including matrix multiplication, use separate paths.
* Column operations dispatch independently in ``src/core/engine.cpp``. Some
  return early for nulls or empty inputs, before device resolution.
* DataFrame, SQL, workflows, I/O and research APIs have their own execution
  paths. Profiler events are useful evidence but do not cover every operation;
  checking events after a call cannot enforce a general strict guarantee.

Before exposing a public strict context, enumerate public operations and ensure
each either enforces the policy before doing work or rejects strict execution
as unsupported. The policy must define whether transfers and host-side setup
are permitted, what empty operations mean, how asynchronous failures surface,
and how explicit CPU and ``auto`` requests behave. Tests must include missing
hardware and unsupported dtypes and layouts, plus actual hardware execution.
Do not rely on the device label attached to an output as proof of execution.

Groundwork: explicit ``metal``, ``cuda`` and ``hip`` context names retain their
requested identity regardless of build configuration. The generic ``gpu`` alias
continues to select a compiled backend. Device identity alone does not prevent
fallback or establish availability.
