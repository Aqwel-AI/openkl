"""Persistent execution process for the terminal workspace (no terminal imports)."""
from __future__ import annotations

import ast
import asyncio
import builtins
import contextlib
import ctypes
import json
import keyword
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import time
import traceback

PROTOCOL = "OPENKL_TUI:"
OUTPUT_LIMIT = 64_000
DEVICES = ("auto", "cpu", "metal", "cuda", "hip")

HELP = """Python: expressions, assignments, or multiline code. okl and np are available.
SQL: select SQL mode (F3), then query a loaded dataset by its name.

/load "path/to/data.csv" [name] Load CSV/Parquet; default name: tbl
/save name "path/to/out.parquet" Write one dataset to CSV or Parquet
/datasets List dataset names and shapes
/inspect name Preview a dataset and its schema
/drop name Remove one loaded dataset
/vars List names kept between runs
/sql SELECT... Run one SQL query without switching mode
/history Show recent inputs
/device auto|cpu|metal|cuda|hip Change execution preference
/mode python|sql Change input mode
/settings All preferences and available commands
/info CLI version, system, backends, and preferences
/clear Clear the conversation
/reset Restart the code workspace
/help Show this help
/exit Close OpenKL

F2 settings · F3 Python/SQL · F4 datasets · F6 conversation/prompt
Enter run · Alt+Enter newline · Tab complete · Ctrl+C stop/clear · Ctrl+Q quit
Changing devices applies to future OpenKL operations; existing data is not moved.
Python is local code execution. input() and interactive subprocesses are unsupported.
"""


def device_choices():
    import openkl as okl
    result = {"auto": True, "cpu": True}
    for device in DEVICES[2:]:
        try:
            result[device] = bool(getattr(okl, f"is_{device}_available")())
        except Exception:
            result[device] = False
    return result


def _no_input(*args, **kwargs):
    raise RuntimeError("Interactive input is unavailable in the workspace. Set a variable in the editor instead.")


def _flush_native_output():
    try:
        ctypes.CDLL(None).fflush(None)
    except (AttributeError, OSError):
        pass


class Workspace:
    def __init__(self):
        import numpy as np
        import openkl as okl
        self.okl = okl
        self.namespace = {"__name__": "__openkl_workspace__", "__builtins__": dict(vars(builtins), input=_no_input),
                          "okl": okl, "np": np}
        self.datasets = {}

    def _preview(self, value, rows):
        if hasattr(value, "head"):
            return str(value.head(rows))
        if hasattr(value, "shape") and getattr(value, "ndim", 0):
            import numpy as np
            slices = (slice(0, rows),) + (slice(0, 12),) * (value.ndim - 1)
            preview = value[slices]
            if hasattr(preview, "to_numpy"):
                preview = preview.to_numpy()
            return np.array2string(np.asarray(preview), threshold=200, max_line_width=120)
        return repr(value)

    def _command(self, source, rows, device):
        parts = shlex.split(source)
        if parts[0] == "/load":
            if len(parts) not in (2, 3):
                raise ValueError('Usage: /load "file.csv" [name]')
            name = parts[2] if len(parts) == 3 else "tbl"
            if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_") or name in ("np", "okl"):
                raise ValueError("Choose a Python identifier other than np, okl, or an underscore-prefixed name.")
            if name in self.namespace:
                raise ValueError(f"{name!r} already exists. Choose another name, /drop it, or /reset the workspace.")
            path = Path(parts[1]).expanduser()
            reader = {".csv": self.okl.read_csv, ".parquet": self.okl.read_parquet}.get(path.suffix.lower())
            if reader is None:
                raise ValueError("Supported dataset formats: .csv and .parquet")
            value = reader(str(path), device=device)
            self.namespace[name] = self.datasets[name] = value
            print(f"Loaded {name}: {value.shape}\n{self._preview(value, rows)}")
        elif parts[0] == "/datasets" and len(parts) == 1:
            print("\n".join(f"{name}: {value.shape}" for name, value in self.datasets.items()) or "No datasets loaded. Use /load.")
        elif parts[0] == "/inspect" and len(parts) == 2:
            value = self.namespace[parts[1]]
            print(f"{parts[1]}: {getattr(value, 'shape', '')}\n{getattr(value, 'dtypes', '')}\n{self._preview(value, rows)}")
        elif parts[0] == "/vars" and len(parts) == 1:
            names = [name for name in self.namespace if not name.startswith("_") and name not in ("okl", "np")]
            if not names:
                print("No user variables. okl and np are always available.")
            else:
                print("\n".join(f"{name} dataset" if name in self.datasets else name for name in sorted(names)))
        elif parts[0] == "/drop" and len(parts) == 2:
            name = parts[1]
            if name not in self.datasets:
                raise ValueError(f"{name} is not a loaded dataset. Use /datasets.")
            del self.datasets[name]
            self.namespace.pop(name, None)
            print(f"Dropped {name}.")
        elif parts[0] == "/save" and len(parts) == 3:
            name, raw_path = parts[1], parts[2]
            if name not in self.datasets:
                raise ValueError(f"{name} is not a loaded dataset. Use /datasets.")
            path = Path(raw_path).expanduser()
            suffix = path.suffix.lower()
            if suffix not in (".csv", ".parquet"):
                raise ValueError("Save as a.csv or.parquet file.")
            if not path.parent.exists():
                raise ValueError(f"Directory does not exist: {path.parent}")
            method = getattr(self.datasets[name], "to_csv" if suffix == ".csv" else "to_parquet", None)
            if not callable(method):
                raise ValueError(f"{name} cannot be saved as a {suffix} file.")
            method(str(path))
            print(f"Saved {name} to {path}")
        else:
            raise ValueError("Unknown command or arguments. Use /help.")

    def _run_sql(self, source, rows):
        result = eval("_sql(_text)", self.namespace, {"_sql": self.okl.sql, "_text": source})
        self.namespace["result"] = result
        print(self._preview(result, rows))

    def execute(self, request):
        source = request["source"]
        device = request.get("device", "auto")
        if device not in DEVICES or not device_choices()[device]:
            raise ValueError(f"{device} is unavailable. Select Auto or an available backend.")
        rows = int(request.get("rows", 10))
        threads = int(request.get("threads", self.okl.get_reduction_threads()))
        if not 1 <= rows <= 1000 or not 1 <= threads <= 256:
            raise ValueError("Preview rows must be 1–1000; CPU threads must be 1–256.")
        self.okl.set_reduction_threads(threads)
        started = time.perf_counter()
        error = None
        events = []
        profiler = self.okl.profile() if request.get("profile", True) else contextlib.nullcontext()
        # Redirect OS descriptors too: native libraries must never write into
        # the JSON transport. The protocol owns a separate duplicated descriptor.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as capture:
            sys.stdout.flush()
            sys.stderr.flush()
            _flush_native_output()
            saved = (os.dup(1), os.dup(2))
            try:
                os.dup2(capture.fileno(), 1)
                os.dup2(capture.fileno(), 2)
                with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
                    try:
                        with self.okl.device(device), profiler:
                            head, _, query = source.lstrip().partition(" ")
                            if head == "/sql":
                                if not query.strip():
                                    raise ValueError("Usage: /sql SELECT...")
                                self._run_sql(query.strip(), rows)
                            elif source.lstrip().startswith("/"):
                                self._command(source, rows, device)
                            elif request.get("mode", "python") == "sql":
                                # SQL discovers tables in its caller's scope.
                                # Keep names such as 'query' usable as datasets,
                                # without colliding with sql() keyword arguments.
                                self._run_sql(source, rows)
                            else:
                                tree = ast.parse(source, filename="<openkl>", mode="exec")
                                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                                exec(compile(tree, "<openkl>", "exec"), self.namespace)
                                if last is not None:
                                    result = eval(compile(ast.Expression(last.value), "<openkl>", "eval"), self.namespace)
                                    if result is not None:
                                        self.namespace["_"] = result
                                        print(self._preview(result, rows))
                    except BaseException as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        traceback.print_exc(limit=6)
                    finally:
                        if request.get("profile", True):
                            events = profiler.events()
                capture.flush()
                _flush_native_output()
            finally:
                for target, original in zip((1, 2), saved):
                    os.dup2(original, target)
                    os.close(original)
            capture.seek(0)
            output = capture.read(OUTPUT_LIMIT + 1)
        if len(output) > OUTPUT_LIMIT:
            output = output[:OUTPUT_LIMIT] + "\n[Output truncated]"
        self.datasets = {name: self.namespace[name] for name in self.datasets
                         if hasattr(self.namespace.get(name), "shape")}
        actual = sorted({event["device"] for event in events})
        fallbacks = sorted({event.get("fallback_reason") or event.get("reason", "") for event in events} - {""})
        return {"output": output, "error": error, "elapsed_ms": (time.perf_counter() - started) * 1000,
                "actual_devices": actual, "fallbacks": fallbacks[:5],
                "datasets": {name: str(value.shape) for name, value in self.datasets.items()},
                "variables": sorted(name for name in self.namespace if not name.startswith("_"))}


class Runtime:
    """One request at a time; cancellation terminates the entire workspace."""
    def __init__(self):
        self.process = None
        self.stderr = None

    async def _read(self):
        while True:
            line = await self.process.stdout.readline()
            if not line:
                self.stderr.seek(0)
                detail = self.stderr.read(4096).decode(errors="replace").strip()
                raise RuntimeError("Execution process exited. " + (detail or "Run again to start a fresh workspace."))
            if line.startswith(PROTOCOL.encode()):
                return json.loads(line[len(PROTOCOL):])

    async def start(self):
        if self.process is None or self.process.returncode is not None:
            if self.stderr is not None:
                self.stderr.close()
            self.stderr = tempfile.TemporaryFile()
            try:
                self.process = await asyncio.create_subprocess_exec(
                    sys.executable, "-u", "-m", "openkl.tui_runtime", stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=self.stderr,
                    start_new_session=os.name == "posix", limit=1024 * 1024)
                return await asyncio.wait_for(self._read(), timeout=45)
            except BaseException:
                await self.stop()
                raise

    async def execute(self, request):
        await self.start()
        self.process.stdin.write((json.dumps(request) + "\n").encode())
        await self.process.stdin.drain()
        return await self._read()

    async def stop(self):
        process, self.process = self.process, None
        if process is not None:
            if process.returncode is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()
        if self.stderr is not None:
            self.stderr.close()
            self.stderr = None


def main():
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as protocol:
        workspace = Workspace()
        protocol.write(PROTOCOL + json.dumps({"ready": True, "devices": device_choices()}) + "\n")
        for line in sys.stdin:
            try:
                result = workspace.execute(json.loads(line))
            except BaseException as exc:
                result = {"error": f"{type(exc).__name__}: {exc}", "output": "", "elapsed_ms": 0}
            protocol.write(PROTOCOL + json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
