"""Execution-process and real keyboard regressions for the terminal workspace."""
import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from openkl.tui import DEFAULTS, TerminalWorkspace, WorkspaceCompleter, load_settings, save_settings
from openkl.tui_runtime import OUTPUT_LIMIT, Runtime


async def until(predicate, timeout=10):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for terminal state")
        await asyncio.sleep(0.01)


def test_slash_and_argument_completion():
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document
    completer = WorkspaceCompleter(SimpleNamespace(variables=["okl", "np", "sales"], datasets={"sales": None}))
    for text, expected in [("/de", "/device"), ("/device c", "cpu"), ("/mode s", "sql"), ("sal", "sales"),
                           ("/va", "/vars"), ("/hi", "/history"), ("/sq", "/sql"), ("/sa", "/save"),
                           ("/drop s", "sales"), ("/inspect s", "sales"), ("/save s", "sales")]:
        choices = list(completer.get_completions(Document(text), CompleteEvent()))
        assert expected in [choice.text for choice in choices], text


def test_settings_validation_and_publication(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('["wrong shape"]')
    assert load_settings(path) == DEFAULTS
    path.write_text(json.dumps({"device": "unknown", "threads": False, "rows": -1, "profile": "yes"}))
    assert load_settings(path) == DEFAULTS
    settings = dict(DEFAULTS, device="cpu", threads=2, rows=20, profile=False, mode="sql")
    save_settings(path, settings)
    assert load_settings(path) == settings
    assert list(tmp_path.iterdir()) == [path]


def test_cli_noninteractive_and_explicit_ui(monkeypatch, capsys):
    from openkl import cli
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(sys, "argv", ["openkl"])
    cli.main()
    assert "Available Commands" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["openkl", "ui"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "requires an interactive terminal" in capsys.readouterr().err


def test_cli_interactive_launch(monkeypatch):
    from openkl import cli, tui
    opened = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys, "argv", ["openkl"])
    monkeypatch.setattr(tui, "run", lambda: opened.append(True))
    cli.main()
    assert opened == [True]


def test_worker_persistence_actual_cpu_and_error_recovery():
    async def check():
        runtime = Runtime()
        try:
            result = await runtime.execute({"source": 'a = okl.array(np.arange(8, dtype=np.float32), dtype="float32", device="cpu")\na + a', "device": "cpu"})
            assert result["error"] is None
            assert "14." in result["output"] and result["actual_devices"] == ["CPU"]
            result = await runtime.execute({"source": 'raise ValueError("visible error")', "device": "cpu"})
            assert result["error"] == "ValueError: visible error"
            result = await runtime.execute({"source": "a.to_numpy().tolist()", "device": "cpu"})
            assert "7.0" in result["output"] and result["error"] is None
            result = await runtime.execute({"source": "input('name?')", "device": "cpu"})
            assert "Interactive input is unavailable" in result["error"]
            result = await runtime.execute({"source": 'print("x" * 100000)', "device": "cpu"})
            assert result["output"].endswith("[Output truncated]")
            assert len(result["output"]) < OUTPUT_LIMIT + 100
        finally:
            await runtime.stop()
    asyncio.run(check())


def test_worker_load_sql_and_native_stdout(tmp_path):
    path = tmp_path / "sales data.csv"
    path.write_text("amount\n2\n5\n")

    async def check():
        runtime = Runtime()
        try:
            result = await runtime.execute({"source": f'/load "{path}" sales', "device": "cpu"})
            assert result["error"] is None and "sales" in result["datasets"]
            result = await runtime.execute({"source": "SELECT SUM(amount) AS total FROM sales", "mode": "sql", "device": "cpu"})
            assert result["error"] is None and "total" in result["output"] and "7" in result["output"]
            result = await runtime.execute({"source": '/inspect sales', "device": "cpu"})
            assert result["error"] is None and "amount" in result["output"]
            result = await runtime.execute({"source": "import os\nos.write(1, b'native-output\\n')\nprint('python-output')", "device": "cpu"})
            assert "native-output" in result["output"] and "python-output" in result["output"]
            result = await runtime.execute({"source": "import ctypes\n_ = ctypes.CDLL(None).printf(b'buffered-native')", "device": "cpu"})
            assert "buffered-native" in result["output"]
            result = await runtime.execute({"source": f'/load "{path}" sales', "device": "cpu"})
            assert "already exists" in result["error"]
        finally:
            await runtime.stop()
    asyncio.run(check())


def test_worker_vars_drop_save_and_oneshot_sql(tmp_path):
    source = tmp_path / "sales data.csv"
    source.write_text("amount\n2\n5\n")

    async def check():
        runtime = Runtime()
        try:
            result = await runtime.execute({"source": f'/load "{source}" sales', "device": "cpu"})
            assert result["error"] is None and "sales" in result["datasets"]
            result = await runtime.execute({"source": "extra = 3", "device": "cpu"})
            assert result["error"] is None
            result = await runtime.execute({"source": "/vars", "device": "cpu"})
            assert result["error"] is None
            assert "sales dataset" in result["output"] and "extra" in result["output"]
            assert "okl" not in result["output"].split()
            result = await runtime.execute({
                "source": "/sql SELECT SUM(amount) AS total FROM sales", "mode": "python", "device": "cpu"})
            assert result["error"] is None and "7" in result["output"]
            saved_csv = tmp_path / "out.csv"
            saved_parquet = tmp_path / "out.parquet"
            result = await runtime.execute({"source": f'/save sales "{saved_csv}"', "device": "cpu"})
            assert result["error"] is None and saved_csv.is_file()
            result = await runtime.execute({"source": f'/save sales "{saved_parquet}"', "device": "cpu"})
            assert result["error"] is None and saved_parquet.is_file()
            result = await runtime.execute({"source": '/save sales "notes.txt"', "device": "cpu"})
            assert ".csv" in result["error"]
            result = await runtime.execute({"source": f'/load "{saved_csv}" again', "device": "cpu"})
            assert result["error"] is None
            result = await runtime.execute({
                "source": "/sql SELECT SUM(amount) AS total FROM again", "mode": "python", "device": "cpu"})
            assert result["error"] is None and "7" in result["output"]
            result = await runtime.execute({"source": "/drop sales", "device": "cpu"})
            assert result["error"] is None and "sales" not in result["datasets"] and "again" in result["datasets"]
            result = await runtime.execute({"source": "/drop sales", "device": "cpu"})
            assert "not a loaded dataset" in result["error"]
            result = await runtime.execute({"source": "/vars", "device": "cpu"})
            assert "sales" not in result["output"] and "extra" in result["output"]
            result = await runtime.execute({"source": "/sql", "device": "cpu"})
            assert "Usage: /sql" in result["error"]
        finally:
            await runtime.stop()
    asyncio.run(check())


def test_history_lists_recent_input(tmp_path):
    with create_pipe_input() as pipe:
        ui = TerminalWorkspace(state_dir=tmp_path, input=pipe, output=DummyOutput())
        ui.editor.buffer.history.append_string("value = 21")
        ui.editor.buffer.history.append_string("value * 2")
        ui._submit("/history")
        assert "value = 21" in ui.results.text and "value * 2" in ui.results.text
        assert "No history yet." not in ui.results.text


def test_worker_cancellation_resets_namespace():
    async def check():
        runtime = Runtime()
        await runtime.execute({"source": "x = 42", "device": "cpu"})
        task = asyncio.create_task(runtime.execute({"source": "import time\ntime.sleep(60)", "device": "cpu"}))
        try:
            await until(lambda: runtime.process is not None)
            await asyncio.sleep(0.5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await runtime.stop()
            result = await runtime.execute({"source": "x", "device": "cpu"})
            assert "NameError" in result["error"]
            assert runtime.process.returncode is None
        finally:
            task.cancel()
            await runtime.stop()
    asyncio.run(check())


@pytest.mark.parametrize("device", ["metal", "cuda", "hip"])
def test_worker_selected_gpu_has_native_evidence(device):
    from openkl.tui_runtime import device_choices
    if not device_choices()[device]:
        pytest.skip(device + " GPU unavailable")

    async def check():
        runtime = Runtime()
        try:
            response = await runtime.execute({
                "source": f'a = okl.array(np.ones(4099, dtype=np.float32), dtype="float32", device="{device}")\na + a',
                "device": device})
            assert response["error"] is None
            assert device in [name.lower() for name in response["actual_devices"]]
        finally:
            await runtime.stop()
    asyncio.run(check())


def test_real_keyboard_settings_run_modes_and_quit(tmp_path):
    async def check():
        with create_pipe_input() as pipe:
            ui = TerminalWorkspace(state_dir=tmp_path, input=pipe, output=DummyOutput())
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                assert ui.editor.window.render_info.window_height == 1
                screen = ui.app.renderer._last_screen
                prompt_rows = [y for y, row in screen.data_buffer.items()
                               if any(cell.char == ">" for cell in row.values())]
                assert prompt_rows and min(prompt_rows) < 24
                pipe.send_text("/settings\r")
                await until(lambda: ui.settings_open)
                pipe.send_bytes(b"\x1b[C\r")  # right: Auto -> CPU, then apply
                await until(lambda: not ui.settings_open)
                assert ui.settings["device"] == "cpu"
                assert load_settings(tmp_path / "settings.json")["device"] == "cpu"
                pipe.send_text("value = 21")
                pipe.send_bytes(b"\x1b\r")  # Alt+Enter adds a newline without running.
                pipe.send_text("value * 2\r")
                await until(lambda: "Completed" in ui.status)
                assert "42" in ui.results.text
                pipe.send_bytes(b"\x1bOR")  # F3
                await until(lambda: ui.settings["mode"] == "sql")
                pipe.send_bytes(b"\x1bOS")  # F4
                await until(lambda: ui.datasets_open)
                pipe.send_bytes(b"\x1bOR")  # F3: return to Python for a long-running task.
                await until(lambda: ui.settings["mode"] == "python")
                pipe.send_text("import time; time.sleep(60)\r")
                await until(lambda: ui.busy)
                pipe.send_bytes(b"\x03")  # Ctrl+C cancels and clears worker state.
                await until(lambda: not ui.busy and not ui.stopping)
                assert ui.runtime.process is None and "Workspace reset" in ui.status
                pipe.send_bytes(b"\x1b[17~")  # F6
                await until(lambda: ui.app.layout.has_focus(ui.results))
                pipe.send_bytes(b"\x11")  # Ctrl+Q
                await asyncio.wait_for(task, 5)
                assert ui.runtime.process is None
            finally:
                if not task.done():
                    ui.app.exit()
                    await task
    asyncio.run(check())


def test_unavailable_device_cannot_apply(tmp_path):
    with create_pipe_input() as pipe:
        ui = TerminalWorkspace(state_dir=tmp_path, input=pipe, output=DummyOutput())
        ui.available["cuda"] = False
        ui._toggle_settings()
        ui.pending["device"] = "cuda"
        ui._apply_settings()
        assert ui.settings["device"] == "auto" and ui.settings_open
        assert "unavailable" in ui.status
        assert not (tmp_path / "settings.json").exists()


def test_command_layout_banner_and_complete_settings(tmp_path):
    from openkl import __version__
    from openkl.tui import CLI_UI_VERSION, LARGE_TITLE, SETTING_KEYS, WELCOME_LINE
    with create_pipe_input() as pipe:
        ui = TerminalWorkspace(state_dir=tmp_path, input=pipe, output=DummyOutput())
        assert not ui.app.full_screen
        banner = "".join(text for _, text in ui._header())
        assert f"OpenKL version {CLI_UI_VERSION}v" in banner
        assert f"Engine {__version__}" in banner
        assert LARGE_TITLE[0] in banner
        assert "Welcome to OpenKL" in banner
        assert WELCOME_LINE in banner
        assert "CPU & GPU analytics" in banner
        assert "Apache-2.0" in banner and "Available backends:" in banner
        assert ui._header()[0][0] == "class:brand"
        assert "Python" in "".join(text for _, text in ui._header())
        ui._submit("/settings")
        assert ui.settings_open
        menu = "".join(text for _, text in ui._settings_text())
        for label in ("Device", "Input mode", "CPU threads", "Preview rows", "Profiling", "/load", "/info", "/reset"):
            assert label in menu
        ui.settings_row = SETTING_KEYS.index("mode")
        ui._change_setting(1)
        ui._apply_settings()
        assert ui.settings["mode"] == "sql"
        assert ui.app.layout.has_focus(ui.editor)
        ui._submit("/info")
        assert __version__ in ui.results.text and "CPU threads" in ui.results.text
