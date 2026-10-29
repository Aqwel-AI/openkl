"""Keyboard-driven OpenKL workspace, built on prompt_toolkit."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile

from prompt_toolkit import Application
from prompt_toolkit.completion import Completer, PathCompleter, WordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.lexers import DynamicLexer, SimpleLexer
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame, TextArea

from .tui_runtime import DEVICES, HELP, Runtime, device_choices

COMMANDS = ("/help", "/load", "/datasets", "/inspect", "/device", "/mode", "/settings", "/clear", "/reset", "/exit")
DEFAULTS = {"device": "auto", "threads": 4, "rows": 10, "profile": True, "mode": "python"}


def state_directory():
    override = os.environ.get("OPENKL_UI_STATE_DIR")
    return Path(override).expanduser() if override else Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "openkl"


def load_settings(path):
    settings = DEFAULTS.copy()
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            return settings
        for key, choices in (("device", DEVICES), ("mode", ("python", "sql"))):
            if data.get(key) in choices:
                settings[key] = data[key]
        for key, upper in (("threads", 256), ("rows", 1000)):
            value = data.get(key)
            if type(value) is int and 1 <= value <= upper:
                settings[key] = value
        if type(data.get("profile")) is bool:
            settings["profile"] = data["profile"]
    except (OSError, ValueError):
        pass
    return settings


def save_settings(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(settings, stream, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class WorkspaceCompleter(Completer):
    def __init__(self, ui):
        self.ui = ui

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/load "):
            # PathCompleter handles a single unquoted path. Quoted paths with
            # spaces can be entered manually and are parsed with shlex.
            yield from PathCompleter(expanduser=True).get_completions(Document(text[6:]), complete_event)
        else:
            words = list(COMMANDS)
            if text.startswith("/device "):
                words = list(DEVICES)
            elif text.startswith("/mode "):
                words = ["python", "sql"]
            else:
                words += self.ui.variables
            yield from WordCompleter(words, WORD=True).get_completions(document, complete_event)


class TerminalWorkspace:
    def __init__(self, *, state_dir=None, input=None, output=None):
        self.state_dir = Path(state_dir) if state_dir is not None else state_directory()
        self.settings_path = self.state_dir / "settings.json"
        self.settings = load_settings(self.settings_path)
        self.available = device_choices()
        self.status = "Ready · /help for commands"
        if not self.available[self.settings["device"]]:
            self.status = f"Saved {self.settings['device']} backend unavailable; using Auto"
            self.settings["device"] = "auto"
        self.runtime = Runtime()
        self.task = None
        self.busy = False
        self.stopping = False
        self.settings_open = False
        self.datasets_open = False
        self.settings_row = 0
        self.pending = self.settings.copy()
        self.variables = ["okl", "np"]
        self.datasets = {}
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            history = FileHistory(str(self.state_dir / "history"))
        except OSError:
            history = InMemoryHistory()
        self.editor = TextArea(height=6, multiline=True, scrollbar=True,
                               prompt=lambda: f"{self.settings['mode']}> ",
                               history=history, completer=WorkspaceCompleter(self),
                               complete_while_typing=False,
                               read_only=Condition(lambda: self.busy or self.settings_open), lexer=self._lexer())
        self.results = TextArea(text="Welcome to OpenKL\n\n" + HELP, read_only=True,
                                scrollbar=True, wrap_lines=False)
        self.dataset_view = TextArea(text="No datasets loaded. Use /load path [name].", read_only=True, height=6, scrollbar=True, wrap_lines=False)
        self.bindings = self._bindings()
        root = HSplit([
            Window(FormattedTextControl(self._header), height=1, style="class:header"),
            Window(FormattedTextControl(self._device_bar), height=1),
            ConditionalContainer(Frame(Window(FormattedTextControl(self._settings_text)), title="Settings · ↑↓ row · ←→ select · Enter apply · Esc discard"),
                                 filter=Condition(lambda: self.settings_open)),
            ConditionalContainer(Frame(self.dataset_view, title="Datasets · /load path [name] · /inspect name"),
                                 filter=Condition(lambda: self.datasets_open)),
            Frame(self.results, title="Results · F6 focus · arrows / PgUp / PgDn scroll"),
            Frame(self.editor, title="Editor · Enter run · Alt+Enter newline · Tab complete"),
            Window(FormattedTextControl(lambda: [("class:status", self.status)]), height=1),
            Window(FormattedTextControl(lambda: "F2 settings  F3 mode  F4 datasets  F6 results  Ctrl+C stop/clear  Ctrl+Q quit"), height=1, style="class:footer"),
        ])
        self.app = Application(layout=Layout(root, focused_element=self.editor),
                               key_bindings=self.bindings, full_screen=True, mouse_support=True,
                               input=input, output=output, style=Style.from_dict({
                                   "header": "bold #65d28b", "brand": "bold #65d28b",
                                   "selected": "reverse bold", "disabled": "#888888",
                                   "status": "#aaaaaa", "footer": "reverse",
                                   "frame.border": "#666666", "frame.label": "bold",
                               }))

    def _lexer(self):
        try:
            from prompt_toolkit.lexers import PygmentsLexer
            from pygments.lexers import PythonLexer, SqlLexer
            return DynamicLexer(lambda: PygmentsLexer(PythonLexer if self.settings["mode"] == "python" else SqlLexer))
        except ImportError:
            return SimpleLexer()

    def _header(self):
        return [("class:brand", " OpenKL "), ("", f" | {Path.cwd()} | {self.settings['mode'].upper()}")]

    def _device_bar(self):
        parts = [("", " Device: ")]
        for device in DEVICES:
            selected = device == self.settings["device"]
            style = "class:selected" if selected else "" if self.available[device] else "class:disabled"
            label = "HIP*" if device == "hip" else device.upper()
            parts.append((style, f" [{label}{'' if self.available[device] else ' ×'}] "))
        parts.append(("", " · F2 change · × unavailable · *experimental"))
        return parts

    def _settings_text(self):
        lines = []
        for index, key in enumerate(("device", "threads", "rows", "profile")):
            style = "class:selected" if self.settings_row == index else ""
            value = self.pending[key]
            if key == "device":
                value = "  ".join(f"[{d.upper()}]" if d == value else d.upper() for d in DEVICES)
            lines.append((style, f" {'›' if index == self.settings_row else ' '} {key.title():10} {value}\n"))
        lines.append(("class:status", " Unavailable GPUs cannot be applied. Changes affect future operations.\n"))
        return lines

    def _persist(self):
        try:
            save_settings(self.settings_path, self.settings)
        except OSError as exc:
            self.status += f" · Could not save preferences: {exc}"

    def _append(self, text):
        value = (self.results.text + "\n\n" + text)[-200_000:]
        self.results.buffer.set_document(Document(value, len(value)), bypass_readonly=True)

    def _toggle_settings(self):
        if self.busy:
            self.status = "Stop or finish the current run before changing settings"
            return
        self.settings_open = not self.settings_open
        self.pending = self.settings.copy()

    def _change_setting(self, step):
        key = ("device", "threads", "rows", "profile")[self.settings_row]
        if key == "device":
            self.pending[key] = DEVICES[(DEVICES.index(self.pending[key]) + step) % len(DEVICES)]
        elif key == "profile":
            self.pending[key] = not self.pending[key]
        else:
            upper = 256 if key == "threads" else 1000
            self.pending[key] = min(upper, max(1, self.pending[key] + step))

    def _apply_settings(self):
        device = self.pending["device"]
        if not self.available[device]:
            self.status = f"{device.upper()} unavailable: no usable backend/device. Select Auto or CPU."
            return
        self.settings = self.pending.copy()
        self.settings_open = False
        self.status = f"Settings applied · preferred device {device.upper()}"
        self._persist()

    def _bindings(self):
        kb = KeyBindings()
        editing = Condition(lambda: not self.settings_open and self.app.layout.has_focus(self.editor))
        settings = Condition(lambda: self.settings_open)

        @kb.add("f2")
        def toggle(event):
            self._toggle_settings()

        @kb.add("left", filter=settings, eager=True)
        def left(event):
            self._change_setting(-1)

        @kb.add("right", filter=settings, eager=True)
        def right(event):
            self._change_setting(1)

        @kb.add("up", filter=settings, eager=True)
        def up(event):
            self.settings_row = (self.settings_row - 1) % 4

        @kb.add("down", filter=settings, eager=True)
        def down(event):
            self.settings_row = (self.settings_row + 1) % 4

        @kb.add("enter", filter=settings, eager=True)
        def apply(event):
            self._apply_settings()

        @kb.add("escape", filter=settings, eager=True)
        def discard(event):
            self.settings_open = False
            self.status = "Settings changes discarded"

        @kb.add("f3", filter=~settings)
        def mode(event):
            if not self.busy:
                self.settings["mode"] = "sql" if self.settings["mode"] == "python" else "python"
                self._persist()

        @kb.add("f4", filter=~settings)
        def datasets(event):
            self.datasets_open = not self.datasets_open

        @kb.add("f6", filter=~settings)
        def focus(event):
            self.app.layout.focus(self.editor if self.app.layout.has_focus(self.results) else self.results)

        @kb.add("escape", "enter", filter=editing)
        def newline(event):
            if not self.busy:
                self.editor.buffer.insert_text("\n")

        @kb.add("enter", filter=editing)
        def submit(event):
            buffer = self.editor.buffer
            if buffer.complete_state and buffer.complete_state.current_completion:
                buffer.apply_completion(buffer.complete_state.current_completion)
                return
            if self.busy or self.stopping or not buffer.text.strip():
                return
            source = buffer.text
            try:
                buffer.append_to_history()
            except OSError:
                buffer.history = InMemoryHistory()
            buffer.reset()
            self._submit(source)

        @kb.add("c-c", eager=True)
        def interrupt(event):
            if self.busy:
                self.app.create_background_task(self._cancel())
            else:
                self.editor.buffer.reset()
                self.settings_open = False
                self.app.layout.focus(self.editor)
                self.status = "Input cleared"

        @kb.add("c-q", eager=True)
        def quit(event):
            self.app.create_background_task(self._quit())

        return kb

    def _submit(self, source):
        stripped = source.strip()
        if stripped == "/exit":
            self.app.create_background_task(self._quit())
        elif stripped == "/help":
            self._append(HELP)
        elif stripped == "/settings":
            self._toggle_settings()
        elif stripped == "/clear":
            self.results.buffer.set_document(Document(""), bypass_readonly=True)
        elif stripped == "/reset":
            self.app.create_background_task(self._cancel())
        elif stripped.startswith("/device "):
            device = stripped[8:].strip().lower()
            if device not in self.available or not self.available[device]:
                self.status = f"Unavailable or unknown device: {device}. Use F2 to see choices."
            else:
                self.settings["device"] = device
                self.status = f"Preferred device: {device.upper()} · existing data stays in place"
                self._persist()
        elif stripped.startswith("/mode "):
            mode = stripped[6:].strip().lower()
            if mode not in ("python", "sql"):
                self.status = "Choose /mode python or /mode sql"
            else:
                self.settings["mode"] = mode
                self._persist()
        else:
            self.busy = True
            self.status = f"Running · {self.settings['device'].upper()} preference · Ctrl+C stops and resets workspace"
            self._append(f"{self.settings['mode']}> {source}")
            self.task = self.app.create_background_task(self._execute(source))

    async def _execute(self, source):
        try:
            response = await self.runtime.execute({"source": source, **self.settings})
            self._append(response.get("output") or response.get("error") or "Completed.")
            self.variables = response.get("variables", self.variables)
            self.datasets = response.get("datasets", self.datasets)
            self.dataset_view.buffer.set_document(
                Document(
                    "\n".join(f"{name:20} {shape}" for name, shape in self.datasets.items()) or "No datasets loaded. Use /load path [name]."),
                bypass_readonly=True)
            actual = ", ".join(response.get("actual_devices", [])) or "not recorded"
            self.status = f"{'Failed' if response.get('error') else 'Completed'} · {response.get('elapsed_ms', 0):.2f} ms · actual device: {actual}"
            if response.get("fallbacks"):
                self._append("Placement: " + "; ".join(response["fallbacks"]))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._append(f"Execution error: {exc}")
            self.status = "Execution process failed · next run starts a fresh workspace"
            await self.runtime.stop()
            self._clear_workspace()
        finally:
            self.busy = False
            self.app.invalidate()

    def _clear_workspace(self):
        self.variables = ["okl", "np"]
        self.datasets = {}
        self.dataset_view.buffer.set_document(Document("No datasets loaded. Use /load path [name]."), bypass_readonly=True)

    async def _cancel(self):
        if self.stopping:
            return
        self.stopping = True
        try:
            if self.task is not None and not self.task.done():
                self.task.cancel()
                try:
                    await self.task
                except asyncio.CancelledError:
                    pass
            await self.runtime.stop()
            self._clear_workspace()
            self.status = "Workspace reset · variables/datasets cleared · settings retained"
            self._append(self.status)
        finally:
            self.busy = False
            self.stopping = False
            self.app.invalidate()

    async def _quit(self):
        await self._cancel()
        self.app.exit()

    async def run_async(self):
        try:
            await self.app.run_async()
        finally:
            await self.runtime.stop()


def run():
    asyncio.run(TerminalWorkspace().run_async())
