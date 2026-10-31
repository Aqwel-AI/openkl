"""Keyboard-driven OpenKL workspace, built on prompt_toolkit."""
from __future__ import annotations

import asyncio
import json
import os
import platform
from pathlib import Path
import tempfile

from prompt_toolkit import Application
from prompt_toolkit.completion import Completer, PathCompleter, WordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, Float, FloatContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.lexers import DynamicLexer, SimpleLexer
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea

from . import __version__
from .tui_runtime import DEVICES, HELP, Runtime, device_choices

COMMANDS = ("/help", "/info", "/load", "/datasets", "/inspect", "/device", "/mode", "/settings", "/clear", "/reset", "/exit")
SETTING_KEYS = ("device", "mode", "threads", "rows", "profile")
DEFAULTS = {"device": "auto", "threads": 4, "rows": 10, "profile": True, "mode": "python"}
CLI_UI_VERSION = "0.1.0"
_TITLE_LETTERS = (
    (" ███ ", "█   █", "█   █", "█   █", " ███ "),
    ("████ ", "█   █", "████ ", "█    ", "█    "),
    ("█████", "█    ", "████ ", "█    ", "█████"),
    ("█   █", "██  █", "█ █ █", "█  ██", "█   █"),
    ("█   █", "█  █ ", "███  ", "█  █ ", "█   █"),
    ("█    ", "█    ", "█    ", "█    ", "█████"),
)
LARGE_TITLE = tuple("  ".join(letter[row] for letter in _TITLE_LETTERS) for row in range(5))
# Kilo: OpenKL's original little compute-chip character. These are terminal
# cells, so the mascot stays sharp without image/font dependencies.
MASCOT = (
    "   ▄██▄   ",
    " ▄█    █▄ ",
    " █ ▀  ▀ █ ",
    " █  ▄▄  █ ",
    "  ▀█▄▄█▀  ",
    "   ▌  ▐   ",
)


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
        self.editor = TextArea(height=lambda: self._text_height(self.editor.text, 5, prefix=2),
                               multiline=True, scrollbar=False,
                               prompt=lambda: [("class:brand", "❯ ")],
                               history=history, completer=WorkspaceCompleter(self),
                               complete_while_typing=Condition(lambda: self.editor.text.startswith("/")),
                               read_only=Condition(lambda: self.busy or self.settings_open), lexer=self._lexer())
        self.results = TextArea(text="",
                                height=lambda: self._text_height(self.results.text, 12),
                                read_only=True, scrollbar=False, wrap_lines=True)
        self.dataset_view = TextArea(text="No datasets loaded. Use /load path [name].", read_only=True, height=4, scrollbar=False, wrap_lines=False)
        self.settings_control = FormattedTextControl(self._settings_text, focusable=True)
        self.bindings = self._bindings()
        root = HSplit([
            Window(FormattedTextControl(self._header), height=self._header_height),
            Window(FormattedTextControl(self._device_bar), height=1),
            ConditionalContainer(Window(self.settings_control, height=14),
                                 filter=Condition(lambda: self.settings_open)),
            ConditionalContainer(self.dataset_view, filter=Condition(lambda: self.datasets_open and not self.settings_open)),
            ConditionalContainer(self.results, filter=Condition(lambda: not self.settings_open and bool(self.results.text))),
            ConditionalContainer(Window(height=1, char="─", style="class:rule"),
                                 filter=Condition(lambda: not self.settings_open)),
            ConditionalContainer(self.editor, filter=Condition(lambda: not self.settings_open)),
            ConditionalContainer(Window(height=1, char="─", style="class:rule"),
                                 filter=Condition(lambda: not self.settings_open)),
            Window(FormattedTextControl(lambda: [("class:status", self.status)]), height=1),
            Window(FormattedTextControl(lambda: [("class:status", "/settings · /help · Tab complete · Ctrl+C stop/clear · Ctrl+Q quit")]), height=1),
        ])
        root = FloatContainer(content=root, floats=[Float(xcursor=True, ycursor=True,
                              content=ConditionalContainer(CompletionsMenu(max_height=8, scroll_offset=1),
                                                           filter=Condition(lambda: not self.settings_open)))])
        self.app = Application(layout=Layout(root, focused_element=self.editor),
                               key_bindings=self.bindings, full_screen=False, mouse_support=False,
                               input=input, output=output, style=Style.from_dict({
                                   "header": "bold #74ef9b", "brand": "bold #74ef9b",
                                   "selected": "bg:#123d28 #7fe7a0 bold", "disabled": "#888888",
                                   "status": "#aaaaaa", "footer": "reverse",
                                   "rule": "#315f43",
                                   "completion-menu.completion.current": "bg:#123d28 #7fe7a0 bold",
                               }))

    def _lexer(self):
        try:
            from prompt_toolkit.lexers import PygmentsLexer
            from pygments.lexers import PythonLexer, SqlLexer
            return DynamicLexer(lambda: PygmentsLexer(PythonLexer if self.settings["mode"] == "python" else SqlLexer))
        except ImportError:
            return SimpleLexer()

    def _text_height(self, text, limit, prefix=0):
        width = max(1, self.app.output.get_size().columns - prefix)
        return min(limit, sum(max(1, (get_cwidth(line) + width - 1) // width)
                              for line in text.split("\n")))

    def _large_welcome(self):
        if self.settings_open or self.results.text:
            return False
        if not hasattr(self, "app"):
            return True
        size = self.app.output.get_size()
        return size.columns >= 60 and size.rows >= 24

    def _header_height(self):
        return 2 if self.settings_open else 14 if self._large_welcome() else 6

    def _header(self, *, truncate=True):
        if truncate and self.settings_open:
            return [("class:brand", f" OpenKL version {CLI_UI_VERSION}v · Settings\n"),
                    ("class:status", f" Engine {__version__} · All preferences and commands")]
        if truncate and self._large_welcome():
            return self._welcome_panel()
        return self._character_header(truncate=truncate)

    def _welcome_panel(self):
        width = min(78, self.app.output.get_size().columns - 2) if hasattr(self, "app") else 78
        backends = ", ".join(name.upper() for name in DEVICES[1:] if self.available[name])
        fragments = [("class:brand", " " + line + "\n") for line in LARGE_TITLE]
        fragments.append(("class:brand", f" OpenKL version {CLI_UI_VERSION}v · Aqwel AI · Apache-2.0\n"))
        fragments.append(("class:brand", " ╭" + "─" * (width - 2) + "╮\n"))
        menu = (
            "Welcome to OpenKL · CPU & GPU analytics",
            f"Kilo · Engine {__version__} · Python {platform.python_version()}",
            "/settings   Preferences, devices, and input mode",
            "/load       Open a CSV or Parquet dataset",
            "/help       All commands · /info System details",
            f"Available backends: {backends}",
        )
        for mascot, text in zip(MASCOT, menu):
            prefix = " " + mascot + "  "
            available = width - 2 - get_cwidth(prefix)
            text = self._clip(text, available)
            style = "class:brand" if text.startswith("/") else "class:status"
            fragments.extend([("class:brand", " │" + prefix), (style, text),
                              ("class:brand", " " * (available - get_cwidth(text)) + "│\n")])
        fragments.append(("class:brand", " ╰" + "─" * (width - 2) + "╯"))
        return fragments

    @staticmethod
    def _clip(text, width):
        if get_cwidth(text) <= width:
            return text
        clipped = ""
        for character in text:
            if get_cwidth(clipped + character) > width - 1:
                break
            clipped += character
        return clipped + "…"

    def _character_header(self, *, truncate=True):
        backends = ", ".join(name.upper() + (" (experimental)" if name == "hip" else "")
                             for name in DEVICES[1:] if self.available[name])
        details = [
            ("class:brand", f"OpenKL version {CLI_UI_VERSION}v"),
            ("class:brand", "CPU & GPU analytics · Python and SQL workspace"),
            ("class:status", f"Kilo · Engine {__version__} · Aqwel AI · Apache-2.0"),
            ("class:status", f"Python {platform.python_version()} · {platform.system()} {platform.machine()}"),
            ("class:status", f"Workspace: {Path.cwd()}"),
            ("class:status", f"Available backends: {backends}"),
        ]
        width = self.app.output.get_size().columns if hasattr(self, "app") else 80
        fragments = []
        for index, (mascot, (style, detail)) in enumerate(zip(MASCOT, details)):
            if truncate:
                remaining = max(1, width - get_cwidth(mascot) - 4)
                if get_cwidth(detail) > remaining:
                    clipped = ""
                    for character in detail:
                        if get_cwidth(clipped + character) > remaining - 1:
                            break
                        clipped += character
                    detail = clipped + "…"
            fragments.extend([("class:brand", " " + mascot + "   "),
                              (style, detail + ("\n" if index < len(MASCOT) - 1 else ""))])
        return fragments

    def _device_bar(self):
        return [("class:brand", f" {self.settings['mode'].upper()} · {self.settings['device'].upper()}"),
                ("class:status", " · /settings to change preferences")]

    def _settings_text(self):
        lines = [("class:brand", "\n OPENKL SETTINGS · ↑↓ choose · ←→ change · Enter save · Esc back\n\n")]
        labels = {"device": "Device", "mode": "Input mode", "threads": "CPU threads", "rows": "Preview rows", "profile": "Profiling"}
        for index, key in enumerate(SETTING_KEYS):
            style = "class:selected" if self.settings_row == index else ""
            value = self.pending[key]
            if key == "device":
                value = " ".join((f"[{d.upper()}]" if d == value else d.upper()) + ("×" if not self.available[d] else "") for d in DEVICES)
            elif key == "profile":
                value = "On" if value else "Off"
            lines.append((style, f" {'›' if index == self.settings_row else ' '} {labels[key]:13} {value}\n"))
        lines.extend([("class:status", " × unavailable · HIP experimental · Changes apply to future operations.\n"),
                      ("class:brand", "\n Commands\n"),
                      ("class:brand", " /load <path> [name] · /datasets · /inspect <name>\n"),
                      ("class:brand", " /device <backend> · /mode python|sql · /info\n"),
                      ("class:brand", " /help · /clear · /reset · /exit")])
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
        self.app.layout.focus(self.settings_control if self.settings_open else self.editor)

    def _change_setting(self, step):
        key = SETTING_KEYS[self.settings_row]
        if key == "device":
            self.pending[key] = DEVICES[(DEVICES.index(self.pending[key]) + step) % len(DEVICES)]
        elif key == "profile":
            self.pending[key] = not self.pending[key]
        elif key == "mode":
            self.pending[key] = "sql" if self.pending[key] == "python" else "python"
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
        self.app.layout.focus(self.editor)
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
            self.settings_row = (self.settings_row - 1) % len(SETTING_KEYS)

        @kb.add("down", filter=settings, eager=True)
        def down(event):
            self.settings_row = (self.settings_row + 1) % len(SETTING_KEYS)

        @kb.add("enter", filter=settings, eager=True)
        def apply(event):
            self._apply_settings()

        @kb.add("escape", filter=settings, eager=True)
        def discard(event):
            self.settings_open = False
            self.app.layout.focus(self.editor)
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
        elif stripped == "/info":
            self._append("".join(text for _, text in self._header(truncate=False)) +
                         f"\nPreference: {self.settings['device']} · Mode: {self.settings['mode']}\n"
                         f"CPU threads: {self.settings['threads']} · Preview rows: {self.settings['rows']} · Profiling: {self.settings['profile']}")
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
