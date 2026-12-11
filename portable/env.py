"""Run and interact with the local PvZ-Portable research build."""

import argparse
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
from threading import Thread
import warnings
from zipfile import ZipFile

from .storage import finish_session, mark_session, safe_path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = ROOT / "build" / "portable-native" / "pvz-portable-controlled.exe"
def default_runtime():
    override = os.environ.get("PVZ_RUNTIME")
    if override:
        return Path(override)
    msys = os.environ.get("PVZ_MSYS2_ROOT")
    return Path(msys) / "ucrt64/bin" if msys else ROOT / "private/runtime" if os.name == "nt" else None


DEFAULT_RUNTIME = default_runtime()
DEFAULT_CONFIG = ROOT / "configs" / "steam.local.json"
POOL_ACTION_FIELDS = {
    "plant": ("slot", "row", "col"),
    "shovel": ("row", "col"),
    "collect_sun": ("id",),
    "aim_cob": ("id",),
    "fire_cob": ("row", "col"),
    "fire_cob_pixel": ("row", "x"),
    "cancel_cursor": (),
}


def supports_legacy_policy(executable, training_hash):
    """Accept the current additive bridge for legacy inference and new evaluations."""
    payload = Path(executable).read_bytes()
    if not training_hash or hashlib.sha256(payload).hexdigest() == training_hash:
        return True
    return all(marker in payload for marker in (b"PVZ_RL_CONTROLLED_V3\0", b"start_pool_endless\0",
                                                 b"choose_cards\0", b"pick_card\0", b"lab_reset\0"))


def steam_resources(config):
    override = os.environ.get("PVZ_GAME_RESOURCES")
    if override:
        path = Path(override)
    elif Path(config).is_file():
        data = json.loads(Path(config).read_text(encoding="utf-8-sig"))
        path = Path(data["steam_game_dir"])
        if not path.is_absolute():
            path = Path(config).parent / path
    else:
        raise FileNotFoundError("Set PVZ_GAME_RESOURCES or copy configs/steam.example.json to configs/steam.local.json and set steam_game_dir.")
    if not (path / "main.pak").is_file() or not (path / "properties").is_dir():
        raise ValueError("Game resources must contain main.pak and properties/ from your own Steam GOTY installation.")
    return path


def process_environment(runtime):
    env = os.environ.copy()
    if runtime is not None:
        env["PATH"] = str(Path(runtime).resolve()) + os.pathsep + env.get("PATH", "")
    env.pop("PVZ_RL_CONTROLLED_V3", None)
    env.pop("PVZ_RL_SEED", None)
    env.pop("PVZ_RL_STUDIO", None)
    env.pop("PVZ_RL_MECHANISM_V3", None)
    return env


def read_outputs(output, responses, log_path):
    try:
        with log_path.open("wb") as log:
            for line in output:
                if line.startswith(b"@PVZ_RL "):
                    responses.put(line[len(b"@PVZ_RL "):])
                else:
                    log.write(line)
                    log.flush()
    finally:
        responses.put(None)


class PortableEnv:
    def __init__(self, exe, resources, runtime=DEFAULT_RUNTIME, render="hidden", *, scenario="adventure", studio=False, managed=False,
                 mechanism=False, first_aid=None, diagnostic_events=None, preset=False, compiled_cache=None):
        if render not in {"hidden", "hidden-draw", "visible"}:
            raise ValueError("render must be hidden, hidden-draw or visible")
        if scenario not in {"adventure", "pool_endless"}:
            raise ValueError("scenario must be adventure or pool_endless")
        self.exe = Path(exe).resolve(strict=True)
        self.resources = Path(resources).resolve(strict=True)
        if not (self.resources / "main.pak").is_file() or not (self.resources / "properties").is_dir():
            raise ValueError("Expected main.pak and properties/ in the Steam directory")
        self.runtime = runtime
        self.render = render
        self.scenario = scenario
        self.studio = studio
        if mechanism and (scenario != "adventure" or render == "visible" or studio):
            raise ValueError("Mechanism mode requires its own hidden session")
        self.mechanism = mechanism
        self.first_aid = first_aid
        self.diagnostic_events = diagnostic_events
        if preset and scenario != "pool_endless":
            raise ValueError("Presets require a Pool Endless specialty session")
        self.preset = preset
        self.compiled_cache = compiled_cache
        self.events = []
        self.event_drops = 0
        self.event_totals = [0] * 4
        self.managed = managed or studio
        self.directory = None
        self.process = None
        self._reader = None

    def reset(self, seed=None):
        if seed is not None and (type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF):
            raise ValueError("seed must be an unsigned 32-bit integer")
        executable = self.exe.read_bytes()
        if b"PVZ_RL_CONTROLLED_V3\0" not in executable:
            raise ValueError("Executable lacks the controlled window backend. Rebuild with portable/build.ps1.")
        if self.scenario == "pool_endless" and b"start_pool_endless\0" not in executable:
            raise ValueError("Executable lacks Pool Endless support. Rebuild with portable/build.ps1.")
        if self.studio and b"studio_manual\0" not in executable:
            raise ValueError("Executable lacks studio support. Rebuild with portable/build.ps1.")
        if (self.first_aid is not None or self.diagnostic_events is not None or self.preset) and b"v8_preset\0" not in executable:
            raise ValueError("V8 profiles and events require the V8 diagnostic executable")
        self.events.clear()
        self.event_drops = 0
        self.event_totals = [0] * 4
        self.close()
        folder = "studio-sessions" if self.studio else "managed-sessions" if self.managed else "portable-sessions"
        runs = safe_path(ROOT, ROOT / "build" / folder)
        runs.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="session-", dir=runs))
        mark_session(ROOT, self.directory)
        profile = self.directory / "profile"
        profile.mkdir()
        if self.compiled_cache:
            target = profile / "cache64" / "compiled"
            target.mkdir(parents=True)
            with ZipFile(self.compiled_cache) as archive:
                for member in archive.infolist():
                    path = Path(member.filename)
                    if path.is_absolute() or ".." in path.parts or path.suffix != ".compiled":
                        raise ValueError(f"Unexpected compiled cache member: {path}")
                archive.extractall(target)
        child_env = process_environment(self.runtime)
        child_env.pop("PVZ_RL_V8_FIRST_AID", None)
        child_env.pop("PVZ_RL_V8_EVENTS", None)
        child_env.pop("PVZ_RL_V8_PRESET", None)
        child_env.pop("PVZ_RL_V8_PRESET_FLAGS", None)
        if self.first_aid:
            child_env["PVZ_RL_V8_FIRST_AID"] = "1"
        if self.diagnostic_events:
            child_env["PVZ_RL_V8_EVENTS"] = "summary" if self.diagnostic_events == "summary" else "full"
        if self.preset:
            child_env["PVZ_RL_V8_PRESET"] = "1"
        child_env["PVZ_RL_CONTROLLED_V3"] = self.render
        if self.studio:
            child_env["PVZ_RL_STUDIO"] = "1"
        if self.mechanism:
            child_env["PVZ_RL_MECHANISM_V3"] = "1"
        if seed is not None:
            child_env["PVZ_RL_SEED"] = str(seed)
        creation_flags = 0
        if os.name == "nt" and self.render != "visible":
            creation_flags = subprocess.CREATE_NO_WINDOW
            if self.first_aid is None and not self.studio:
                creation_flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
        self.process = subprocess.Popen(
            [self.exe, "-resdir", self.resources, "-savedir", profile],
            cwd=self.exe.parent, env=child_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, creationflags=creation_flags,
        )
        self._responses = Queue()
        self._reader = Thread(target=read_outputs, args=(self.process.stdout, self._responses, self.directory / "startup.log"), daemon=True)
        self._reader.start()
        try:
            mark_session(ROOT, self.directory, self.process.pid)
            # Parallel cold starts can spend more than 30 seconds loading assets.
            state = self._call("observe", timeout=180 if self.first_aid is not None or self.studio else 90)
            if not state["ready"] or (self.render != "visible" and not state["window_hidden"]):
                raise RuntimeError(f"Unexpected startup state: {state}")
            if self.scenario == "pool_endless":
                self._call("start_pool_endless", timeout=45)
                return self.wait_for_cards()
            return state
        except BaseException:
            self.close(graceful=False)
            raise

    def _call(self, command, timeout=10):
        if self.process is None:
            raise RuntimeError("Call reset() first")
        if self.process.poll() is not None:
            raise RuntimeError(f"Portable exited with code {self.process.returncode}. See {self.directory / 'startup.log'}")

        try:
            self.process.stdin.write((command + "\n").encode("ascii"))
            self.process.stdin.flush()
            response = self._responses.get(timeout=timeout)
        except Empty as exc:
            self.close(graceful=False)
            raise TimeoutError(f"No response for {command!r}. See {self.directory / 'startup.log'}") from exc
        except OSError as exc:
            self.close(graceful=False)
            raise RuntimeError(f"Portable command pipe closed. See {self.directory / 'startup.log'}") from exc
        if response is None:
            code = self.process.poll()
            if code is None:
                try:
                    code = self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            status = f"0x{code & 0xffffffff:08X}" if os.name == "nt" and code is not None else str(code)
            self.close(graceful=False)
            raise RuntimeError(f"Portable response pipe closed (exit status {status}). See {self.directory / 'startup.log'}")
        state = json.loads(response)
        if "error" in state:
            raise ValueError(state["error"])
        self.events.extend(state.get("events", ()))
        self.event_drops += state.get("event_drops", 0)
        for i, value in enumerate(state.get("event_totals", ())):
            self.event_totals[i] += value
        return state

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def observe(self):
        return self._call("observe")

    def click(self, x, y):
        if type(x) is not int or type(y) is not int:
            raise ValueError("Click coordinates must be integers")
        return self._call(f"click {x} {y}")

    def text(self, value):
        if not 1 <= len(value) <= 32 or any(not (char.isascii() and (char.isalnum() or char == " ")) for char in value):
            raise ValueError("Text must be 1–32 ASCII letters, digits or spaces")
        return self._call(f"text {value}")

    def key(self, name):
        if name not in {"enter", "escape"}:
            raise ValueError("Expected enter or escape")
        return self._call(f"key {name}")

    @staticmethod
    def _validate_frames(frames):
        if type(frames) is not int or not 1 <= frames <= 20000:
            raise ValueError("frames must be an integer in 1..20000")

    def advance(self, frames):
        """Advance combat frames, stopping at a phase change, pause or terminal state."""
        self._validate_frames(frames)
        return self._call(f"advance {frames}", timeout=45)

    def advance_defense(self, frames):
        """Advance V14 combat until a relevant native event or the frame limit."""
        self._validate_frames(frames)
        return self._call(f"advance_defense {frames}", timeout=45)

    def advance_ui(self, updates):
        """Advance a non-playing scene using app updates until its next boundary."""
        self._validate_frames(updates)
        return self._call(f"advance_ui {updates}", timeout=45)

    def wait_for_cards(self):
        """Advance the Pool Endless introduction to the next seed chooser."""
        state = self.advance_ui(20000)
        if state.get("phase") != "choose_cards":
            raise RuntimeError(f"Expected a Pool Endless seed chooser, got {state.get('phase', state['scene'])}")
        return state

    def choose_cards(self, cards, *, imitates=None):
        """Submit an ordered loadout, confirm chooser warnings, and start battle."""
        self.submit_cards(cards, imitates=imitates)
        state = self.advance_ui(20000)
        if state.get("phase") != "battle":
            raise RuntimeError(f"Expected Pool Endless battle, got {state.get('phase', state['scene'])}")
        return state

    def submit_cards(self, cards, *, imitates=None):
        """Submit a loadout and leave the entrance animation ready to run."""
        cards = tuple(cards)
        self._validate_numbers(cards, "card IDs")
        if imitates is not None:
            self._validate_numbers((imitates,), "Imitater target")
        target = -1 if imitates is None else imitates
        return self._call(" ".join(map(str, ("choose_cards", target, *cards))))

    def studio_manual(self, enabled):
        """Enable native mouse events in an opted-in studio process."""
        return self._call(f"studio_manual {int(bool(enabled))}")

    def studio_pointer(self, kind, x, y, button=0):
        """Replay one game-canvas pointer event through the engine widget manager."""
        if kind not in {"move", "down", "up"} or any(type(value) is not int for value in (x, y, button)):
            raise ValueError("Invalid studio pointer event")
        return self._call(f"studio_pointer {kind} {x} {y} {button}")

    @staticmethod
    def _validate_numbers(values, label):
        if any(not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF for value in values):
            raise ValueError(f"Expected unsigned integers for {label}")

    @staticmethod
    def _pool_command(action):
        if not isinstance(action, Mapping):
            raise ValueError("Expected a Pool Endless action object")
        name = action.get("type")
        if not isinstance(name, str) or name not in POOL_ACTION_FIELDS:
            raise ValueError("Unknown Pool Endless action")
        if name == "collect_sun" and set(action) == {"type"}:
            return "collect_sun all"
        fields = POOL_ACTION_FIELDS[name]
        if action.keys() != {"type", *fields}:
            raise ValueError(f"Unexpected or missing fields for {name}")
        values = [action[field] for field in fields]
        PortableEnv._validate_numbers(values, name)
        return " ".join(map(str, (name, *values)))

    def act(self, action):
        """Apply one Pool Endless action without advancing battle time."""
        return self._call(self._pool_command(action))

    def step(self, action=None, frames=1):
        """Apply a semantic action or legacy click, then advance combat in one request."""
        if action is None:
            return self.advance(frames)
        self._validate_frames(frames)
        if isinstance(action, Mapping):
            return self._call(f"step {frames} {self._pool_command(action)}", timeout=45)
        if not isinstance(action, (tuple, list)) or len(action) != 2 or any(type(coord) is not int for coord in action):
            raise ValueError("action must be a pair of integer coordinates or None")
        x, y = action
        return self._call(f"step {frames} click {x} {y}", timeout=45)

    def close(self, graceful=True):
        if self.process is None:
            return
        child = self.process
        if graceful and child.poll() is None:
            try:
                self._call("quit", timeout=2)
                child.wait(timeout=5)
            except (RuntimeError, TimeoutError, subprocess.TimeoutExpired, OSError):
                pass
        if self.process is not child:
            return
        self.process = None
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                # Keep the session marker and logs for the managed recovery pass.
                warnings.warn(f"Engine {child.pid} did not exit at {self.directory}", stacklevel=2)
                return
        reader = self._reader
        if reader is not None:
            reader.join(timeout=5)
            self._reader = None
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
        child.stdout.close()
        if reader is None or not reader.is_alive():
            try:
                finish_session(ROOT, self.directory, clean_exit=graceful and child.returncode == 0, child=child.pid)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                warnings.warn(f'Session cleanup incomplete at {self.directory}: {exc}', stacklevel=2)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(graceful=exc_type is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--render", choices=("hidden", "hidden-draw", "visible"), default="hidden")
    parser.add_argument("--scenario", choices=("adventure", "pool_endless"), default="adventure")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    with PortableEnv(args.exe, steam_resources(args.config), args.runtime, render=args.render, scenario=args.scenario) as env:
        initial = env.reset()
        print(json.dumps(initial), flush=True)
        if not args.interactive:
            if initial["scene"] == "loading":
                env.key("enter")
            if args.scenario == "adventure":
                print(json.dumps(env.advance_ui(30)), flush=True)
            return
        print("Commands: observe | cards ID... | act JSON | chooser | click X Y | text NAME | key enter|escape | advance N | ui N | reset | quit", flush=True)
        while True:
            try:
                line = input("portable> ").strip()
            except EOFError:
                break
            operation, _, parameters = line.partition(" ")
            if operation == "quit":
                break
            try:
                match operation:
                    case "observe": state = env.observe()
                    case "click": state = env.click(*map(int, parameters.split()))
                    case "text": state = env.text(parameters)
                    case "key": state = env.key(parameters)
                    case "advance": state = env.advance(int(parameters))
                    case "ui": state = env.advance_ui(int(parameters))
                    case "chooser": state = env.wait_for_cards()
                    case "cards":
                        cards, _, imitates = parameters.partition("/")
                        state = env.choose_cards(map(int, cards.split()), imitates=int(imitates) if imitates else None)
                    case "act": state = env.act(json.loads(parameters))
                    case "reset": state = env.reset()
                    case _: raise ValueError("Unknown command")
                print(json.dumps(state), flush=True)
            except (TypeError, ValueError) as exc:
                print(str(exc), flush=True)


if __name__ == "__main__":
    main()
