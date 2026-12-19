import ctypes.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

import folder_paths
import comfy.model_management as mm
import comfy.utils
from tqdm.auto import tqdm

from comfy.text_encoders.ace_music_flash import SAMPLING_DEFAULTS

CONTEXT = 24576
GGUF_NAME = "lm-Q4_K_M.gguf"
GITHUB_REPO = "theSharque/ComfyUI-ACE-Flash-Cpp-Q4"
BIN_DIR = Path(__file__).resolve().parent / "bin"
LOG = Path(folder_paths.get_user_directory()) / "ace_flash_cpp_lm.log"

_lock = threading.Lock()
_instance = None


def protocol_path(path):
    value = str(path)
    if any(c.isspace() for c in value) or '"' in value:
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return value


def token_id(tokenizer, text):
    idx = tokenizer.token_to_id(text)
    if idx is not None:
        return int(idx)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) == 1:
        return int(ids[0])
    return None


def ortho_eps(loop_config):
    path = Path(loop_config)
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("injection") != "orthoinj":
        return None
    return float(config["ortho_eps"])


def has_vulkan():
    if os.name == "nt":
        dll = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "vulkan-1.dll"
        return dll.is_file() or ctypes.util.find_library("vulkan-1") is not None
    return ctypes.util.find_library("vulkan") is not None


def lm_target():
    system = sys.platform
    machine = platform.machine().lower()
    if system == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macos-arm64-metal"
        raise RuntimeError(f"no acemusic-lm build for macOS {machine}")
    if system == "win32":
        if machine not in ("amd64", "x86_64"):
            raise RuntimeError(f"no acemusic-lm build for Windows {machine}")
        return "windows-x64-vulkan" if has_vulkan() else "windows-x64-cpu"
    if system == "linux":
        if machine in ("aarch64", "arm64"):
            return "linux-arm64-cpu"
        if machine in ("x86_64", "amd64"):
            return "linux-x64-vulkan" if has_vulkan() else "linux-x64-cpu"
        raise RuntimeError(f"no acemusic-lm build for Linux {machine}")
    raise RuntimeError(f"no acemusic-lm build for {system} {machine}")


def lm_name():
    return "acemusic-lm.exe" if os.name == "nt" else "acemusic-lm"


def default_gguf():
    for folder in ("unet_gguf", "unet", "diffusion_models"):
        try:
            found = folder_paths.get_full_path(folder, GGUF_NAME)
        except KeyError:
            continue
        if found:
            return Path(found)
    raise FileNotFoundError(GGUF_NAME)


def default_loop(gguf):
    gguf = Path(gguf)
    for path in (gguf.parent / "loop" / "config.json", gguf.parent.parent / "lm" / "loop" / "config.json"):
        if path.is_file():
            return path
    return Path()


def ensure_binary(binary=""):
    if binary:
        path = Path(binary)
        if path.is_file():
            return path
        raise FileNotFoundError(path)
    target = lm_target()
    path = BIN_DIR / target / lm_name()
    if path.is_file():
        return path
    url = f"https://github.com/{GITHUB_REPO}/releases/latest/download/acemusic-lm-{target}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = path.parent / ".download.zip"
    urllib.request.urlretrieve(url, archive)
    try:
        with zipfile.ZipFile(archive) as packed:
            member = next(
                (name for name in packed.namelist() if Path(name).name in ("acemusic-lm", "acemusic-lm.exe")),
                None,
            )
            if member is None:
                raise RuntimeError(f"release zip has no acemusic-lm: {url}")
            with packed.open(member) as src, open(path, "wb") as dst:
                dst.write(src.read())
    finally:
        archive.unlink(missing_ok=True)
    if os.name != "nt":
        path.chmod(path.stat().st_mode | 0o111)
    return path


class AceFlashCppLm:
    def __init__(self, binary, gguf, loop_config):
        self.binary = Path(binary)
        self.gguf = Path(gguf)
        if not self.binary.is_file():
            raise FileNotFoundError(f"acemusic-lm missing: {self.binary}")
        if not self.gguf.is_file():
            raise FileNotFoundError(f"Q4 GGUF missing: {self.gguf}")
        self.loop_config = Path(loop_config) if loop_config else Path()
        self.process = None
        self._start()

    def _start(self):
        LOG.parent.mkdir(parents=True, exist_ok=True)
        command = [str(self.binary), "--model", str(self.gguf), "--context", str(CONTEXT)]
        eps = ortho_eps(self.loop_config)
        if eps is not None:
            command.extend(["--expect-ortho-eps", str(eps)])
        env = os.environ.copy()
        env.setdefault("UR_L0_USE_COPY_ENGINE", "0")
        log = open(LOG, "ab", buffering=0)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
        )
        ready = self.line().split()
        if not ready or ready[0] != "ready":
            self.close()
            raise RuntimeError(f"acemusic-lm did not start, see {LOG}")

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def send(self, text):
        self.process.stdin.write(text if isinstance(text, bytes) else text.encode())
        self.process.stdin.flush()

    def line(self):
        raw = self.process.stdout.readline()
        if not raw:
            raise RuntimeError("acemusic-lm stdout closed")
        return raw.decode(errors="replace").rstrip("\n")

    def close(self):
        if self.process is None or self.process.poll() is not None:
            return
        try:
            self.process.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def run_stage(self, tokens, prefix, stage, limit, seed, sampling=None):
        with _lock:
            return self._run_stage(tokens, prefix, stage, limit, seed, sampling)

    def _run_stage(self, tokens, prefix, stage, limit, seed, sampling=None):
        if not self.alive():
            self._start()
        tokenizer = tokens["tokenizer"].lm
        ids = tokenizer.encode(prefix, add_special_tokens=False).ids
        recipe = sampling or tokens.get("sampling", {}).get(stage) or SAMPLING_DEFAULTS[stage]
        music_first = token_id(tokenizer, "<|00000|>")
        music_last = token_id(tokenizer, "<|32767|>")
        eos = token_id(tokenizer, "<|endoftext|>")
        im_end = token_id(tokenizer, "<|im_end|>")
        think = token_id(tokenizer, "</think>")
        if music_first is None or music_last is None:
            raise RuntimeError("CLIP tokenizer has no ACE music token range")
        if stage == "music":
            allow = (music_first, music_last)
            block = (-1, -1)
            stops = [i for i in (eos, im_end) if i is not None]
        elif stage == "plan":
            allow = (-1, -1)
            block = (music_first, music_last)
            stops = [think] if think is not None else []
        else:
            allow = (-1, -1)
            block = (eos if eos is not None else music_first, music_last)
            stops = [i for i in (eos, im_end) if i is not None]
        remaining = min(int(limit), CONTEXT - len(ids))
        if remaining <= 0:
            return []
        cancel_dir = Path(tempfile.mkdtemp(prefix="ace-flash-cpp-"))
        cancel = cancel_dir / "cancel"
        halt = cancel_dir / "halt"
        temperature = recipe.temperature
        top_k = recipe.top_k
        top_p = recipe.top_p
        penalty = recipe.repetition_penalty
        window = recipe.penalty_window
        self.send(
            f"sample {int(seed) % (2 ** 64)} {remaining} {temperature} {top_k} {top_p} {penalty} "
            f"{window} 0 {allow[0]} {allow[1]} {block[0]} {block[1]} "
            f"{protocol_path(cancel)} {protocol_path(halt)} 0 {len(stops)} "
            f"{' '.join(map(str, stops))}\n"
            f"ids {len(ids)} {' '.join(map(str, ids))}\n"
        )
        history = []
        bar = comfy.utils.ProgressBar(remaining)
        label = {"plan": "plan", "abc": "ABC score", "music": "music tokens"}[stage]
        interrupted = None
        try:
            with tqdm(total=remaining, desc=f"ACE Music Flash {label} (cpp Q4)", unit="token") as console:
                while True:
                    words = self.line().split()
                    if not words:
                        continue
                    if words[0] == "end":
                        if len(words) >= 3 and words[1] == "stop":
                            stop_id = int(words[2])
                            if stage == "plan" and think is not None and stop_id == think and (not history or history[-1] != think):
                                history.append(think)
                        break
                    token = int(words[1])
                    if interrupted is None:
                        try:
                            mm.throw_exception_if_processing_interrupted()
                        except Exception as exc:
                            cancel.touch()
                            interrupted = exc
                    if stage == "music":
                        history.append(token - music_first)
                    else:
                        history.append(token)
                    bar.update(1)
                    console.update(1)
                    if stage == "plan" and think is not None and token == think:
                        halt.touch()
                    if stage == "abc" and "</abc>" in tokens["tokenizer"].decode(history[-8:], skip_special_tokens=False):
                        halt.touch()
            if interrupted is not None:
                raise interrupted
            if stage == "plan" and think is not None:
                text = tokenizer.decode(history, skip_special_tokens=False)
                if "</think>" not in text:
                    history.append(think)
        finally:
            try:
                halt.unlink(missing_ok=True)
                cancel.unlink(missing_ok=True)
                cancel_dir.rmdir()
            except OSError:
                pass
        return history


def get_worker(binary="", gguf="", loop_config=""):
    global _instance
    binary = ensure_binary(binary)
    gguf = Path(gguf) if gguf else default_gguf()
    loop_config = Path(loop_config) if loop_config else default_loop(gguf)
    with _lock:
        if _instance is not None and _instance.alive() and _instance.binary == binary and _instance.gguf == gguf:
            return _instance
        if _instance is not None:
            _instance.close()
        _instance = AceFlashCppLm(binary, gguf, loop_config)
        return _instance
