"""Copy everything printed to a log file, with timestamps, so runs can be inspected later."""
from __future__ import annotations

import contextlib
import json
import platform
import sys
import time
from pathlib import Path


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh, self.buf = stream, fh, ""

    def write(self, s: str) -> int:
        self.stream.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
        self.fh.flush()
        return len(s)

    def flush(self) -> None:
        self.stream.flush()
        self.fh.flush()

    def __getattr__(self, name):  # isatty, fileno, encoding, ...
        return getattr(self.stream, name)


@contextlib.contextmanager
def log_to(path: Path, header: str = ""):
    """Within the block, stdout and stderr also go to `path` (appended, one timestamp per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, fh), _Tee(old_err, fh)
        try:
            print(f"===== {header or path.stem} | python {platform.python_version()} | {' '.join(sys.argv)}")
            yield
        finally:
            for t in (sys.stdout, sys.stderr):
                if t.buf:
                    t.write("\n")
            sys.stdout, sys.stderr = old_out, old_err


def environment() -> dict:
    """Versions and hardware, saved next to results."""
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for mod in ("torch", "torch_geometric", "numpy", "scipy", "pandas", "matplotlib"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import torch

        env["cuda"] = torch.version.cuda
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return env


def save_environment(path: Path) -> None:
    Path(path).write_text(json.dumps(environment(), indent=2))
