"""Configuration, logging, and crash-safe file writes shared across the pipeline."""
import logging
import os
import signal
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

REPO = Path(__file__).resolve().parents[2]
console = Console()
log = logging.getLogger("ecc")


class Config:
    """ecc.toml in the repository, overlaid by <data>/local.toml (machine paths and private settings)."""

    def __init__(self):
        path = Path(os.environ.get("ECC_CONFIG") or REPO / "ecc.toml")
        self.file = path
        self.raw = tomllib.loads(path.read_text(encoding="utf-8"))
        self.data = self._abs(os.environ.get("ECC_DATA") or self.raw["data"], path.parent)
        local = self.data / "local.toml"
        if local.exists():
            _merge(self.raw, tomllib.loads(local.read_text(encoding="utf-8")))
        self.paths = {k: str(v) for k, v in self.raw.get("paths", {}).items()}
        if "work" not in self.paths:
            raise SystemExit(f"set [paths] work, a folder outside the repository, in {self.data / 'local.toml'}")
        self.work = Path(self.paths["work"])

    @staticmethod
    def _abs(p, base):
        p = Path(p)
        return p if p.is_absolute() else (base / p).resolve()

    def __getitem__(self, key):
        return self.raw[key]

    def path(self, value):
        text = str(value).format(data=self.data, repo=REPO, **self.paths)
        return self._abs(text, REPO)

    def load_env(self):
        """Load credentials from .env into the environment without logging them."""
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def run(name, body, parser=None):
    """Entry point wrapper: parse flags, log to console and <work>/logs, handle Ctrl+C cleanly."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parser.parse_args() if parser else None
    cfg = Config()
    logs = cfg.work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{datetime.now():%Y%m%d-%H%M%S}-{name}.log"
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    ch = RichHandler(console=console, show_time=False, show_path=False, markup=False, rich_tracebacks=False)
    ch.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(ch)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _interrupt)
    log.debug("command: %s", " ".join(sys.argv))
    t0 = time.perf_counter()
    try:
        body(cfg, args)
    except KeyboardInterrupt:
        log.warning("Stopped. Finished work is saved; run `uv run %s` again to continue.", name)
        log.info("log: %s", log_path)
        sys.exit(130)
    except SystemExit as e:
        if e.code not in (None, 0):
            log.error("%s", e.code)
            log.info("log: %s", log_path)
            sys.exit(1)
        raise
    except Exception:
        log.exception("%s failed", name)
        log.info("log: %s", log_path)
        sys.exit(1)
    log.info("%s finished in %s; log: %s", name, _duration(time.perf_counter() - t0), log_path)


def _interrupt(*_):
    raise KeyboardInterrupt


def _duration(s):
    return f"{s:.1f} s" if s < 90 else f"{s / 60:.1f} min"


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_parquet(table, path):
    import pyarrow.parquet as pq
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)
