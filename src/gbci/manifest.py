"""Run provenance: ``manifest.json`` with code version, snapshot hashes and package versions."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from gbci.config import DATA_RAW, SNAPSHOTS
from gbci.sources import GBD_FILE

PACKAGES = ("pandas", "numpy", "scipy", "statsforecast", "mlforecast", "lightgbm", "torch",
            "numpyro", "jax", "jaxlib")
DATASET_SNAPSHOTS = {"who": ("owid", "wb"), "eurostat": ("eurostat", "wb"), "gbd": ("wb",)}
REPO = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_state() -> tuple[str, bool | None]:
    """(HEAD SHA or "unknown", whether tracked files differ from HEAD; None if unknown)."""
    sha = _git("rev-parse", "HEAD")
    if not sha:
        return "unknown", None
    status = _git("status", "--porcelain", "--untracked-files=no")
    return sha, (None if status is None else bool(status))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def snapshot_files(dataset: str | None, raw_dir: Path = DATA_RAW) -> dict[str, Path]:
    """Raw inputs of ``dataset`` (every pinned snapshot when ``dataset`` is None)."""
    keys = DATASET_SNAPSHOTS.get(dataset, ()) if dataset else tuple(SNAPSHOTS)
    files = {k: Path(raw_dir) / SNAPSHOTS[k] for k in keys}
    if dataset == "gbd":
        files["gbd"] = Path(raw_dir) / GBD_FILE
    return files


def update_manifest(out_dir: Path, stage: str, dataset: str | None,
                    raw_dir: Path = DATA_RAW, extra: dict | None = None) -> Path:
    """Create or update ``out_dir/manifest.json`` after ``stage`` finished; ``extra`` (e.g.
    the ``bayes_freeze`` record) is added to that stage's entry."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    man = json.loads(path.read_text()) if path.exists() else {}
    sha, dirty = git_state()
    snaps = {k: {"path": str(p), "sha256": sha256(p) if p.exists() else None}
             for k, p in snapshot_files(dataset, raw_dir).items()}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stages = man.get("stages", {})
    stages[stage] = {"finished_utc": now, "git_sha": sha, "git_dirty": dirty, **(extra or {})}
    man.update(dataset=dataset, git_sha=sha, git_dirty=dirty, snapshots=snaps,
               python=platform.python_version(), platform=platform.platform(),
               packages=_versions(), stages=stages)
    path.write_text(json.dumps(man, indent=2))
    return path
