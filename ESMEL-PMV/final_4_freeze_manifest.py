"""
final_4_freeze_manifest.py

Records a SHA-256 hash of everything that determines a final-evaluation number
(DECISIONS Sec 18.10): all project code and DECISIONS.md, the frozen data/alert/state
files, every checkpoint, results file and validation prediction of the final runs, the run
manifest and the thresholds. final_5_evaluate.py refuses to evaluate the test set unless
every hash still matches.

config.py is hashed with its ALLOW_TEST_EVALUATION line normalised, so flipping only
the test lock does not break the manifest (any other edit does). Text files are hashed
with Windows line endings normalised, so the same content verifies on Windows and Linux.
The library versions are recorded too; a different version counts as a mismatch.

Run     python final_4_freeze_manifest.py            (writes the manifest)
        python final_4_freeze_manifest.py --verify   (checks it)
Output  outputs/final_runs/freeze_manifest.json
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

from config import OUTPUT_DIR

HERE = Path(__file__).resolve().parent
FINAL_DIR = OUTPUT_DIR / "final_runs"
MANIFEST_FILE = FINAL_DIR / "freeze_manifest.json"
DATA_FILES = ["pmv_model_data.csv", "pmv_data_metadata.json", "m1_alerts.csv", "m1_alerts_summary.json",
              "m2_states.csv", "m2_states_summary.json"]


TEXT_SUFFIXES = {".py", ".md", ".csv", ".json", ".txt"}


def environment() -> dict:
    """Library versions that can change random draws or numerics; must match at test time."""
    import platform
    import numpy, pandas, scipy, sklearn, torch
    return {"python": ".".join(platform.python_version().split(".")[:2]), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "torch": torch.__version__.split("+")[0]}          # CPU/CUDA build tag does not matter for inference


def file_hash(path: Path) -> str:
    content = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES:   # identical content with Windows (CRLF) or Unix (LF) line endings
        content = content.replace(b"\r\n", b"\n")
    if path.name == "config.py":       # the test lock itself may be flipped
        content = re.sub(rb"ALLOW_TEST_EVALUATION\s*=\s*(True|False)", b"ALLOW_TEST_EVALUATION = <LOCK>", content)
    return hashlib.sha256(content).hexdigest()


def tracked_files() -> dict:
    files = {f"code/{p.name}": p for p in sorted(HERE.glob("*.py"))}
    files["code/DECISIONS.md"] = HERE / "DECISIONS.md"
    files.update({f"data/{name}": OUTPUT_DIR / name for name in DATA_FILES})
    for p in sorted(FINAL_DIR.rglob("*")):
        if p.suffix in {".pt", ".json", ".csv"} and p.name != MANIFEST_FILE.name:
            files[f"final_runs/{p.relative_to(FINAL_DIR).as_posix()}"] = p   # "/" on Windows too
    return files


def verify_manifest() -> list:
    """Returns a list of problems (empty = everything matches the frozen state)."""
    if not MANIFEST_FILE.exists():
        return ["freeze_manifest.json does not exist"]
    manifest = json.loads(MANIFEST_FILE.read_text())
    frozen = manifest["files"]
    current = tracked_files()
    env_problems = [f"environment: {k} is {v}, frozen {manifest['environment'].get(k)}"
                    for k, v in environment().items() if manifest["environment"].get(k) != v]
    problems = [f"missing: {k}" for k in frozen if k not in current]
    problems += [f"new, not frozen: {k}" for k in current if k not in frozen]
    problems += [f"changed: {k}" for k in frozen if k in current and file_hash(current[k]) != frozen[k]]
    return problems + env_problems


def main() -> None:
    if "--verify" in sys.argv:
        problems = verify_manifest()
        print("Freeze manifest OK" if not problems else "\n".join(problems))
        return
    files = tracked_files()
    manifest = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "output_dir": str(OUTPUT_DIR.resolve()), "environment": environment(),
                "hash_rule": "sha256; text files with CRLF normalised to LF; config.py test-lock line normalised",
                "n_files": len(files), "files": {k: file_hash(p) for k, p in files.items()}}
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=1))
    print(f"Saved {MANIFEST_FILE} ({len(files)} files)")


if __name__ == "__main__":
    main()
