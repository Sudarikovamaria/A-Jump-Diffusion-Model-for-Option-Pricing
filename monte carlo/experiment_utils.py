import csv
import json
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "kou-mc-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fresh_output(parser, folder):
    if folder.exists() and any(folder.iterdir()):
        parser.error("Output directory must be empty; choose a fresh --output-dir.")
    folder.mkdir(parents=True, exist_ok=True)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(path, settings):
    settings = dict(settings, python=platform.python_version(),
                    versions={name: version(name) for name in ("numpy", "scipy", "matplotlib")})
    path.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
