"""Depuis la racine du projet dans Colab : !python scripts/colab_dmd.py"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

import torch


def main() -> None:
    for path in ("data/processed/splits.json", "data/processed/samples.csv",
                 "data/processed/frames", "configs/pipeline.yaml", "src/models/train.py"):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise SystemExit("Sélectionner un environnement GPU dans Colab.")
    print(torch.cuda.get_device_name(0), flush=True)
    for module in ("src.models.train", "src.eval.evaluate"):
        subprocess.run([sys.executable, "-m", module, "--device", "cuda"], check=True)
    folder = Path("reports/dmd_baseline_cuda")
    files = [folder / name for name in ("run.json", "history.json", "test.json", "errors.csv", "manifest.json")]
    files += [Path("models/dmd/baseline_cuda.pt"), Path("configs/pipeline.yaml"),
              Path("data/processed/splits.json"), Path("data/processed/samples.csv")]
    files.extend(sorted(Path("src").rglob("*.py")))
    files.append(Path("scripts/colab_dmd.py"))
    hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = Path("reports") / f"dmd_cuda_{stamp}.zip"
    with ZipFile(archive, "x", ZIP_DEFLATED) as out:
        for path in files:
            out.write(path, path.as_posix())
        out.writestr("sha256.json", json.dumps(hashes, indent=2))
    print(archive)


if __name__ == "__main__":
    main()
