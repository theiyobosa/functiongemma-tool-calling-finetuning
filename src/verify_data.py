"""Verify byte-level reproducibility of both prepared datasets."""
from pathlib import Path
from fetch_dataset import digest
import json
def verify():
    for name in ("v1", "v2"):
        recorded = json.loads(Path(f"data/manifests/{name}.json").read_text())
        prepared = Path(f"prepared_{name}")
        actual = json.loads((prepared / "manifest.json").read_text())
        if actual != recorded:
            raise ValueError(f"{name} manifest differs from recorded experiment")
        for filename, expected in recorded["files_sha256"].items():
            if digest(prepared / filename) != expected:
                raise ValueError(f"{name} mismatch: {filename}")
        print(f"{name}: every recorded file SHA-256 and manifest match")
if __name__ == "__main__":
    verify()
