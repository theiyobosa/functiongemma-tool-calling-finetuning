"""Fetch the exact public dataset inputs used for the experiments."""
from pathlib import Path
import hashlib, urllib.request
REVISION = "5c3c4db7453c21b8a35603b44fbbebb318cb92b5"
REPO = "https://huggingface.co/datasets/nvidia/When2Call/resolve/"
FILES = {
    "train_pref.parquet": ("train_pref/train/0000.parquet", "a668730d3e52a494b624af64bf03eb0dc539b404186ee9d9b52f416af994d663"),
    "test_mcq.parquet": ("test/mcq/0000.parquet", "471045d2f7195a3c7caff512e7b30a55cb92ac067fa8cf6a8d1877b42ef31986"),
}
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def main():
    dest = Path("data/raw")
    dest.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        path = dest / name
        if path.exists() and digest(path) == expected:
            print(f"Verified {name}")
            continue
        tmp = path.with_suffix(".partial")
        try:
            with urllib.request.urlopen(REPO + REVISION + "/" + remote, timeout=60) as response, tmp.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if digest(tmp) != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
            tmp.replace(path)
            print(f"Downloaded and verified {name}")
        finally:
            tmp.unlink(missing_ok=True)
if __name__ == "__main__":
    main()
