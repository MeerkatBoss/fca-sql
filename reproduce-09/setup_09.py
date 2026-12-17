"""Install the six evaluation repositories at the archive's original commit pins.

Run from the project root after installing the dependencies. Existing repositories
and processed benchmark directories are left intact.
"""

import re
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
import py7zr

raw = Path("datasets/lqo_data/raw").resolve()
pins = re.findall(
    r"^clone +([\w./-]+) +([\w./-]+) +([0-9a-f]{40})$",
    Path("scripts/setup_ports.sh").read_text(),
    re.M,
)
assert len(pins) == 7
for repo, name, sha in pins:
    if name == "join-order-benchmark":
        continue
    dest = raw / name
    if dest.exists():
        print("Already present, verify pin", dest, sha)
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "source.zip"
        urllib.request.urlretrieve(f"https://codeload.github.com/{repo}/zip/{sha}", path)
        with zipfile.ZipFile(path) as src:
            if src.comment.decode() != sha:
                raise ValueError(f"Unexpected revision for {repo}")
            src.extractall(tmp)
        (Path(tmp) / (repo.split("/")[-1] + "-" + sha)).rename(dest)
        print(name, sha)

source = raw / "hero_deps/hbo_bench"
sys.path[:0] = [str(source), str(source / "src")]
from process_raw_data import process_raw_data

dest = raw / "hbo_root/data/processed"
dest.mkdir(parents=True, exist_ok=True)
missing = [b for b in ["JOB", "sample_queries"] if not (dest / b).exists()]
if missing:
    with tempfile.TemporaryDirectory() as tmp:
        with py7zr.SevenZipFile(source / "src/hbo_bench/data/raw/raw_data.7z") as pack:
            pack.extractall(tmp)
        for bench in missing:
            process_raw_data(tmp, dest, bench)
            print("Processed", bench)
