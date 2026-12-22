#!/usr/bin/env python3
"""Add CUDA libraries to the toolkit installed by EAGLE-4's tools/cuda_redist.py: the headers and libraries that the
kernels compiled at server start include. Same manifest, same SHA256 check.
Usage: cuda_extra.py <release> <cuda home> <component>..."""
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
release, home = sys.argv[1], Path(sys.argv[2])
assert (home / "bin" / "nvcc").exists(), f"{home} has no nvcc"
manifest = json.load(urllib.request.urlopen(f"{BASE}redistrib_{release}.json"))
print("manifest components:", sorted(k for k in manifest if isinstance(manifest[k], dict)))
for component in sys.argv[3:]:
    entry = manifest[component]["linux-x86_64"]
    with tempfile.TemporaryFile() as archive:
        with urllib.request.urlopen(BASE + entry["relative_path"]) as response:
            shutil.copyfileobj(response, archive)
        archive.seek(0)
        sha = hashlib.sha256()
        for block in iter(lambda: archive.read(1 << 20), b""):
            sha.update(block)
        if sha.hexdigest() != entry["sha256"]:
            raise SystemExit(f"{component}: sha256 mismatch")
        archive.seek(0)
        n = 0
        with tarfile.open(fileobj=archive, mode="r:xz") as tar:
            for member in tar.getmembers():
                parts = member.name.split("/", 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                member.name = parts[1]
                tar.extract(member, home, filter="tar")
                n += 1
    print(f"{component}: {n} entries")
