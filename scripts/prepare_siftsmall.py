#!/usr/bin/env python3
"""Validate a SIFT small archive and copy only three known regular files."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile

ARCHIVE_SHA256 = "b8f1e59b20319ac44279d5251706909dd3a5b8ca5ce2a11ddb1e73902252770e"
FILES = {
    "siftsmall_base.fvecs": "1e90414a3254361aba48a0d58e461f7661fb135dabb3da985290e94de8f60fe0",
    "siftsmall_query.fvecs": "095af38bda2741be721447ba97e9286fa918ece946be92a9ae133276eddc1a10",
    "siftsmall_groundtruth.ivecs": "b0717bf276111a166f14dcc2653fd04465b2afd6d34c72be641b622cf99f95ae",
}
MIRROR = "https://huggingface.co/datasets/zjd2000/ANN_SIFT/resolve/main/siftsmall.tar.gz"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit("archive SHA-256 mismatch")
    contents = {}
    with tarfile.open(args.archive, "r:gz") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if name in FILES:
                if not member.isfile() or name in contents:
                    raise SystemExit(f"duplicate or nonregular member: {name}")
                content = archive.extractfile(member).read()
                if hashlib.sha256(content).hexdigest() != FILES[name]:
                    raise SystemExit(f"file SHA-256 mismatch: {name}")
                contents[name] = content
    if contents.keys() != FILES.keys():
        raise SystemExit("required dataset files missing")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        (args.output_directory / name).write_bytes(content)
    manifest = {"dataset": "SIFT small", "original_homepage": "http://corpus-texmex.irisa.fr/",
                "download_url": MIRROR, "archive_sha256": ARCHIVE_SHA256,
                "file_sha256": FILES, "redistribution": "data stays outside repository; no license is inferred"}
    (args.output_directory / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output_directory.resolve())

if __name__ == "__main__":
    main()
