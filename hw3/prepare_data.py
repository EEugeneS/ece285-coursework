"""Download Kaggle data-final v1 and retain only its Histopathology images."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np
from PIL import Image, ImageOps


URL = "https://www.kaggle.com/api/v1/datasets/download/rushilprajapati/data-final?datasetVersionNumber=1"


def prepare(archive, output, seed=285, val_count=500, test_count=1000):
    output = Path(output)
    if (output / "manifest.json.gz").exists():
        raise FileExistsError("Prepared data already exists")
    output.mkdir(parents=True, exist_ok=True)
    images, records, duplicates, corrupt, seen = [], [], [], [], {}
    with zipfile.ZipFile(archive) as z:
        candidates = sorted(n for n in z.namelist() if "histopathology" in [
            p.lower() for p in Path(n).parts] and Path(n).suffix.lower() in (".png", ".jpg", ".jpeg"))
        for name in candidates:
            raw = z.read(name)
            try:
                with Image.open(io.BytesIO(raw)) as source:
                    original_size = list(source.size)
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    w, h = image.size
                    image = image.resize((round(w*64/min(w,h)), round(h*64/min(w,h))), Image.Resampling.BILINEAR)
                    w, h = image.size
                    array = np.asarray(image.crop(((w-64)//2, (h-64)//2, (w-64)//2+64, (h-64)//2+64)))
                digest = hashlib.sha256(array.tobytes()).hexdigest()
                if digest in seen:
                    duplicates.append(dict(path=name, duplicate_of=seen[digest]))
                    continue
                seen[digest] = name
                images.append(array)
                records.append(dict(path=name, original_size=original_size,
                                    filename_group=re.sub(r" \(\d+\)$", "", Path(name).stem),
                                    source_sha256=hashlib.sha256(raw).hexdigest(), pixel_sha256=digest))
            except (OSError, ValueError) as exc:
                corrupt.append(dict(path=name, error=str(exc)))
    if len(images) <= val_count + test_count:
        raise ValueError(f"Insufficient Histopathology images: {len(images)}")
    # Keep similarly named variants together without claiming these are patients.
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(record["filename_group"], []).append(index)
    order = np.random.default_rng(seed).permutation(sorted(groups)).tolist()
    splits = dict(val=[], test=[], train=[])
    for group in order:
        indices = groups[group]
        if len(splits["val"]) + len(indices) <= val_count:
            splits["val"].extend(indices)
        elif len(splits["test"]) + len(indices) <= test_count:
            splits["test"].extend(indices)
        else:
            splits["train"].extend(indices)
    manifest = dict(dataset="rushilprajapati/data-final", version=1, seed=seed,
                    preprocessing="EXIF -> RGB -> bilinear short edge 64 -> center crop 64",
                    grouping="Filename stem after removing trailing '(n)'; no verified patient/slide identifiers",
                    records=records, splits=splits, duplicates=duplicates, corrupt=corrupt)
    np.save(output / "images.npy", np.stack(images))
    with (output / "manifest.json.gz").open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(manifest, sort_keys=True).encode())
    summary = dict(source_images=len(candidates), retained=len(images), duplicates=len(duplicates),
                   corrupt=len(corrupt), filename_groups=len(groups), splits={k:len(v) for k,v in splits.items()},
                   original_sizes=dict(Counter(str(r["original_size"]) for r in records)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", default="/tmp/data-final-v1.zip")
    p.add_argument("--output", default="data/histopathology")
    p.add_argument("--val-count", type=int, default=500)
    p.add_argument("--test-count", type=int, default=1000)
    args = p.parse_args()
    archive = Path(args.archive)
    if not archive.exists():
        subprocess.run(["curl", "-fL", "--retry", "3", URL, "-o", str(archive)], check=True)
    prepare(archive, args.output, val_count=args.val_count, test_count=args.test_count)
