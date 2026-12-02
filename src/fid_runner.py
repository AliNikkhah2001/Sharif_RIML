"""Evaluate two supplied image directories using pytorch-fid 0.3.0.

See fid_workflow.txt for setup, selection, caveats and the CLI. This runner
never downloads weights or images. It does not verify generation provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np

BACKEND = "0.3.0"
WEIGHTS_URL = "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth"
WEIGHTS_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".pgm", ".png", ".ppm", ".tif", ".tiff", ".webp"}
CAUTION = ("Exploratory plug-in FID: finite-sample bias can differ between methods; "
           "equal counts do not remove it. 180 images are insufficient for reliable "
           "conventional FID. No sample-count threshold guarantees reliability. "
           "FID does not measure prompt alignment. Verify reference and generation provenance separately.")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_inventory(directory, count, seed, stream):
    """Select files by SHA-256 rank of relative path; return ordered records."""
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("image directory required")
    if type(count) is not int or count < 2 or type(seed) is not int or seed < 0:
        raise ValueError("count must be >=2 and seed nonnegative integers")
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if any(p.is_symlink() for p in paths):
        raise ValueError("image symlinks are not supported")
    if count > len(paths):
        raise ValueError(f"requested {count} images, found {len(paths)} in {root}")
    def rank(p):
        value = json.dumps(["fid-selection-v1", str(seed), stream, p.name], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(value.encode()).hexdigest(), p.name
    selected = sorted(paths, key=rank)[:count]
    records = [{"name": p.name, "sha256": file_hash(p)} for p in selected]
    return root, paths, selected, records


def build_model(weights, device):
    import torch
    import pytorch_fid.inception as inception
    version = importlib.metadata.version("pytorch-fid")
    if version != BACKEND:
        raise RuntimeError(f"pytorch-fid {BACKEND} required, got {version}")
    weights = Path(weights)
    digest = file_hash(weights)
    if digest != WEIGHTS_SHA256:
        raise ValueError("Inception weights SHA-256 mismatch")
    if inception.FID_WEIGHTS_URL != WEIGHTS_URL:
        raise RuntimeError("unexpected upstream weights URL")
    # Keep the backend's network architecture and exact loader call, but force
    # the pre-verified local state dict; no network or unsafe pickle fallback.
    def load_local(url, **kwargs):
        if url != WEIGHTS_URL:
            raise RuntimeError("unexpected weights requested")
        return torch.load(weights, map_location="cpu", weights_only=True)
    with patch.object(inception, "load_state_dict_from_url", load_local):
        model = inception.InceptionV3([inception.InceptionV3.BLOCK_INDEX_BY_DIM[2048]])
    return model.to(device).eval()


def evaluate(real_dir, generated_dir, *, real_count, generated_count, seed, weights,
             device="cpu", batch_size=1, workers=0, provenance=None):
    """Return FID and integrity/selection/environment metadata for supplied images.

    Images must be immutable during the run. Pre/post hashes detect ordinary
    changes but are not protection against a malicious concurrent writer.
    """
    import torch
    import pytorch_fid.fid_score as fid
    if type(batch_size) is not int or batch_size < 1 or type(workers) is not int or workers < 0:
        raise ValueError("invalid batch size or workers")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provide a nonempty provenance JSON object")
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    real = image_inventory(real_dir, real_count, seed, "real")
    gen = image_inventory(generated_dir, generated_count, seed, "generated")
    if real[0] == gen[0]:
        raise ValueError("real and generated directories must be distinct")
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f'FID inputs selected: {len(real[2])} real, {len(gen[2])} generated; loading model', flush=True)
    model = build_model(weights, dev)
    # pytorch-fid's loader collates original-size tensors before Inception's
    # resize, so batch_size > 1 requires identical image sizes within batches.
    def stats(paths):
        return fid.calculate_activation_statistics(paths, model, batch_size=batch_size,
                                                    dims=2048, device=dev, num_workers=workers)
    print('Extracting real-image activations', flush=True)
    m1, c1 = stats(real[2])
    print('Extracting generated-image activations', flush=True)
    m2, c2 = stats(gen[2])
    print('Computing FID', flush=True)
    if not all(np.isfinite(x).all() for x in (m1, c1, m2, c2)):
        raise ValueError("non-finite activation statistics")
    score = float(fid.calculate_frechet_distance(m1, c1, m2, c2))
    if not np.isfinite(score):
        raise ValueError("non-finite FID")
    for item in (real, gen):
        if [file_hash(p) for p in item[2]] != [r["sha256"] for r in item[3]]:
            raise RuntimeError("input changed during evaluation")
    versions = {}
    for package in ("pytorch-fid", "torch", "torchvision", "numpy", "scipy", "Pillow"):
        versions[package] = importlib.metadata.version(package)
    gpu = None
    if dev.type == "cuda":
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        gpu = {"index": index, "name": properties.name, "total_memory_bytes": properties.total_memory,
               "compute_capability": [properties.major, properties.minor]}
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {"schema": "fid-pytorch-fid-v1", "fid": score, "interpretation": CAUTION,
            "provenance_user_supplied_unverified": provenance,
            "selection": {"seed": seed, "algorithm": "sha256 rank JSON [fid-selection-v1, seed as string, stream, filename]; filename tie-break; top-level files only",
                          "real": {"directory": str(real[0]), "available_count": len(real[1]), "available_names": [p.name for p in real[1]], "count": len(real[2]), "images": real[3]},
                          "generated": {"directory": str(gen[0]), "available_count": len(gen[1]), "available_names": [p.name for p in gen[1]], "count": len(gen[2]), "images": gen[3]}},
            "backend": {"name": "pytorch-fid", "version": BACKEND, "weights_url": WEIGHTS_URL,
                        "weights_sha256": WEIGHTS_SHA256, "feature_dimension": 2048,
                        "runner_sha256": file_hash(__file__), "fid_score_py_sha256": file_hash(fid.__file__),
                        "inception_py_sha256": file_hash(__import__('pytorch_fid.inception', fromlist=['']).__file__),
                        "preprocessing": "Pillow Image.open().convert('RGB'), torchvision ToTensor [0,1]; no EXIF transpose or crop; Inception bilinear resize to 299x299 align_corners=False, then 2*x-1",
                        "statistics": "numpy mean and sample covariance (n-1); pytorch-fid scipy sqrtm with upstream singular fallback"},
            "runtime": {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
                        "device": str(dev), "gpu": gpu, "cuda_runtime": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version(), "nvidia_driver": driver,
                        "batch_size": batch_size, "workers": workers, "deterministic_algorithms": True,
                        "tf32": False, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", required=True)
    parser.add_argument("--generated-dir", required=True)
    parser.add_argument("--real-count", type=int, required=True)
    parser.add_argument("--generated-count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--provenance", required=True, help="JSON file with real and generated source/protocol details")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    a = parser.parse_args()
    with open(a.provenance, encoding="utf-8") as f:
        provenance = json.load(f)
    result = evaluate(a.real_dir, a.generated_dir, real_count=a.real_count, generated_count=a.generated_count,
                      seed=a.seed, weights=a.weights, device=a.device, batch_size=a.batch_size,
                      workers=a.workers, provenance=provenance)
    # Write the complete JSON before publishing its exclusive final name.
    import tempfile
    destination = Path(a.output)
    if destination.exists():
        raise FileExistsError(destination)
    fd, temp = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp', dir=destination.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, destination)  # atomic exclusive publication on the same filesystem
    finally:
        os.unlink(temp)
    print(f"FID: {result['fid']}; exploratory, see {a.output}")


if __name__ == "__main__":
    main()
