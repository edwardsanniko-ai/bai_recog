"""Smoke-test frozen qihoo360/fg-clip2-base on one audited training image."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import PIL
from PIL import Image
import torch
import transformers
from transformers import AutoImageProcessor, AutoModelForCausalLM
from transformers.dynamic_module_utils import HF_MODULES_CACHE


CONFIG_NAME = "baseline_fgclip2_base.json"


def file_hash(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sync_local_dynamic_modules(snapshot_dir: Path) -> None:
    mod_name = f"_{snapshot_dir.name}" if snapshot_dir.name[0].isdigit() else snapshot_dir.name
    module_dir = Path(HF_MODULES_CACHE) / "transformers_modules" / mod_name
    module_dir.mkdir(parents=True, exist_ok=True)
    init_file = module_dir / "__init__.py"
    if not init_file.exists():
        init_file.write_text("", encoding="utf-8")
    for py_file in snapshot_dir.glob("*.py"):
        target = module_dir / py_file.name
        if not target.exists() or target.stat().st_size != py_file.stat().st_size:
            shutil.copy2(py_file, target)


def determine_max_value(image: Image.Image) -> int:
    w, h = image.size
    max_val = (w // 16) * (h // 16)
    if max_val > 784:
        return 1024
    if max_val > 576:
        return 784
    if max_val > 256:
        return 576
    if max_val > 128:
        return 256
    return 128


def load_model_and_processor(root: Path, config: dict, device: torch.device):
    if config["allow_parameter_updates"] or not config["backbone_frozen"]:
        raise ValueError("Frozen inference only.")
    snapshot_dir = root / config["local_snapshot_dir"]
    weights = snapshot_dir / config["weights_filename"]
    if weights.stat().st_size != config["weights_size_bytes"]:
        raise RuntimeError("FG-CLIP 2 weights size mismatch.")
    weights_sha256 = file_hash(weights)
    sync_local_dynamic_modules(snapshot_dir)
    processor = AutoImageProcessor.from_pretrained(str(snapshot_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir),
        trust_remote_code=True,
        local_files_only=True,
    ).eval().to(device)
    model.requires_grad_(False)
    return model, processor, weights_sha256


def extract_single_feature(model, processor, image: Image.Image, device: torch.device) -> np.ndarray:
    image = image.convert("RGB")
    max_patches = determine_max_value(image)
    inputs = processor(images=image, max_num_patches=max_patches, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        feats = model.get_image_features(**inputs)
    return feats.detach().float().cpu().numpy()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=root.parent / "bai_data")
    args = parser.parse_args()

    config_path = root / "configs" / CONFIG_NAME
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = root / "data" / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = manifest["split_indices"]["train"][0]
    record = manifest["records"][index]
    image_path = args.data_root / record["relative_image"]
    if file_hash(image_path) != record["sha256"]:
        raise RuntimeError("Image hash mismatch.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    model, processor, weights_sha256 = load_model_and_processor(root, config, device)
    load_seconds = time.perf_counter() - t0

    with Image.open(image_path) as source:
        t1 = time.perf_counter()
        features = extract_single_feature(model, processor, source, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_seconds = time.perf_counter() - t1

    if features.shape != (1, config["expected_feature_dim"]) or not np.isfinite(features).all():
        raise RuntimeError(f"Feature shape/finite check failed: {features.shape}")

    frozen = all(not p.requires_grad for p in model.parameters())
    param_count = sum(p.numel() for p in model.parameters())
    peak = torch.cuda.max_memory_allocated(device) / (2**30) if device.type == "cuda" else None
    print("Model:", config["paper_model"], "| Params:", param_count, "| Feature:", tuple(features.shape), "| Peak GPU GiB:", round(peak, 3))

    now = datetime.now(timezone(timedelta(hours=8)))
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    report = {
        "timestamp": now.isoformat(),
        "status": "fgclip2_base_single_image_smoke_passed_no_training",
        "paper_model": config["paper_model"],
        "model_repo": config["model_repo"],
        "requested_revision": config["requested_revision"],
        "resolved_revision": config["requested_revision"],
        "weights_sha256": weights_sha256,
        "config_relative": f"configs/{CONFIG_NAME}",
        "config_sha256": file_hash(config_path),
        "script_sha256": file_hash(Path(__file__)),
        "code_commit": git.stdout.strip() if git.returncode == 0 else None,
        "manifest_sha256": file_hash(manifest_path),
        "sample_index": record["index"],
        "image_relative": record["relative_image"],
        "image_sha256": record["sha256"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "feature_source": "official_fgclip2_get_image_features_naflex",
        "feature_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "all_finite": True,
        "all_parameters_frozen": frozen,
        "parameter_count": param_count,
        "load_seconds": round(load_seconds, 4),
        "single_image_infer_seconds": round(infer_seconds, 4),
        "peak_gpu_gib": round(peak, 4) if peak is not None else None,
        "optimizer_updates": 0,
        "classification_performed": False,
        "test_evaluated": False,
        "allow_tf32": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "pillow_version": PIL.__version__,
    }
    report_path = root / "logs" / f"fgclip2_base_smoke_{now.strftime('%Y%m%d_%H%M%S_%f')}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved report:", report_path)


if __name__ == "__main__":
    main()
