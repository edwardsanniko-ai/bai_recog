"""Smoke-test frozen DeepSeek-V4.1-Flash ViT-412M (2026-09) on one audited training image."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import time

from huggingface_hub import hf_hub_download
import numpy as np
import PIL
from PIL import Image
from safetensors.torch import load_file
import timm
from timm.data import create_transform, resolve_model_data_config
import torch


CONFIG_NAME = "baseline_deepseek_vit_412m.json"


def file_hash(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_and_transform(root: Path, config: dict, device: torch.device, local_files_only: bool = True):
    if config["allow_parameter_updates"] or not config["backbone_frozen"]:
        raise ValueError("Frozen inference only.")
    if timm.__version__ != config["implementation_version"]:
        raise RuntimeError(f"Expected timm {config['implementation_version']}, got {timm.__version__}")
    weights_path = Path(
        hf_hub_download(
            repo_id=config["weights_repo"],
            filename=config["weights_filename"],
            revision=config["requested_revision"],
            cache_dir=str(root / "hf_cache"),
            token=False,
            local_files_only=local_files_only,
        )
    )
    if weights_path.stat().st_size != config["weights_size_bytes"]:
        raise RuntimeError("DeepSeek ViT weights size mismatch.")
    weights_sha256 = file_hash(weights_path)
    model = timm.create_model(config["model_name"], pretrained=False)
    state = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)
    return model, transform, data_config, weights_sha256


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
    model, transform, data_config, weights_sha256 = load_model_and_transform(root, config, device, local_files_only=True)
    load_seconds = time.perf_counter() - t0

    with Image.open(image_path) as source:
        inputs = transform(source.convert("RGB")).unsqueeze(0)
    t1 = time.perf_counter()
    with torch.inference_mode():
        features = model(inputs.to(device)).detach().float().cpu().numpy()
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
        "status": "deepseek_vit_412m_single_image_smoke_passed_no_training",
        "paper_model": config["paper_model"],
        "timm_model": config["model_name"],
        "weights_repo": config["weights_repo"],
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
        "input_shape": list(inputs.shape),
        "feature_source": "official_timm_deepseek_vit_412m_avg_rmsnorm",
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
        "data_config": data_config,
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "pillow_version": PIL.__version__,
    }
    report_path = root / "logs" / f"deepseek_vit_412m_smoke_{now.strftime('%Y%m%d_%H%M%S_%f')}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved report:", report_path)


if __name__ == "__main__":
    main()
