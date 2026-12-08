"""Cache frozen Google TIPSv2-L/14 cls_token, register_tokens, and 32x32 patch_tokens (using mathematically equivalent PyTorch SDPA)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers

from smoke_test_tipsv2 import file_hash, load_model, make_transform


CONFIG_NAME = "baseline_tipsv2_l14.json"
BASELINE_CLS_CACHE = "cache/tipsv2_l14_features_20261208_132432_844011.npz"


def patch_attention_with_sdpa(model: torch.nn.Module) -> int:
    """Replace vanilla q@k.T attention with PyTorch native SDPA (mathematically identical)."""
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ in ("Attention", "MemEffAttention") and hasattr(module, "qkv"):
            def _make_sdpa_forward(attn_mod):
                def _sdpa_forward(x: torch.Tensor, attn_bias=None) -> torch.Tensor:
                    if attn_bias is not None:
                        raise ValueError("SDPA patch does not support custom attn_bias")
                    b, n, c = x.shape
                    qkv = (
                        attn_mod.qkv(x)
                        .reshape(b, n, 3, attn_mod.num_heads, c // attn_mod.num_heads)
                        .permute(2, 0, 3, 1, 4)
                    )
                    q, k, v = qkv[0], qkv[1], qkv[2]
                    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
                    out = out.transpose(1, 2).reshape(b, n, c)
                    out = attn_mod.proj(out)
                    out = attn_mod.proj_drop(out)
                    return out
                return _sdpa_forward
            module.forward = _make_sdpa_forward(module)
            patched += 1
    return patched


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=root.parent / "bai_data")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    config_path = root / "configs" / CONFIG_NAME
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = root / "data" / "splits.json"
    manifest_hash = file_hash(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records, split = manifest["records"], manifest["split_indices"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, weights_sha256 = load_model(root, config, device)
    patched = patch_attention_with_sdpa(model.vision_encoder)
    print(f"Patched {patched} attention blocks with PyTorch native SDPA.", flush=True)
    transform = make_transform(config["expected_image_size"])

    t0 = time.perf_counter()
    cls_batches: list[np.ndarray] = []
    reg_batches: list[np.ndarray] = []
    patch_batches: list[np.ndarray] = []

    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        tensors = []
        for record in batch:
            path = args.data_root / record["relative_image"]
            if not path.is_file() or file_hash(path) != record["sha256"]:
                raise RuntimeError(f"Image mismatch: {record['relative_image']}")
            with Image.open(path) as source:
                tensors.append(transform(source.convert("RGB")))
        inputs = torch.stack(tensors).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model.encode_image(inputs)
            cls = out.cls_token[:, 0, :].detach().float().cpu().numpy()
            reg = out.register_tokens.detach().float().cpu().numpy()
            patches = out.patch_tokens.detach().to(torch.float16).cpu().numpy()
        if not (np.isfinite(cls).all() and np.isfinite(reg).all() and np.isfinite(patches).all()):
            raise RuntimeError("Non-finite tokens encountered.")
        cls_batches.append(cls)
        reg_batches.append(reg)
        patch_batches.append(patches)
        done = start + len(batch)
        if done % 160 == 0 or done == len(records):
            print(f"Processed: {done}/620 ({time.perf_counter() - t0:.1f}s)", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / (2**30) if device.type == "cuda" else None

    cls_tokens = np.concatenate(cls_batches, axis=0)
    register_tokens = np.concatenate(reg_batches, axis=0)
    patch_tokens = np.concatenate(patch_batches, axis=0)
    labels = np.asarray([r["class_id"] for r in records], dtype=np.int64)

    # Verify exact numerical alignment with the locked baseline cls_token cache
    with np.load(root / BASELINE_CLS_CACHE, allow_pickle=False) as base:
        base_cls = base["features"]
    a = cls_tokens.astype(np.float64)
    b = base_cls.astype(np.float64)
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    min_cos, mean_cos = float(cos.min()), float(cos.mean())
    print(f"Alignment vs locked baseline CLS: min_cos={min_cos:.6f}, mean_cos={mean_cos:.6f}", flush=True)
    if min_cos < 0.9999:
        raise RuntimeError(f"SDPA CLS diverged from baseline: min_cos={min_cos}")

    now = datetime.now(timezone(timedelta(hours=8)))
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")
    output = root / "cache" / f"tipsv2_l14_all_tokens_{stamp}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Save uncompressed for fast memory-mapped / rapid ablation loading (still ~1.3 GB, gitignored)
    np.savez(
        output,
        cls_tokens=cls_tokens,
        register_tokens=register_tokens,
        patch_tokens=patch_tokens,
        labels=labels,
        sample_indices=np.arange(620, dtype=np.int64),
        categories=np.asarray(manifest["categories"]),
        model_id=np.asarray(config["paper_model"]),
        model_revision=np.asarray(config["requested_revision"]),
        manifest_sha256=np.asarray(manifest_hash),
        train_idx=np.asarray(split["train"], dtype=np.int64),
        val_idx=np.asarray(split["validation"], dtype=np.int64),
        test_idx=np.asarray(split["test"], dtype=np.int64),
    )

    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    report = {
        "timestamp": now.isoformat(),
        "status": "tipsv2_l14_all_tokens_cached_no_training_or_metrics",
        "paper_model": config["paper_model"],
        "resolved_revision": config["requested_revision"],
        "weights_sha256": weights_sha256,
        "manifest_sha256": manifest_hash,
        "code_commit": git.stdout.strip() if git.returncode == 0 else None,
        "cache_relative": output.relative_to(root).as_posix(),
        "cls_shape": list(cls_tokens.shape),
        "register_shape": list(register_tokens.shape),
        "patch_shape": list(patch_tokens.shape),
        "patch_dtype": str(patch_tokens.dtype),
        "sdpa_patched_blocks": patched,
        "baseline_cls_min_cosine": min_cos,
        "baseline_cls_mean_cosine": mean_cos,
        "extraction_batch_size": args.batch_size,
        "extraction_seconds": round(elapsed, 2),
        "peak_gpu_gib": round(peak, 4) if peak is not None else None,
        "compute_dtype": "bfloat16_autocast_sdpa",
        "test_evaluated": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    report_path = root / "logs" / f"tipsv2_l14_all_tokens_cache_{stamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done! cls={cls_tokens.shape}, reg={register_tokens.shape}, patches={patch_tokens.shape}")
    print(f"Elapsed: {elapsed:.2f}s | Peak GPU GiB: {peak:.3f}")
    print("Saved cache:", output)
    print("Saved report:", report_path)


if __name__ == "__main__":
    main()
