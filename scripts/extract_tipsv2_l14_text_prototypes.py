"""Encode domain-prior text prototypes with frozen Google TIPSv2-L/14 text encoder."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from smoke_test_tipsv2 import file_hash, load_model


class BytesTokenizer:
    """Exact match to TIPSv2 text_encoder.Tokenizer, reading model_proto bytes for Windows non-ASCII paths."""

    def __init__(self, tokenizer_path: Path):
        self.sp = spm.SentencePieceProcessor(model_proto=tokenizer_path.read_bytes())

    def tokenize(self, input_texts, max_len: int = 64):
        if isinstance(input_texts, str):
            input_texts = [input_texts]
        batch_ids = [self.sp.encode(t.lower(), add_bos=False, add_eos=False) for t in input_texts]
        tokens = np.zeros((len(batch_ids), max_len), dtype=np.int64)
        for i, ids in enumerate(batch_ids):
            length = min(len(ids), max_len)
            tokens[i, :length] = ids[:length]
        is_padding = (tokens == 0).astype(np.int32)
        return tokens, is_padding


CONFIG_NAME = "baseline_tipsv2_l14.json"
TOKEN_CACHE = "cache/tipsv2_l14_all_tokens_20261208_141001_812011.npz"

# Pure domain-prior English prompts for the 5 elemental Bai furniture motif classes (no val/test inspection)
ELEMENT_PROMPTS: dict[str, list[str]] = {
    "geometric": [
        "traditional Chinese geometric lattice pattern and fretwork border",
        "repeating geometric symmetry pattern, key fret, swastika or octagon wood carving",
        "abstract geometric ornament and decorative line grid pattern",
        "geometric woodcarving motif without animals or flowers",
    ],
    "animal": [
        "traditional Chinese carved animal motif such as dragon, phoenix, bird, deer, bat or fish",
        "ornamental animal pattern on traditional wooden furniture",
        "decorative mythical beast, bird, butterfly or wildlife wood carving",
        "animal silhouette and fauna relief pattern",
    ],
    "antique object": [
        "traditional Chinese Bogu antique objects motif such as vase, incense burner, scroll, fan, lantern or musical instrument",
        "carved scholarly objects, bronze vessel, jade chime, ruyi scepter or auspicious treasure pattern",
        "traditional antique artifact and still-life vessel ornament",
        "Chinese antique object wood carving pattern",
    ],
    "plant": [
        "traditional Chinese floral and plant motif such as lotus, peony, plum blossom, bamboo, chrysanthemum or scrolling vine",
        "ornamental flower, leaf and botanical foliage wood carving pattern",
        "decorative plant branches, blossoms and vine arabesque pattern",
        "botanical floral relief pattern on wooden furniture",
    ],
    "Chinese character": [
        "traditional Chinese calligraphy character motif such as Fu, Lu, Shou, Xi or auspicious seal script",
        "carved Chinese characters and stylized auspicious lettering ornament",
        "decorative Chinese calligraphy inscription and character medallion",
        "Chinese character wood carving pattern",
    ],
    "combined": [
        "complex composite Chinese woodcarving combining multiple motifs such as animals, flowers, vases and geometric borders together",
        "combined traditional ornament featuring both floral vines and animals or antique objects in one composition",
    ],
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs" / CONFIG_NAME).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, weights_sha256 = load_model(root, config, device)
    tok_path = root / config["local_snapshot_dir"] / "tokenizer.model"
    model._tokenizer = BytesTokenizer(tok_path)

    class_names = ["geometric", "animal", "antique object", "plant", "Chinese character", "combined"]
    prototypes = []
    per_prompt_embeds = {}
    with torch.inference_mode():
        for name in class_names:
            emb = model.encode_text(ELEMENT_PROMPTS[name])  # (K, 1024)
            emb = F.normalize(emb.float(), dim=-1)
            proto = F.normalize(emb.mean(dim=0, keepdim=True), dim=-1)
            prototypes.append(proto.cpu().numpy())
            per_prompt_embeds[name] = emb.cpu().numpy()

    proto_mat = np.concatenate(prototypes, axis=0)  # (6, 1024)
    elem_proto = proto_mat[:5]  # (5, 1024)

    # Sanity check alignment on the 434 TRAIN split only (5 single-element classes)
    with np.load(root / TOKEN_CACHE, allow_pickle=False) as data:
        cls_tokens = data["cls_tokens"]
        labels = data["labels"]
        train_idx = data["train_idx"]

    tr_cls = cls_tokens[train_idx].astype(np.float64)
    tr_cls = tr_cls / np.linalg.norm(tr_cls, axis=1, keepdims=True)
    tr_y = labels[train_idx]
    single_mask = tr_y < 5
    sims = tr_cls[single_mask] @ elem_proto.astype(np.float64).T
    zs_pred = sims.argmax(axis=1)
    zs_acc = float(np.mean(zs_pred == tr_y[single_mask]))
    print(f"Train-only zero-shot accuracy on 5 elemental classes: {zs_acc:.4f} ({int((zs_pred == tr_y[single_mask]).sum())}/{int(single_mask.sum())})")
    for cid, cname in enumerate(class_names[:5]):
        m = tr_y[single_mask] == cid
        print(f"  {cname:<18}: {np.mean(zs_pred[m] == cid):.4f} (mean sim={sims[m, cid].mean():.4f})")

    out_path = root / "cache" / "tipsv2_l14_text_prototypes.npz"
    np.savez(
        out_path,
        class_names=np.asarray(class_names),
        prototypes_all6=proto_mat.astype(np.float32),
        prototypes_elem5=elem_proto.astype(np.float32),
        weights_sha256=np.asarray(weights_sha256),
        prompts_json=np.asarray(json.dumps(ELEMENT_PROMPTS, ensure_ascii=False)),
    )
    print("Saved text prototypes:", out_path)


if __name__ == "__main__":
    main()
