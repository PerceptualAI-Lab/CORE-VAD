import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.utils import logging as transformers_logging
from huggingface_hub.utils import disable_progress_bars

from model import VideoAnomalyDetectionModel
from test_dataloader import get_test_loader_cuebench

ROOT = Path(__file__).resolve().parent


def build_model(model_path, temporal_threshold=0.99, semantic_top_k=64):
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    disable_progress_bars()
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT))
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<img>",
                "</img>",
                "<IMG_CONTEXT>",
                "<|vision_pad|>",
            ]
        }
    )
    model = VideoAnomalyDetectionModel(
        model_path,
        freeze_backbone=True,
        temporal_threshold=temporal_threshold,
        semantic_top_k=semantic_top_k,
    )
    model.language_model.resize_token_embeddings(len(tokenizer))
    model.set_tokenizer_info(tokenizer)
    return model, tokenizer


def load_gt(path):
    gt = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4 or len(parts[2:]) % 2:
            raise ValueError(f"Invalid GT line: {line}")
        values = list(map(int, parts[2:]))
        gt[Path(parts[0]).stem] = [
            (s, e) for s, e in zip(values[::2], values[1::2]) if 0 <= s <= e
        ]
    return gt


@torch.no_grad()
def evaluate(model, loader, gt, device, desc="Validation"):
    missing = [v for v in loader.dataset.video_names if Path(v).stem not in gt]
    if missing:
        raise ValueError(f"Missing GT for {len(missing)} videos: {missing[:3]}")
    model.eval()
    scores, labels = [], []
    for frames, ids, mask, abnormal, ranges, names in tqdm(loader, desc=desc):
        logits = model(
            frames.to(device, dtype=torch.bfloat16),
            ids.to(device),
            mask.to(device),
            abnormal_mask=abnormal.to(device),
        )
        probs = logits.sigmoid().flatten().float().cpu().numpy()
        for score, (start, end), name in zip(probs, ranges, names):
            indices = np.arange(int(start), int(end) + 1)
            target = np.zeros(len(indices), dtype=np.uint8)
            for s, e in gt[Path(name).stem]:
                target |= ((indices >= s) & (indices <= e)).astype(np.uint8)
            scores.append(np.full(len(indices), score, dtype=np.float32))
            labels.append(target)
    if not labels:
        raise ValueError("Evaluation dataset has no snippets")
    labels, scores = np.concatenate(labels), np.concatenate(scores)
    if len(np.unique(labels)) != 2:
        raise ValueError("Full-set AUC requires both normal and abnormal frames")
    return float(roc_auc_score(labels, scores))


def main():
    p = argparse.ArgumentParser(
        description="Shared full-set frame micro AUC evaluation and standalone checkpoint testing."
    )
    p.add_argument("--meta_json", required=True)
    p.add_argument("--gt_txt", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument(
        "--model_path", default=None, help="Override checkpoint pretrained model path"
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output_json", default=str(ROOT / "results/test_auc.json"))
    args = p.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ckpt.get("representation") != "last_text_token":
        raise ValueError("Testing requires a last-text-token checkpoint")
    config = ckpt["config"]
    model, tokenizer = build_model(
        args.model_path or config["model_path"],
        config["temporal_threshold"],
        config["semantic_top_k"],
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(args.device, dtype=torch.bfloat16)
    loader = get_test_loader_cuebench(
        args.meta_json,
        tokenizer,
        num_image_token=model.num_image_token,
        snippet_length=config["snippet_length"],
        batch_size=args.batch_size,
        num_workers=0,
    )
    auc = evaluate(model, loader, load_gt(args.gt_txt), args.device, desc="Test")
    result = dict(
        micro_auc=auc,
        num_videos=len(loader.dataset.video_names),
        checkpoint=args.ckpt,
        metadata=args.meta_json,
        gt=args.gt_txt,
    )
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"CueBench full-set AUC: {auc:.6f} ({auc * 100:.2f}%)")


if __name__ == "__main__":
    main()
