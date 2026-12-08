import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from train_dataloader import (
    get_video_anomaly_dataloader,
    create_video_batches,
    collate_fn_train,
)
from test_dataloader import get_test_loader_cuebench, infer_video_label
from test import build_model, evaluate, load_gt


def parse_args():
    p = argparse.ArgumentParser(
        description="CueBench N+A: frozen InternVL3-1B + temporal/semantic pruning + trainable anomaly head."
    )
    p.add_argument("--train_metadata_json", required=True)
    p.add_argument("--val_metadata_json", required=True)
    p.add_argument("--gt_txt", required=True)
    p.add_argument("--cd_json", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--experiment_name", required=True)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--log_dir", required=True)
    p.add_argument("--resume", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--validation_unit", choices=["epoch", "iter"], required=True)
    p.add_argument("--val_interval", type=int, required=True)
    p.add_argument("--max_steps", type=int, required=True)
    p.add_argument("--batch_size", type=int, required=True)
    p.add_argument("--valid_batch", type=int, required=True)
    p.add_argument("--snippet_length", type=int, required=True)
    p.add_argument("--videos_per_class", type=int, required=True)
    p.add_argument("--top_k", type=int, required=True)
    p.add_argument("--semantic_top_k", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--weight_decay", type=float, required=True)
    p.add_argument("--ca_mil_weight", type=float, required=True)
    p.add_argument("--temporal_threshold", type=float, required=True)
    return p.parse_args()


def forward_batch(model, batch, device):
    return model(
        batch["frames"].to(device, dtype=torch.bfloat16),
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        abnormal_mask=batch["abnormal_mask"].to(device),
    )


def load_cd_scores(path, metadata):
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("CD JSON must map video names to snippet CD score lists")
    normalized = {}
    for name, values in raw.items():
        key = Path(name).stem
        if key in normalized:
            raise ValueError(f"Duplicate CD video key: {name}")
        normalized[key] = values
    result = {}
    for name, info in metadata.items():
        count = info["n_snippets"]
        if not isinstance(count, int) or count < 1:
            raise ValueError(f"Invalid snippet count for {name}: {count}")
        if not infer_video_label(info):
            continue
        key = Path(name).stem
        if key not in normalized:
            raise ValueError(f"Missing CD scores for abnormal video: {name}")
        values = normalized[key]
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(
                f"CD scores for {name} must contain exactly {count} values"
            )
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise ValueError(f"CD scores must be numeric: {name}")
        scores = np.asarray(values, dtype=np.float64)
        if not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError(f"CD scores must be finite and nonnegative: {name}")
        result[name] = scores
    return result


def configure_cd(args, metadata):
    if args.ca_mil_weight == 0:
        scores = None
    elif not args.cd_json or not Path(args.cd_json).exists():
        scores = None
    else:
        scores = load_cd_scores(args.cd_json, metadata)
    args.ca_mil_enabled = scores is not None
    args.effective_ca_mil_weight = args.ca_mil_weight if args.ca_mil_enabled else 0.0
    return scores


def ca_mil_weights(scores, cd_scores, top_k, cd_weight):
    count = len(scores)
    if count == 0 or (cd_scores is not None and count != len(cd_scores)):
        raise ValueError(
            "Anomaly scores and CD scores must have the same nonzero length"
        )
    k = min(top_k, count)
    score_indices = np.argsort(-np.asarray(scores), kind="stable")[:k]
    weights = np.zeros(count, dtype=np.float64)
    weights[score_indices] += 1.0 / k
    if cd_scores is not None and cd_weight > 0:
        cd_indices = np.argsort(-np.asarray(cd_scores), kind="stable")[:k]
        weights[cd_indices] += cd_weight / k
    return weights


def backward_video_loss(model, dataset, vid, weights, args, group_size):
    selected = np.flatnonzero(weights > 0)
    total = 0.0
    for offset in range(0, len(selected), args.batch_size):
        indices = selected[offset : offset + args.batch_size]
        batch = collate_fn_train([dataset.get_snippet(vid, int(i)) for i in indices])
        logits = forward_batch(model, batch, args.device).float().flatten()
        losses = F.binary_cross_entropy_with_logits(
            logits,
            batch["labels"].to(args.device, dtype=torch.float32),
            reduction="none",
        )
        coefficients = torch.as_tensor(
            weights[indices], device=args.device, dtype=torch.float32
        )
        loss = (losses * coefficients).sum() / group_size
        loss.backward()
        total += loss.item()
    return total


def train(args):
    if (
        min(
            args.batch_size,
            args.valid_batch,
            args.epochs,
            args.videos_per_class,
            args.top_k,
            args.snippet_length,
            args.semantic_top_k,
        )
        < 1
    ):
        raise ValueError(
            "Batch sizes, epochs, group sizes and top-k values must be positive"
        )
    if args.val_interval < 1 or args.max_steps < 0:
        raise ValueError(
            "val_interval must be positive and max_steps must be nonnegative"
        )
    if not np.isfinite(args.ca_mil_weight) or args.ca_mil_weight < 0:
        raise ValueError("CA-MIL weight must be finite and nonnegative")
    with open(args.train_metadata_json) as f:
        metadata = json.load(f)
    cd_scores = configure_cd(args, metadata)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = build_model(
        args.model_path, args.temporal_threshold, args.semantic_top_k
    )
    for name, param in model.named_parameters():
        param.requires_grad = "anomaly_head" in name
    model.to(args.device, dtype=torch.bfloat16)
    _, dataset = get_video_anomaly_dataloader(
        args.train_metadata_json,
        tokenizer,
        batch_size=args.batch_size,
        snippet_length=args.snippet_length,
        num_image_token=model.num_image_token,
        shuffle=False,
    )
    val_loader = get_test_loader_cuebench(
        args.val_metadata_json,
        tokenizer,
        num_image_token=model.num_image_token,
        snippet_length=args.snippet_length,
        batch_size=args.valid_batch,
        num_workers=0,
    )
    gt = load_gt(args.gt_txt)
    normal = [
        i for i in range(dataset.get_total_videos()) if dataset.get_video_label(i) == 0
    ]
    abnormal = [
        i for i in range(dataset.get_total_videos()) if dataset.get_video_label(i) == 1
    ]
    n = args.videos_per_class
    if min(len(normal), len(abnormal)) < n:
        raise ValueError("Not enough normal/abnormal videos for a training group")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=args.lr * 0.1
    )
    ckpt_dir = Path(args.checkpoint_dir) / args.experiment_name
    log_dir = Path(args.log_dir) / args.experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    best, start, step = -float("inf"), 1, 0
    resume_state = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("representation") != "last_text_token":
            raise ValueError("Resume requires a last-text-token checkpoint")
        previous_enabled = ckpt["config"].get(
            "ca_mil_enabled", ckpt["config"]["ca_mil_weight"] > 0
        )
        if previous_enabled != args.ca_mil_enabled:
            raise ValueError("Resume requires the same CA-MIL enabled/disabled state")
        for key in (
            "top_k",
            "ca_mil_weight",
            "cd_json",
            "temporal_threshold",
            "semantic_top_k",
            "snippet_length",
            "model_path",
        ):
            if ckpt["config"][key] != vars(args)[key]:
                raise ValueError(f"Resume setting differs: {key}")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        resume_state = ckpt.get("epoch_state")
        start = ckpt["epoch"] if resume_state is not None else ckpt["epoch"] + 1
        best, step = ckpt["best_auc"], ckpt["step"]
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    if args.max_steps and step >= args.max_steps:
        raise ValueError("max_steps must exceed the resumed checkpoint step")

    def validate(epoch, total_loss, count, epoch_state):
        nonlocal best
        auc = evaluate(
            model,
            val_loader,
            gt,
            args.device,
            desc=f"Validation Epoch {epoch}, Iter {step}",
        )
        improved = auc > best
        best = max(best, auc)
        record = dict(
            epoch=epoch,
            step=step,
            train_loss=total_loss / count,
            ca_mil_enabled=args.ca_mil_enabled,
            effective_ca_mil_weight=args.effective_ca_mil_weight,
            micro_auc=auc,
            best_auc=best,
        )
        with (log_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        ckpt = dict(
            representation="last_text_token",
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            config=vars(args),
            epoch_state=epoch_state,
            **record,
            python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=(
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
        )
        torch.save(ckpt, ckpt_dir / "last.pth")
        if improved:
            torch.save(ckpt, ckpt_dir / "best.pth")
        tqdm.write(
            f"Validation Epoch {epoch}, Iter {step}: "
            f"AUC={auc:.6f} ({auc * 100:.2f}%), best={best:.6f}"
        )
        model.eval()
        model.anomaly_head.train()

    for epoch in range(start, args.epochs + 1):
        model.eval()
        model.anomaly_head.train()
        if resume_state is not None:
            nv, av = resume_state["normal_order"], resume_state["abnormal_order"]
            first_group = resume_state["next_group"]
            total_loss, count = resume_state["total_loss"], resume_state["count"]
            if sorted(nv) != normal or sorted(av) != abnormal:
                raise ValueError("Training videos differ from the resumed epoch")
            if resume_state["videos_per_class"] != n:
                raise ValueError(
                    "Cannot change videos_per_class within a resumed epoch"
                )
            resume_state = None
        else:
            nv, av = normal.copy(), abnormal.copy()
            random.shuffle(nv)
            random.shuffle(av)
            first_group, total_loss, count = 0, 0.0, 0
        groups = min(len(nv), len(av)) // n
        end_group = groups
        if args.max_steps:
            end_group = min(groups, first_group + args.max_steps - step)
        progress = tqdm(
            total=end_group,
            initial=first_group,
            desc=f"Epoch {epoch}/{args.epochs}",
        )
        for group in range(first_group, end_group):
            normal_videos = nv[group * n : (group + 1) * n]
            abnormal_videos = av[group * n : (group + 1) * n]
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for vid in normal_videos:
                count_snippets = len(dataset.get_video_snippets(vid))
                weights = np.full(count_snippets, 1.0 / count_snippets)
                group_loss += backward_video_loss(model, dataset, vid, weights, args, n)
                dataset._loaded_snippets.pop(vid, None)
            for vid in abnormal_videos:
                scores = []
                with torch.no_grad():
                    for batch in create_video_batches(dataset, vid, args.batch_size):
                        scores.extend(
                            forward_batch(model, batch, args.device)
                            .flatten()
                            .float()
                            .cpu()
                            .tolist()
                        )
                weights = ca_mil_weights(
                    scores,
                    (
                        cd_scores[dataset.get_video_name(vid)]
                        if cd_scores is not None
                        else None
                    ),
                    args.top_k,
                    args.effective_ca_mil_weight,
                )
                group_loss += backward_video_loss(model, dataset, vid, weights, args, n)
                dataset._loaded_snippets.pop(vid, None)
            optimizer.step()
            total_loss += group_loss
            count += 1
            progress.set_postfix(loss=f"{total_loss / count:.6f}", refresh=False)
            progress.update(1)
            step += 1
            dataset._loaded_snippets.clear()
            epoch_complete = group + 1 == groups
            if epoch_complete:
                scheduler.step()
            stopping = bool(args.max_steps and step >= args.max_steps)
            if stopping or epoch_complete:
                progress.close()
            final_step = stopping or (epoch_complete and epoch == args.epochs)
            scheduled = (
                args.validation_unit == "iter" and step % args.val_interval == 0
            ) or (
                args.validation_unit == "epoch"
                and epoch_complete
                and epoch % args.val_interval == 0
            )
            if scheduled or final_step:
                epoch_state = (
                    None
                    if epoch_complete
                    else dict(
                        normal_order=nv,
                        abnormal_order=av,
                        next_group=group + 1,
                        total_loss=total_loss,
                        count=count,
                        videos_per_class=n,
                    )
                )
                validate(epoch, total_loss, count, epoch_state)
            if stopping:
                return


if __name__ == "__main__":
    train(parse_args())
