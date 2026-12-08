import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from transformers import AutoTokenizer

class_list = ["Anomaly"]
CLASS_LIST_STR = ", ".join(class_list)

PROMPT_PREFIX = (
    "<image>\n You are an anomaly detection expert.Does this video contain an "
)
PROMPT_SUFFIX = "?"


def infer_video_label(info):
    if bool(info.get("has_any_abnormal", False)):
        return 1
    gt_intervals = info.get("gt_intervals", [])
    if isinstance(gt_intervals, list) and len(gt_intervals) > 0:
        return 1
    if info.get("video_type", "") in {"conditional_abnormal", "absolute_abnormal"}:
        return 1
    return 0


def build_prompt_tokens(
    tokenizer,
    num_image_token,
    num_frames,
    img_start_token="<img>",
    img_end_token="</img>",
    img_context_token="<IMG_CONTEXT>",
):
    n_tok = num_image_token * num_frames
    img_tokens = img_start_token + img_context_token * n_tok + img_end_token

    prompt_prefix_no_img = PROMPT_PREFIX.replace("<img>\n ", "")
    prompt_A = img_tokens + prompt_prefix_no_img
    text_A = tokenizer(prompt_A, padding=False, truncation=False, return_tensors="pt")
    input_ids_A = text_A.input_ids[0]
    attn_mask_A = text_A.attention_mask[0]
    abnormal_mask_A = torch.zeros_like(input_ids_A, dtype=torch.bool)

    text_B = tokenizer(
        CLASS_LIST_STR,
        padding=False,
        truncation=False,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_ids_B = text_B.input_ids[0]
    attn_mask_B = text_B.attention_mask[0]
    abnormal_mask_B = torch.ones_like(input_ids_B, dtype=torch.bool)

    text_C = tokenizer(
        PROMPT_SUFFIX,
        padding=False,
        truncation=False,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_ids_C = text_C.input_ids[0]
    attn_mask_C = text_C.attention_mask[0]
    abnormal_mask_C = torch.zeros_like(input_ids_C, dtype=torch.bool)

    input_ids = torch.cat([input_ids_A, input_ids_B, input_ids_C], dim=0)
    attention_mask = torch.cat([attn_mask_A, attn_mask_B, attn_mask_C], dim=0)
    abnormal_mask = torch.cat(
        [abnormal_mask_A, abnormal_mask_B, abnormal_mask_C], dim=0
    )
    return input_ids, attention_mask, abnormal_mask


def resolve_npy_path(path):
    p = Path(path)
    if p.is_file():
        return str(p)
    for old, new in [
        ("/workspace/", "/data2/juhyun/"),
        ("/data2/juhyun/", "/workspace/"),
    ]:
        if str(p).startswith(old):
            candidate = Path(new + str(p)[len(old) :])
            if candidate.is_file():
                return str(candidate)
    raise FileNotFoundError(f"Snippet file not found: {path}")


def collate_fn_test(batch):
    (
        snippets,
        input_ids_list,
        attention_mask_list,
        abnormal_mask_list,
        ranges,
        vnames,
    ) = zip(*batch)
    B = len(batch)
    frames = torch.stack(snippets, dim=0)

    max_len = max(ids.size(0) for ids in input_ids_list)
    input_ids = torch.zeros((B, max_len), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    abnormal_mask = torch.zeros((B, max_len), dtype=torch.bool)

    for i, (ids, mask, ab_mask) in enumerate(
        zip(input_ids_list, attention_mask_list, abnormal_mask_list)
    ):
        L = ids.size(0)
        input_ids[i, :L] = ids
        attention_mask[i, :L] = mask
        abnormal_mask[i, :L] = ab_mask

    return frames, input_ids, attention_mask, abnormal_mask, ranges, vnames


class CueBenchTestSnippetDataset(Dataset):
    def __init__(
        self,
        meta_json: str,
        tokenizer,
        num_image_token: int = 256,
        snippet_length: int = 4,
        img_start_token: str = "<img>",
        img_end_token: str = "</img>",
        img_context_token: str = "<IMG_CONTEXT>",
    ):
        with open(meta_json, "r") as f:
            self.meta = json.load(f)
        self.video_names = list(self.meta.keys())
        self.tokenizer = tokenizer
        self.num_image_token = num_image_token
        self.snippet_length = snippet_length
        self.img_start = img_start_token
        self.img_end = img_end_token
        self.img_ctx = img_context_token

        self.index = []
        for v in self.video_names:
            n = int(self.meta[v]["n_snippets"])
            for sn in range(n):
                self.index.append((v, sn))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        vname, sn = self.index[idx]
        info = self.meta[vname]
        arr = np.load(resolve_npy_path(info["npy_path"]), mmap_mode="r")
        snippet = torch.from_numpy(arr[sn].copy()).float()
        if snippet.shape[0] != self.snippet_length:
            indices = torch.linspace(
                0, snippet.shape[0] - 1, self.snippet_length, dtype=torch.long
            )
            snippet = snippet[indices]
        T = snippet.shape[0]
        input_ids, attention_mask, abnormal_mask = build_prompt_tokens(
            tokenizer=self.tokenizer,
            num_image_token=self.num_image_token,
            num_frames=T,
            img_start_token=self.img_start,
            img_end_token=self.img_end,
            img_context_token=self.img_ctx,
        )
        snippet_range = tuple(info["snippet_ranges"][sn])
        return snippet, input_ids, attention_mask, abnormal_mask, snippet_range, vname


def get_test_loader_cuebench(
    meta_json: str,
    tokenizer,
    num_image_token: int = 256,
    snippet_length: int = 4,
    batch_size: int = 16,
    num_workers: int = 0,
    img_start_token: str = "<img>",
    img_end_token: str = "</img>",
    img_context_token: str = "<IMG_CONTEXT>",
) -> DataLoader:
    dataset = CueBenchTestSnippetDataset(
        meta_json=meta_json,
        tokenizer=tokenizer,
        num_image_token=num_image_token,
        snippet_length=snippet_length,
        img_start_token=img_start_token,
        img_end_token=img_end_token,
        img_context_token=img_context_token,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate_fn_test,
    )
    return loader
