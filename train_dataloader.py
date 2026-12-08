import json

import numpy as np
import torch
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from test_dataloader import build_prompt_tokens, infer_video_label, resolve_npy_path


def collate_fn_train(batch):
    frames = torch.stack([b["frames"] for b in batch], dim=0)
    max_len = max(b["input_ids"].size(0) for b in batch)
    input_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    abnormal_mask = torch.zeros((len(batch), max_len), dtype=torch.bool)

    for i, b in enumerate(batch):
        L = b["input_ids"].size(0)
        input_ids[i, :L] = b["input_ids"]
        attention_mask[i, :L] = b["attention_mask"]
        abnormal_mask[i, :L] = b["abnormal_mask"]

    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    video_idxs = torch.tensor([b["video_idx"] for b in batch], dtype=torch.long)
    return {
        "frames": frames,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "abnormal_mask": abnormal_mask,
        "labels": labels,
        "video_indices": video_idxs,
    }


class CueBenchTrainDataset(Dataset):
    def __init__(
        self,
        metadata_json_path: str,
        tokenizer: AutoTokenizer,
        snippet_length: int = 4,
        max_snippets_per_video: int = -1,
        img_start_token: str = "<img>",
        img_end_token: str = "</img>",
        img_context_token: str = "<IMG_CONTEXT>",
        num_image_token: int = 256,
    ):
        self.snippet_length = snippet_length
        self.max_snippets = max_snippets_per_video
        self.img_start_token = img_start_token
        self.img_end_token = img_end_token
        self.img_context_token = img_context_token
        self.tokenizer = tokenizer
        self.num_image_token = num_image_token

        with open(metadata_json_path, "r") as f:
            self.video_metadata = json.load(f)

        self.video_list = list(self.video_metadata.keys())
        self.labels = {
            v: infer_video_label(self.video_metadata[v]) for v in self.video_list
        }

        self.snippets = []
        self.video_to_snippets = defaultdict(list)
        for vid_idx, vname in enumerate(self.video_list):
            n_snip = int(self.video_metadata[vname]["n_snippets"])
            if self.max_snippets is not None and self.max_snippets > 0:
                n_snip = min(n_snip, self.max_snippets)
            for sn in range(n_snip):
                self.video_to_snippets[vid_idx].append(len(self.snippets))
                self.snippets.append(
                    {"video_idx": vid_idx, "snippet_idx": sn, "video_name": vname}
                )

        self._loaded_snippets = {}

    def __len__(self):
        return len(self.snippets)

    def _load_video_array(self, vid_idx):
        if vid_idx not in self._loaded_snippets:
            vname = self.video_list[vid_idx]
            npy_path = self.video_metadata[vname]["npy_path"]
            self._loaded_snippets[vid_idx] = np.load(
                resolve_npy_path(npy_path), mmap_mode="r"
            )
        return self._loaded_snippets[vid_idx]

    def __getitem__(self, idx):
        info = self.snippets[idx]
        vid_idx = info["video_idx"]
        sn_idx = info["snippet_idx"]
        vname = self.video_list[vid_idx]

        arr = self._load_video_array(vid_idx)
        frames = torch.from_numpy(arr[sn_idx].copy()).float()
        if frames.shape[0] != self.snippet_length:
            indices = torch.linspace(
                0, frames.shape[0] - 1, self.snippet_length, dtype=torch.long
            )
            frames = frames[indices]

        input_ids, attention_mask, abnormal_mask = build_prompt_tokens(
            tokenizer=self.tokenizer,
            num_image_token=self.num_image_token,
            num_frames=self.snippet_length,
            img_start_token=self.img_start_token,
            img_end_token=self.img_end_token,
            img_context_token=self.img_context_token,
        )

        return {
            "frames": frames,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "abnormal_mask": abnormal_mask,
            "label": self.labels[vname],
            "video_idx": vid_idx,
            "video_name": vname,
            "snippet_idx": sn_idx,
        }

    def get_video_snippets(self, video_idx: int):
        return self.video_to_snippets.get(video_idx, [])

    def get_video_label(self, video_idx: int):
        return self.labels[self.video_list[video_idx]]

    def get_total_videos(self):
        return len(self.video_list)

    def get_snippet(self, video_idx: int, snippet_idx: int):
        idx = self.video_to_snippets[video_idx][snippet_idx]
        return self[idx]

    def get_video_name(self, video_idx: int):
        return self.video_list[video_idx]


def get_video_anomaly_dataloader(
    metadata_json_path: str,
    tokenizer: AutoTokenizer,
    batch_size: int = 8,
    num_workers: int = 0,
    snippet_length: int = 4,
    image_size: int = 448,
    max_snippets: int = -1,
    shuffle: bool = True,
    img_start_token: str = "<img>",
    img_end_token: str = "</img>",
    img_context_token: str = "<IMG_CONTEXT>",
    num_image_token: int = 256,
):
    dataset = CueBenchTrainDataset(
        metadata_json_path=metadata_json_path,
        tokenizer=tokenizer,
        snippet_length=snippet_length,
        max_snippets_per_video=max_snippets,
        img_start_token=img_start_token,
        img_end_token=img_end_token,
        img_context_token=img_context_token,
        num_image_token=num_image_token,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_train,
    )
    return loader, dataset


def create_video_batches(dataset, video_idx: int, batch_size: int = 8):
    idxs = dataset.get_video_snippets(video_idx)
    for i in range(0, len(idxs), batch_size):
        batch_i = idxs[i : i + batch_size]
        batch = [dataset[idx] for idx in batch_i]
        yield collate_fn_train(batch)
