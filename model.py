import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling_internvl_chat import InternVLChatModel


class VideoAnomalyDetectionModel(nn.Module):
    def __init__(
        self,
        model_path,
        freeze_backbone=True,
        temporal_threshold: float = 0.99,
        semantic_top_k: int = 64,
    ):
        super().__init__()

        self.internvl_model = InternVLChatModel.from_pretrained(
            model_path,
            use_flash_attn=True,
            torch_dtype=torch.bfloat16,
        )

        self.vision_model = self.internvl_model.vision_model
        self.language_model = self.internvl_model.language_model
        self.mlp1 = self.internvl_model.mlp1

        self.downsample_ratio = self.internvl_model.downsample_ratio
        self.patch_size = self.internvl_model.patch_size
        self.num_image_token = self.internvl_model.num_image_token

        self.img_context_token_id = None
        self.tokenizer = None

        hidden_size = self.language_model.config.hidden_size
        self.register_buffer(
            "vision_pad_embed",
            torch.zeros(1, hidden_size, dtype=torch.bfloat16),
        )

        self.temporal_threshold = temporal_threshold
        self.semantic_top_k = semantic_top_k

        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        if freeze_backbone:
            for p in self.vision_model.parameters():
                p.requires_grad = False
            for p in self.mlp1.parameters():
                p.requires_grad = False
            for p in self.language_model.parameters():
                p.requires_grad = False

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(
            n,
            int(h * scale_factor),
            int(w * scale_factor),
            int(c / (scale_factor * scale_factor)),
        )
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        vit_embeds = self.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state

        vit_embeds = vit_embeds[:, 1:, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    def _temporal_pruning(
        self,
        vit_embeddings: torch.Tensor,
        num_frames: int,
        num_patches_per_frame: int,
    ):

        B, L, C = vit_embeddings.shape
        expected_l = num_frames * num_patches_per_frame
        if L != expected_l:
            raise ValueError(
                f"Unexpected visual token length: got {L}, expected {expected_l}"
            )

        tokens_by_frame = vit_embeddings.view(B, num_frames, num_patches_per_frame, C)

        reference_indices = torch.zeros(
            B,
            num_patches_per_frame,
            dtype=torch.long,
            device=vit_embeddings.device,
        )
        keep_mask = torch.ones(
            B,
            num_frames,
            num_patches_per_frame,
            dtype=torch.bool,
            device=vit_embeddings.device,
        )

        batch_indices = torch.arange(
            vit_embeddings.size(0), device=vit_embeddings.device
        ).view(-1, 1)
        batch_indices = batch_indices.expand(-1, num_patches_per_frame)
        patch_indices = torch.arange(
            num_patches_per_frame, device=vit_embeddings.device
        ).view(1, -1)
        patch_indices = patch_indices.expand(B, -1)

        for t in range(1, num_frames):
            reference_tokens = tokens_by_frame[
                batch_indices, reference_indices, patch_indices
            ]
            current_tokens = tokens_by_frame[:, t, :, :]

            ref_norm = F.normalize(reference_tokens, p=2, dim=-1)
            cur_norm = F.normalize(current_tokens, p=2, dim=-1)
            similarities = (cur_norm * ref_norm).sum(dim=-1)

            is_redundant = similarities > self.temporal_threshold
            keep_mask[:, t, :] = ~is_redundant
            reference_indices = torch.where(
                is_redundant,
                reference_indices,
                torch.full_like(reference_indices, t),
            )

        return keep_mask.view(B, -1)

    def _semantic_pruning(
        self,
        visual_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        abnormal_mask: torch.Tensor,
    ):

        num_real_tokens = visual_embeds.shape[0]
        k = self.semantic_top_k

        if k <= 0:
            return visual_embeds, num_real_tokens

        if num_real_tokens > k:
            abnormal_embeds = text_embeds[abnormal_mask]
            if abnormal_embeds.numel() == 0:
                return visual_embeds[:k], k

            abnormal_embeds_norm = F.normalize(abnormal_embeds, p=2, dim=1)
            visual_embeds_norm = F.normalize(visual_embeds, p=2, dim=1)
            similarity_matrix = torch.matmul(abnormal_embeds_norm, visual_embeds_norm.T)
            relevance_scores, _ = torch.max(similarity_matrix, dim=0)
            _, topk_indices = torch.topk(relevance_scores, k=k)

            topk_indices = torch.sort(topk_indices).values
            return visual_embeds[topk_indices], k

        if num_real_tokens < k:
            padding_needed = k - num_real_tokens
            padding_tensor = self.vision_pad_embed.to(
                device=visual_embeds.device,
                dtype=visual_embeds.dtype,
            ).expand(padding_needed, -1)
            padded_embeds = torch.cat([visual_embeds, padding_tensor], dim=0)
            return padded_embeds, num_real_tokens

        return visual_embeds, num_real_tokens

    def _get_pad_embed(self, hidden_size, device):
        if self.tokenizer is not None and self.tokenizer.pad_token_id is not None:
            pad_token_id = self.tokenizer.pad_token_id
            return (
                self.language_model.get_input_embeddings()
                .weight[pad_token_id]
                .to(
                    device=device,
                    dtype=torch.bfloat16,
                )
            )
        return torch.zeros(hidden_size, device=device, dtype=torch.bfloat16)

    def forward(
        self,
        pixel_values,
        input_ids,
        attention_mask=None,
        abnormal_mask=None,
        return_embedding=False,
    ):
        if abnormal_mask is None:
            raise ValueError(
                "abnormal_mask is required for abnormal-token TP/SP model."
            )
        if self.img_context_token_id is None:
            raise ValueError(
                "img_context_token_id is not set. Call set_tokenizer_info() first."
            )

        B, T, _, H, W = pixel_values.shape
        device = pixel_values.device

        if attention_mask is None:
            attention_mask = torch.ones_like(
                input_ids, dtype=torch.long, device=input_ids.device
            )

        frames = pixel_values.reshape(-1, 3, H, W)
        with torch.no_grad():
            vit_embeddings = self.extract_feature(frames).to(torch.bfloat16)

        _, num_patches_per_frame, C = vit_embeddings.shape
        flat_vit_embeds = vit_embeddings.view(B, T * num_patches_per_frame, C)

        keep_mask = self._temporal_pruning(
            flat_vit_embeds,
            num_frames=T,
            num_patches_per_frame=num_patches_per_frame,
        )

        text_embeds = self.language_model.get_input_embeddings()(input_ids).to(
            torch.bfloat16
        )
        attention_mask = attention_mask.to(device)
        abnormal_mask = abnormal_mask.to(device)
        img_context_mask = input_ids.to(device).eq(self.img_context_token_id)

        compact_inputs_embeds = []
        compact_attention_masks = []

        for i in range(B):
            survived_visual = flat_vit_embeds[i][keep_mask[i]]

            final_visual_embeds, num_real_visual = self._semantic_pruning(
                visual_embeds=survived_visual,
                text_embeds=text_embeds[i],
                abnormal_mask=abnormal_mask[i],
            )

            context_positions = torch.where(img_context_mask[i])[0]

            if context_positions.numel() > 0:
                start = int(context_positions[0].item())
                end = int(context_positions[-1].item()) + 1

                before_embeds = text_embeds[i, :start]
                after_embeds = text_embeds[i, end:]

                before_attn = attention_mask[i, :start]
                after_attn = attention_mask[i, end:]

            else:
                before_embeds = text_embeds.new_zeros((0, C))
                after_embeds = text_embeds[i]

                before_attn = attention_mask.new_zeros((0,))
                after_attn = attention_mask[i]

            visual_len = final_visual_embeds.shape[0]
            visual_attn = torch.zeros(visual_len, dtype=torch.long, device=device)
            visual_attn[:num_real_visual] = 1

            sample_embeds = torch.cat(
                [before_embeds, final_visual_embeds, after_embeds], dim=0
            )
            sample_attention = torch.cat([before_attn, visual_attn, after_attn], dim=0)

            compact_inputs_embeds.append(sample_embeds)
            compact_attention_masks.append(sample_attention)

        max_len = max(x.shape[0] for x in compact_inputs_embeds)
        pad_embed = self._get_pad_embed(C, device)

        padded_inputs_embeds = pad_embed.view(1, 1, C).expand(B, max_len, C).clone()
        padded_attention_mask = torch.zeros(B, max_len, dtype=torch.long, device=device)

        for i, (emb, attn) in enumerate(
            zip(compact_inputs_embeds, compact_attention_masks)
        ):
            L = emb.shape[0]
            padded_inputs_embeds[i, :L] = emb
            padded_attention_mask[i, :L] = attn

        outputs = self.language_model(
            inputs_embeds=padded_inputs_embeds,
            attention_mask=padded_attention_mask,
            return_dict=True,
            output_hidden_states=True,
            use_cache=False,
        )

        last_hidden_state = outputs.hidden_states[-1]

        snippet_repr = torch.stack(
            [
                hidden[mask.bool()][-1]
                for hidden, mask in zip(last_hidden_state, padded_attention_mask)
            ]
        )

        logits = self.anomaly_head(snippet_repr.to(torch.bfloat16))

        if return_embedding:
            return logits, snippet_repr.detach()
        return logits

    def set_tokenizer_info(
        self,
        tokenizer,
        IMG_CONTEXT_TOKEN="<IMG_CONTEXT>",
        VISION_PAD_TOKEN="<|vision_pad|>",
    ):
        self.tokenizer = tokenizer
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        vision_pad_token_id = tokenizer.convert_tokens_to_ids(VISION_PAD_TOKEN)

        if self.img_context_token_id is None or self.img_context_token_id < 0:
            raise ValueError(
                f"'{IMG_CONTEXT_TOKEN}' not in tokenizer. Add it as a special token."
            )
        if vision_pad_token_id is None or vision_pad_token_id < 0:
            raise ValueError(
                f"'{VISION_PAD_TOKEN}' not in tokenizer. Add it as a special token."
            )

        with torch.no_grad():
            self.vision_pad_embed.copy_(
                self.language_model.get_input_embeddings()
                .weight[vision_pad_token_id]
                .clone()
                .unsqueeze(0)
                .to(dtype=torch.bfloat16)
            )
