"""Cold-path UMT5 prompt encoder (lazy transformers import, never called in hot loop)."""

from __future__ import annotations

import torch


class UMT5PromptEncoder:
    """Cold-path text encoder producing ``[1, text_len, text_dim]`` embeddings for Wan DiT."""

    def __init__(
        self,
        model_path: str,
        *,
        tokenizer_path: str | None = None,
        text_len: int = 512,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.text_len = text_len
        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
        self.encoder = UMT5EncoderModel.from_pretrained(model_path, torch_dtype=dtype)
        self.encoder.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, prompt: str) -> torch.Tensor:
        tokens = self.tokenizer(
            [prompt],
            padding="max_length",
            max_length=self.text_len,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.device)
        attn_mask = tokens.attention_mask.to(self.device)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        return hidden * attn_mask.unsqueeze(-1).to(hidden.dtype)
