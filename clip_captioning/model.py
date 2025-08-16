import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
from peft import get_peft_model, LoraConfig, TaskType

class CrossModalAttention(nn.Module):
    def __init__(self, vision_dim=768, text_dim=512, hidden_dim=512, num_heads=8):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, text_dim)
        self.norm = nn.LayerNorm(text_dim)

    def forward(self, vision_feats, text_feats):
        v = self.vision_proj(vision_feats)
        t = self.text_proj(text_feats)
        attn_output, _ = self.attn(query=t, key=v, value=v)
        out = self.norm(text_feats + self.out_proj(attn_output))
        return out

class CLIPCaptioningModel(nn.Module):
    def __init__(self, clip_model=None):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if clip_model is None:
            self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        else:
            self.clip = clip_model
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.clip = self.clip.to(self.device)
        self.cross_attn = CrossModalAttention(
            vision_dim=self.clip.config.vision_config.hidden_size,
            text_dim=self.clip.config.text_config.hidden_size
        ).to(self.device)
        self.caption_head = nn.Linear(
            self.clip.config.text_config.hidden_size,
            self.clip.config.text_config.vocab_size
        ).to(self.device)

    def forward(self, pixel_values, input_ids, attention_mask=None):
        pixel_values = pixel_values.to(self.device)
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # Get vision features
        vision_outputs = self.clip.vision_model(pixel_values=pixel_values).last_hidden_state

        # Run text transformer with padding mask only (2D)
        text_outputs = self.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_hidden_states = text_outputs.last_hidden_state

        # Cross-modal attention
        enhanced_feats = self.cross_attn(vision_outputs, text_hidden_states)

        # Caption head
        logits = self.caption_head(enhanced_feats)
        return logits

    def _expand_mask(self, mask: torch.Tensor, dtype: torch.dtype, tgt_len: int = None):
        """
        Expands attention_mask from [bsz, seq_len] to [bsz, 1, tgt_len, src_len]
        """
        bsz, src_len = mask.size()
        tgt_len = tgt_len if tgt_len is not None else src_len
        expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
        inverted_mask = 1.0 - expanded_mask
        return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)

    def get_image_features(self, pixel_values):
        return self.clip.get_image_features(pixel_values)

    def get_text_features(self, input_ids):
        return self.clip.get_text_features(input_ids)


def apply_lora(clip_model, r=16, alpha=32, dropout=0.1):
    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=dropout,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION
    )
    return get_peft_model(clip_model, lora_config)