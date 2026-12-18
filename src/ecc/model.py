"""Target-span sequence classifier and GPU memory helper (OpenVINO FP16 compatible).

Uses the exact `(input_ids, attention_mask) -> logits [B, 6]` graph signature so
ECC-Server needs zero graph-interface changes.

Architecture over E5 / XLM-RoBERTa encoder hidden states `H [B, L, D]`:
- `target_mean`: mean-pooled contextualized embeddings strictly over the target span
  (tokens strictly after BOS index 0 and before the first structural EOS token `eos_id`).
- `cls`: token-0 (`<s>`) hidden state, attending across target, `[t recent]`, and context.
- Head input: `concat([target_mean, cls])` -> LayerNorm -> MLP -> logits.

Because `ClassifierInputs` strips any literal BOS/EOS token IDs from user text, the
first `eos_id` is mathematically guaranteed to be the structural end of the target span.
"""
import json
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel


class SpanClassifier(nn.Module):
    def __init__(self, encoder, num_labels=6, eos_id=2, dropout=0.15):
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        self.num_labels = int(num_labels)
        self.eos_id = int(eos_id)
        self.dropout = float(dropout)
        d = int(encoder.config.hidden_size)
        self.norm = nn.LayerNorm(d * 2)
        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(d, self.num_labels),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # [B, L, D]
        is_eos = (input_ids == self.eos_id).to(torch.int64)
        before_first_eos = torch.cumsum(is_eos, dim=1) == 0
        pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        valid = attention_mask > 0
        target_mask = before_first_eos & (pos > 0) & valid

        t_w = target_mask.to(h.dtype).unsqueeze(-1)
        t_denom = t_w.sum(dim=1).clamp(min=1.0)
        target_mean = (h * t_w).sum(dim=1) / t_denom

        cls = h[:, 0, :]
        feat = torch.cat([target_mean, cls], dim=-1)
        return self.head(self.norm(feat))

    def save_pretrained(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out_dir)
        torch.save(
            {"norm": self.norm.state_dict(), "head": self.head.state_dict()},
            out_dir / "head.pt",
        )
        meta = {
            "arch": "ecc_span_2d_v1",
            "num_labels": self.num_labels,
            "eos_id": self.eos_id,
            "dropout": self.dropout,
            "hidden_size": int(self.config.hidden_size),
        }
        (out_dir / "arch.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_base(cls, base_dir, num_labels=6, eos_id=2, dropout=0.15):
        enc = AutoModel.from_pretrained(
            base_dir,
            dtype=torch.float32,
            attn_implementation="sdpa",
            add_pooling_layer=False,
        )
        return cls(enc, num_labels=num_labels, eos_id=eos_id, dropout=dropout)

    @classmethod
    def load_pretrained(cls, ckpt_dir):
        ckpt_dir = Path(ckpt_dir)
        meta = json.loads((ckpt_dir / "arch.json").read_text(encoding="utf-8"))
        enc = AutoModel.from_pretrained(
            ckpt_dir,
            dtype=torch.float32,
            attn_implementation="sdpa",
            add_pooling_layer=False,
        )
        model = cls(
            enc,
            num_labels=meta["num_labels"],
            eos_id=meta["eos_id"],
            dropout=meta.get("dropout", 0.15),
        )
        head_sd = torch.load(ckpt_dir / "head.pt", map_location="cpu", weights_only=True)
        model.norm.load_state_dict(head_sd["norm"])
        model.head.load_state_dict(head_sd["head"])
        return model


def load_classifier(ckpt_dir):
    """Load SpanClassifier (if arch.json exists) or HuggingFace AutoModelForSequenceClassification."""
    ckpt_dir = Path(ckpt_dir)
    if (ckpt_dir / "arch.json").exists():
        return SpanClassifier.load_pretrained(ckpt_dir), True
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, dtype=torch.float32, attn_implementation="sdpa"
    ), False


def gpu_free_mib():
    """(free MiB, total MiB) from nvidia-smi, or None."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()[0]
        return tuple(int(x) for x in out.split(","))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def limit_gpu_memory(log, reserve_mib=2048):
    """Cap CUDA memory fraction so the desktop stays responsive."""
    free_total = gpu_free_mib()
    if free_total is None:
        return
    free, total = free_total
    cap = max(0.1, min(0.95, (free - reserve_mib) / total))
    torch.cuda.set_per_process_memory_fraction(cap)
    log.info("GPU memory cap: %.0f%% (%d MiB free / %d MiB total)", cap * 100, free, total)
