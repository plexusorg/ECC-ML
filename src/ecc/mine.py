"""Mine context-bleed hard negatives from the training split (`uv run mine-bleed`).

Scores every labeled training negative twice with a trained checkpoint:
  - `z_full`: with its real preceding chat context + recent speaker history
  - `z_tgt`:  target-only (no context, no recent history)

Lines where `z_full >= min_full` and `z_tgt < max_tgt` are innocent messages whose score
spiked only because of surrounding context ("context bleed"). Saving them to
`[train] bleed_negatives` lets `uv run train` always include them as hard negatives so
downstream runs suppress false positives caused by bystander/neighbor context.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from . import inputs as I
from . import model as M
from . import train as TR
from .core import log, run, write_parquet


def mine_bleed(cfg, args):
    import torch

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    sum_path = run_dir / "eval_summary.json"
    best_dir = run_dir / "best"
    if not sum_path.exists() or not best_dir.is_dir():
        raise SystemExit(f"{run_dir} must contain eval_summary.json and best/")

    ev = json.loads(sum_path.read_text(encoding="utf-8"))
    max_tokens = int(ev["tokens"])
    special = ev["special"]
    bos_id, pad_id, eos_id = int(special["bos"]), int(special["pad"]), int(special["eos"])
    expected_prov = TR.current_rules_provenance(max_tokens, special)
    if ev.get("rules_provenance") != expected_prov:
        raise SystemExit(f"{run_dir} rules_provenance differs from current code: {ev.get('rules_provenance')}")

    allow, canon = I.links(cfg)
    tok_path = best_dir / "tokenizer.json"
    builder = I.ClassifierInputs(tok_path, bos_id=bos_id, eos_id=eos_id)

    df = pd.read_parquet(cfg.path(cfg["dataset"]["table"]))
    orig_text = df["text"].copy()

    # Apply train verification if present so rescued positives are excluded from negatives
    verify_path = cfg.path(cfg["train"]["verify"]) if cfg.raw.get("train", {}).get("verify") else None
    if verify_path and verify_path.exists():
        vdf = pd.read_parquet(verify_path)
        pos_keys = set(zip(
            vdf.loc[vdf["verdict"].isin(["ban", "hold", "unsure"]), "batch"],
            vdf.loc[vdf["verdict"].isin(["ban", "hold", "unsure"]), "transcript"],
            vdf.loc[vdf["verdict"].isin(["ban", "hold", "unsure"]), "id"],
        ))
        if pos_keys:
            hold_arr = df["hold"].to_numpy(np.int8).copy()
            is_tr = (df["split"] == "train").to_numpy()
            for i, (b, tr, lid, ok_tr) in enumerate(zip(df.batch, df.transcript, df.id, is_tr)):
                if ok_tr and (b, tr, lid) in pos_keys:
                    hold_arr[i] = 1
            df["hold"] = hold_arr

    df["text"] = [I.model_text(t, allow, canon) if isinstance(t, str) else "" for t in df.text]
    ctx, routes = I.contexts_with_coverage(df, builder.tok, max_tokens, bos_id=bos_id, eos_id=eos_id)
    df["coverage"] = routes

    neg_rows = np.flatnonzero(
        df["labeled"].to_numpy(bool)
        & (df["coverage"].to_numpy() == "scored")
        & (df["split"].to_numpy() == "train")
        & (df["hold"].to_numpy(np.int8) == 0)
    )
    if args.limit and len(neg_rows) > args.limit:
        neg_rows = neg_rows[:args.limit]
    log.info("mining context-bleed negatives across %s train negatives using %s", f"{len(neg_rows):,}", run_dir)

    rendered_full = I.render(df, ctx, neg_rows)
    rendered_tgt = [([], None, t_full) for _cs, _rec, t_full in rendered_full]
    X_full = builder.build(rendered_full, max_tokens)
    X_tgt = builder.build(rendered_tgt, max_tokens)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        M.limit_gpu_memory(log)
    model, _ = M.load_classifier(best_dir)
    model = model.to(device).eval()

    z_full = TR.score_model(model, X_full, device, pad_id, fp32_mode=True)[:, I.HOLD]
    z_tgt = TR.score_model(model, X_tgt, device, pad_id, fp32_mode=True)[:, I.HOLD]

    keep = np.flatnonzero((z_full >= args.min_full) & (z_tgt < args.max_tgt))
    rows = []
    for k in keep:
        idx = int(neg_rows[k])
        cs, rec, _t = rendered_full[k]
        rows.append({
            "batch": str(df.batch.iat[idx]),
            "transcript": str(df.transcript.iat[idx]),
            "id": str(df.id.iat[idx]),
            "account": str(df.account.iat[idx]),
            "channel": str(df.channel.iat[idx]),
            "orig_text": str(orig_text.iat[idx]),
            "text": str(df.text.iat[idx]),
            "part": str(df.part.iat[idx]),
            "tf_idx": idx,
            "z_full": float(z_full[k]),
            "z_tgt": float(z_tgt[k]),
            "has_recent": rec is not None,
            "ctx_preview": "\n".join(cs[-5:]),
            "recent_str": rec or "",
        })

    out_path = Path(args.out) if args.out else cfg.path(cfg["train"]["bleed_negatives"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows, columns=[
        "batch", "transcript", "id", "account", "channel", "orig_text", "text", "part",
        "tf_idx", "z_full", "z_tgt", "has_recent", "ctx_preview", "recent_str",
    ])
    write_parquet(pa.Table.from_pandas(out_df, preserve_index=False), out_path)
    log.info("wrote %d context-bleed negatives (z_full >= %.2f, z_tgt < %.2f) to %s in %.1fs",
             len(out_df), args.min_full, args.max_tgt, out_path, time.perf_counter() - t0)


def main():
    p = argparse.ArgumentParser(description="Mine context-bleed hard negatives from the training split")
    p.add_argument("run_dir", help="Trained run directory under <work>/train/")
    p.add_argument("--out", default="", help="Output parquet path (default: [train] bleed_negatives)")
    p.add_argument("--min-full", type=float, default=0.5, help="Minimum full-context hold logit")
    p.add_argument("--max-tgt", type=float, default=-1.0, help="Maximum target-only hold logit")
    p.add_argument("--limit", type=int, default=0, help="Limit number of train negatives scored (for smoke checks)")
    run("mine-bleed", mine_bleed, p)


if __name__ == "__main__":
    main()
