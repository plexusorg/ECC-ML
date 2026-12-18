"""Weight-averaging ("model soup") command (`uv run merge`): average the parameters of two or
more compatible checkpoints into a single model, evaluate it on Val/Test/Red-Team/Known Offenders,
and record full ingredient provenance in `eval_summary.json`.

Usage:
    uv run merge --name e5-clean-soup <work>/train/e5-clean-real <work>/train/e5-clean-policy1x
    uv run merge --name custom-mix RUN_A RUN_B --weights 0.6 0.4
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from . import model as M
from . import train as TR
from .core import log, run, write_text


def _sha256_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _average_state_dicts(models, weights):
    """Return weighted average of model state_dicts accumulated in float64."""
    import torch

    sds = [m.state_dict() for m in models]
    keys = list(sds[0].keys())
    for i, sd in enumerate(sds[1:], 1):
        if list(sd.keys()) != keys:
            raise SystemExit(f"ingredient {i} state_dict keys do not match ingredient 0")
    out = {}
    for k in keys:
        t0 = sds[0][k]
        for i, sd in enumerate(sds[1:], 1):
            if sd[k].shape != t0.shape:
                raise SystemExit(f"ingredient {i} tensor {k!r} shape {tuple(sd[k].shape)} != {tuple(t0.shape)}")
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float64)
            for sd, w in zip(sds, weights):
                acc.add_(sd[k].to(torch.float64), alpha=w)
            out[k] = acc.to(t0.dtype)
        else:
            out[k] = t0.clone()
    return out


def merge_runs(cfg, args):
    t_all = time.perf_counter()
    run_dirs = [Path(r) for r in args.runs]
    if len(run_dirs) < 2:
        raise SystemExit("merge requires at least 2 run directories")

    if args.weights:
        if len(args.weights) != len(run_dirs):
            raise SystemExit(f"--weights count ({len(args.weights)}) must match run count ({len(run_dirs)})")
        if any(w <= 0 for w in args.weights):
            raise SystemExit("--weights must all be positive")
        w_sum = sum(args.weights)
        weights = [float(w) / w_sum for w in args.weights]
    else:
        weights = [1.0 / len(run_dirs)] * len(run_dirs)

    out_root = cfg.work / "train"
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = TR._safe_run_dir(out_root, args.name)
    if out_dir.exists() and not args.force:
        raise SystemExit(f"{out_dir} exists; use --force to overwrite")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    summaries = []
    for rd in run_dirs:
        sum_path = rd / "eval_summary.json"
        best_dir = rd / "best"
        if not sum_path.exists() or not best_dir.is_dir():
            raise SystemExit(f"run directory {rd} must contain eval_summary.json and best/")
        summaries.append(json.loads(sum_path.read_text(encoding="utf-8")))

    ref = summaries[0]
    max_tokens = int(ref["tokens"])
    special = ref["special"]
    expected_prov = TR.current_rules_provenance(max_tokens, special)
    ref_tok_hash = _sha256_bytes(run_dirs[0] / "best" / "tokenizer.json")
    ref_arch_path = run_dirs[0] / "best" / "arch.json"
    ref_arch = json.loads(ref_arch_path.read_text(encoding="utf-8")) if ref_arch_path.exists() else None

    for rd, s in zip(run_dirs, summaries):
        if int(s["tokens"]) != max_tokens or s["special"] != special:
            raise SystemExit(f"{rd} tokens/special do not match {run_dirs[0]}")
        if s.get("rules_provenance") != expected_prov:
            raise SystemExit(f"{rd} rules_provenance does not match current code: {s.get('rules_provenance')}")
        if _sha256_bytes(rd / "best" / "tokenizer.json") != ref_tok_hash:
            raise SystemExit(f"{rd} tokenizer.json differs from {run_dirs[0]}")
        arch_path = rd / "best" / "arch.json"
        arch = json.loads(arch_path.read_text(encoding="utf-8")) if arch_path.exists() else None
        if arch != ref_arch:
            raise SystemExit(f"{rd} arch.json ({arch}) differs from {run_dirs[0]} ({ref_arch})")

    log.info("merging %d runs into %s: %s", len(run_dirs), out_dir,
             ", ".join(f"{w:.3f}*{rd.name}" for rd, w in zip(run_dirs, weights)))

    models = []
    for rd in run_dirs:
        m, _is_span = M.load_classifier(rd / "best")
        models.append(m.cpu().eval())

    merged_sd = _average_state_dicts(models, weights)
    merged = models[0]
    merged.load_state_dict(merged_sd)
    del models[1:]

    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best"
    merged.save_pretrained(best_dir)
    shutil.copy2(run_dirs[0] / "best" / "tokenizer.json", best_dir / "tokenizer.json")
    del merged

    val_res, test_res, rt_by_cut, ko_by_cut, eval_counts = TR.evaluate_checkpoint(
        cfg, best_dir, max_tokens, special, out_dir
    )

    recipe = "merge(" + " + ".join(f"{w:.2f}*{s.get('name', rd.name)}" for rd, s, w in zip(run_dirs, summaries, weights)) + ")"
    ingredients = []
    for rd, s, w in zip(run_dirs, summaries, weights):
        ingredients.append({
            "name": s.get("name", rd.name),
            "run_dir": str(rd),
            "weight": round(w, 6),
            "base": s.get("base", ""),
            "best_epoch": s.get("best_epoch"),
            "counts": s.get("counts"),
            "hyperparams": s.get("hyperparams"),
        })

    summary = {
        "name": args.name,
        "base": ref.get("base", ""),
        "tokens": max_tokens,
        "best_epoch": recipe,
        "total_min": round((time.perf_counter() - t_all) / 60, 2),
        "special": special,
        "rules_provenance": expected_prov,
        "counts": eval_counts,
        "merge": {"weights": [round(w, 6) for w in weights], "ingredients": ingredients},
        "val": val_res,
        "test": test_res,
        "redteam": rt_by_cut,
        "known_offenders": ko_by_cut,
    }
    write_text(out_dir / "eval_summary.json", json.dumps(summary, indent=2) + "\n")
    log.info(
        "DONE %s (%s, %.1f min). Val PR-AUC=%.4f, Test PR-AUC=%.4f, Test@1.5%% held=%.2f%% rec=%.3f banInTime=%s, RT@1.5%% atk=%s ben=%s",
        args.name, recipe, summary["total_min"], val_res["pr_auc_hold"], test_res["pr_auc_hold"],
        test_res["cuts"]["1.5pct"]["held_pct"], test_res["cuts"]["1.5pct"]["recall_hold"],
        test_res["cuts"]["1.5pct"]["ban_sessions_in_time"],
        rt_by_cut["1.5pct"]["attack_caught"], rt_by_cut["1.5pct"]["benign_passed"],
    )


def main():
    p = argparse.ArgumentParser(description="Average weights of two or more compatible runs (model soup)")
    p.add_argument("runs", nargs="+", help="Run directories under <work>/train/ to merge (at least 2)")
    p.add_argument("--name", required=True, help="Name of merged run under <work>/train/")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Positive weights (normalized; default: uniform)")
    p.add_argument("--force", action="store_true", help="Overwrite existing output run directory")
    run("merge", merge_runs, p)


if __name__ == "__main__":
    main()
