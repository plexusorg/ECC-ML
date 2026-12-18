"""OpenVINO FP16 exporter, real-data CPU parity verifier, ship-gate enforcer,
bundle builder, and W&B uploader/pruner (`uv run export`).
"""
import os

os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
os.environ.setdefault("RAYON_RS_NUM_CPUS", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import argparse
import hashlib
import json
import shutil
import time
import tomllib
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval as E
from . import inputs as I
from . import model as M
from . import text as T
from . import train as TR
from .backup import sha256
from .core import log, run

COMPILE = {
    "INFERENCE_PRECISION_HINT": "f32",
    "INFERENCE_NUM_THREADS": 6,
    "PERFORMANCE_HINT": "LATENCY",
    "NUM_STREAMS": 1,
}
CPU_TOLERANCE = 2e-2  # FP16 weight storage -> fp32 compute tolerance
MIN_VAL_BAN_IN_TIME = 0.85
MIN_VAL_BAN_ANY = 0.90

JUDGE_CATS = {
    "sexual": "sexual",
    "grooming": "grooming",
    "off_contact": "off-platform contact",
    "evasion": "evasion",
    "context_risk": "context risk",
}
HEADER = "## C<n>: ruling: <ruling>"
FENCE = "~~~~~~"
RULINGS = ("nothing", "hold", "ban", "not ban")


# ---------------------------------------------------------------- judge texts & W&B

def _private(cfg):
    return cfg.path(cfg["bundle"]["private"])


def judge_texts(cfg):
    """Build (question.md, examples.json) from private judge templates and owner rulings."""
    j = _private(cfg) / "judge"
    src = (j / "judge-v1.md").read_text(encoding="utf-8")
    q = src.split("## Question", 1)[1].split("## Answer format", 1)
    question = q[0].split("\n", 1)[1].strip()
    fmt = q[1].split("## For whoever runs", 1)[0].strip()
    p = json.loads((j / "prompt.json").read_text(encoding="utf-8"))
    fixed = {
        "QUESTION": question, "ADDED": p["ADDED"], "SEP_CASES": p["SEP_CASES"],
        "BLOCK_SEP": p["BLOCK_SEP"], "SEP_NEW": p["SEP_NEW"], "SEP_FMT": p["SEP_FMT"],
        "FORMAT": p["COMPARE"] + "\n\n" + fmt,
    }
    md = (j / "question.template.md").read_text(encoding="utf-8")
    md = md.replace("{{FIXED}}", json.dumps(fixed, ensure_ascii=False, indent=1), 1)
    for k in ("QUESTION", "ADDED", "FORMAT"):
        if FENCE in fixed[k] or "{{" in fixed[k]:
            raise SystemExit(f"{k} holds {FENCE} or {{{{, which question.md cannot show")
        md = md.replace("{{" + k + "}}", fixed[k], 1)
    if "{{" in md:
        raise SystemExit(f"{j / 'question.template.md'} has an unknown placeholder")

    rulings = json.loads(cfg.path(cfg["bundle"]["rulings"]).read_text(encoding="utf-8"))["rulings"]
    case_path = cfg.path(cfg["bundle"]["cases"])
    doc = json.loads(case_path.read_text(encoding="utf-8"))
    cases = doc.pop("cases")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids) or set(ids) != set(rulings):
        raise SystemExit(f"{case_path} and {cfg['bundle']['rulings']} do not hold the same cases")
    bad = sorted({r for r in rulings.values() if r not in RULINGS})
    if bad:
        raise SystemExit(f"rulings {bad} are not one of {RULINGS}")
    examples = [{"id": c["id"], "ruling": rulings[c["id"]], "date": c["date"], "text": c["text"]} for c in cases]
    out = {"header": HEADER}
    for k, v in doc.items():
        if k == "header":
            continue
        out[k] = v
        if k == "order":
            out["count"] = len(examples)
        if k == "by_source":
            out["by_ruling"] = dict(Counter(e["ruling"] for e in examples))
    out["examples"] = examples
    return md, json.dumps(out, ensure_ascii=False, indent=1) + "\n"


def verified_manifest(out, version=None):
    """Verify every file in a bundle folder against manifest.json and bundle.json hashes."""
    out = Path(out)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if m.get("version") != (version or out.name) or not m.get("files"):
        raise SystemExit(f"{out}: manifest does not identify this bundle")
    expected = set(m["files"]) | {"manifest.json"}
    actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    if actual != expected:
        raise SystemExit(f"{out}: bundle files differ from manifest: {sorted(actual ^ expected)}")
    b = json.loads((out / "bundle.json").read_text(encoding="utf-8"))
    if set(b.get("graphs", {})) != {"classifier"} or set(b.get("tokenizers", {})) != {"classifier"}:
        raise SystemExit(f"{out}: release requires the classifier graph and tokenizer")
    required = {"bundle.json", "README.md", b["judge"]["question"], b["judge"]["examples"]}
    marks = {}
    for g in b["graphs"].values():
        for kind in ("xml", "bin"):
            required.add(g[kind])
            marks[g[kind]] = g[kind + "_sha256"]
    for tok in b["tokenizers"].values():
        required.add(tok["file"])
        marks[tok["file"]] = tok["sha256"]
    if b["version"] != m["version"] or not required <= set(m["files"]):
        raise SystemExit(f"{out}: bundle metadata differs from manifest")
    if any(m["files"][name]["sha256"] != digest for name, digest in marks.items()):
        raise SystemExit(f"{out}: graph/tokenizer hashes differ from manifest")
    for name, mark in m["files"].items():
        p = out / name
        if not p.resolve().is_relative_to(out.resolve()) or p.stat().st_size != mark["bytes"] or sha256(p) != mark["sha256"]:
            raise SystemExit(f"{p}: bundle bytes differ from manifest")
    return m


def wandb_path(cfg, alias):
    w = cfg["wandb"]
    return f"{w['entity']}/{w['project']}/{w['artifact']}:{alias}"


def wandb_api(cfg):
    cfg.load_env()
    if not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("set WANDB_API_KEY in .env")
    os.environ.setdefault("WANDB_SILENT", "true")
    os.environ.setdefault("WANDB_DIR", str(cfg.work))
    import wandb
    return wandb


def uploaded(cfg, version):
    wandb = wandb_api(cfg)
    try:
        wandb.Api().artifact(wandb_path(cfg, version))
        return True
    except wandb.errors.CommError:
        return False


def upload(cfg, version, out):
    if uploaded(cfg, version):
        log.info("W&B already holds bundle %s (%s)", version, wandb_path(cfg, version))
        return
    m = verified_manifest(out, version)
    files = {**{k: v["bytes"] for k, v in m["files"].items()}, "manifest.json": (Path(out) / "manifest.json").stat().st_size}
    wandb = wandb_api(cfg)
    w = cfg["wandb"]
    log.info("uploading %s (%d files, %.2f GB)", wandb_path(cfg, version), len(files), sum(files.values()) / 1e9)
    run_ = wandb.init(entity=w["entity"], project=w["project"], job_type="bundle", name=f"bundle-{version}", config={"version": version})
    art = wandb.Artifact(w["artifact"], type="classifier-bundle", metadata={"version": version})
    for name in sorted(files):
        art.add_file(str(Path(out) / name), name=name, policy="immutable")
    run_.log_artifact(art, aliases=[version]).wait()
    run_.finish()
    log.info("uploaded %s; run `uv run promote %s` to serve it", wandb_path(cfg, version), version)


def prune_wandb(cfg, keep_aliases=("production",), dry_run=True):
    wandb = wandb_api(cfg)
    api = wandb.Api()
    w = cfg["wandb"]
    col = api.artifact_collection("classifier-bundle", f"{w['entity']}/{w['project']}/{w['artifact']}")
    kept, deleted = [], []
    for art in col.artifacts():
        if any(a in keep_aliases for a in art.aliases):
            kept.append((art.version, art.aliases, art.size))
            continue
        deleted.append((art.version, art.aliases, art.size))
        if not dry_run:
            art.aliases = []
            art.save()
            art.delete()
    log.info("W&B prune (dry_run=%s): kept %d (%.2f GB), %s %d (%.2f GB)",
             dry_run, len(kept), sum(x[2] for x in kept) / 1e9,
             "would delete" if dry_run else "deleted", len(deleted), sum(x[2] for x in deleted) / 1e9)
    return kept, deleted


# ---------------------------------------------------------------- export & parity

def export_fp16(model_dir, out_models, max_tokens, bos_id, eos_id, val_seqs=None, val_df=None,
                recall_thr=None, known_offenders=None):
    """Export classifier to OpenVINO FP16 IR and verify Torch parity on synthetic + real validation inputs."""
    import openvino as ov
    import torch

    out_models = Path(out_models)
    out_models.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)

    m, is_span = M.load_classifier(model_dir)
    m = m.eval()

    class Logits(torch.nn.Module):
        def __init__(self, inner, span_mode):
            super().__init__()
            self.inner = inner
            self.span_mode = span_mode

        def forward(self, input_ids, attention_mask):
            out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
            return out if self.span_mode else out.logits

    w = Logits(m, is_span).eval()
    rng = np.random.default_rng(0)
    ex = torch.from_numpy(np.concatenate([
        [[bos_id]] * 2,
        rng.integers(5, 50000, (2, 10)),
        [[eos_id, eos_id]] * 2,
        rng.integers(5, 50000, (2, 50)),
        [[eos_id]] * 2,
    ], 1).astype(np.int64))
    b_dim = torch.export.Dim("batch", min=1, max=64)
    s_dim = torch.export.Dim("seq", min=2, max=max(512, max_tokens))
    dyn_shapes = {"input_ids": {0: b_dim, 1: s_dim}, "attention_mask": {0: b_dim, 1: s_dim}}
    with torch.no_grad():
        ep = torch.export.export(w, (ex, torch.ones_like(ex)), dynamic_shapes=dyn_shapes)
        g = ov.convert_model(ep)
    for p, n in zip(g.inputs, ["input_ids", "attention_mask"]):
        p.get_tensor().set_names({n})
    g.outputs[0].get_tensor().set_names({"logits"})

    xml_path = out_models / "classifier.xml"
    ov.save_model(g, xml_path, compress_to_fp16=True)
    del g

    cm = ov.Core().compile_model(xml_path, "CPU", COMPILE)
    req = cm.create_infer_request()
    max_diff = 0.0
    lat_ms = {}

    def _check_one(ids_1d):
        nonlocal max_diff
        ids = np.asarray(ids_1d, dtype=np.int64)[None]
        mask = np.ones_like(ids)
        req.infer({"input_ids": ids, "attention_mask": mask})
        ov_out = req.get_output_tensor(0).data.copy()
        with torch.no_grad():
            ref = w(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
        if not np.isfinite(ov_out).all() or not np.isfinite(ref).all():
            raise SystemExit("FP16 parity failed: non-finite logits detected")
        d = float(np.abs(ov_out - ref).max())
        if not np.isfinite(d):
            raise SystemExit("FP16 parity failed: non-finite diff")
        max_diff = max(max_diff, d)
        return ov_out[0], ref[0]

    for seq_len in (16, 64, 128, max_tokens):
        t_len = min(8, seq_len - 5)
        c_len = seq_len - t_len - 4
        ids = np.concatenate([
            [bos_id], rng.integers(5, 50000, t_len), [eos_id, eos_id],
            rng.integers(5, 50000, c_len), [eos_id],
        ])
        _check_one(ids)
        ids_2d = ids.astype(np.int64)[None]
        mask_2d = np.ones_like(ids_2d)
        t0 = time.perf_counter()
        N = 10
        for _ in range(N):
            req.infer({"input_ids": ids_2d, "attention_mask": mask_2d})
        lat_ms[str(seq_len)] = round((time.perf_counter() - t0) / N * 1000, 1)

    # Real validation parity: near-threshold lines + random sample + all known-offender positive lines
    parity_flips = 0
    parity_checked = 0
    if val_seqs is not None and val_df is not None and recall_thr is not None:
        z_gpu = val_df["logit_hold"].to_numpy(np.float64)
        near_idx = np.argsort(np.abs(z_gpu - recall_thr))[:150]
        rand_idx = rng.choice(len(val_seqs), min(150, len(val_seqs)), replace=False)
        ko_lower = {a.lower() for a in (known_offenders or [])}
        acct_arr = val_df["account"].fillna("").str.lower().to_numpy()
        ko_idx = np.flatnonzero(np.isin(acct_arr, list(ko_lower)) & ((val_df["hold"].to_numpy() == 1) | (val_df["ban"].to_numpy() == 1)))
        check_idx = sorted(set(near_idx.tolist()) | set(rand_idx.tolist()) | set(ko_idx.tolist()))
        ov_hold_map = {}
        for idx in check_idx:
            ov_out, ref = _check_one(val_seqs[idx])
            ov_hold_map[idx] = float(ov_out[I.HOLD])
            if (ov_out[I.HOLD] >= recall_thr) != (ref[I.HOLD] >= recall_thr):
                if abs(float(ref[I.HOLD]) - recall_thr) > CPU_TOLERANCE:
                    raise SystemExit(
                        f"decision flip outside tolerance at val row {idx}: ref={ref[I.HOLD]:.4f}, ov={ov_out[I.HOLD]:.4f}, thr={recall_thr:.4f}"
                    )
                parity_flips += 1
            parity_checked += 1
        # Verify every known-offender session is caught in time on the actual CPU OpenVINO graph!
        if known_offenders:
            ov_full = np.full(len(val_df), -1e9, dtype=np.float64)
            for idx, val in ov_hold_map.items():
                ov_full[idx] = val
            ko_cpu = E.eval_known_offenders(val_df, ov_full, recall_thr, known_offenders)
            if not ko_cpu["passed"]:
                raise SystemExit(f"CPU OpenVINO known-offender gate FAILED: {ko_cpu}")

    bin_bytes = (out_models / "classifier.bin").stat().st_size
    log.info("exported FP16 IR: %.1f MB, max|OV-Torch|=%.2e (checked %d real val rows, %d within-tol flips), CPU latency=%s",
             bin_bytes / 1e6, max_diff, parity_checked, parity_flips, json.dumps(lat_ms))
    if not np.isfinite(max_diff) or max_diff > CPU_TOLERANCE:
        raise SystemExit(f"FP16 parity failed: max_diff={max_diff} > {CPU_TOLERANCE}")
    return {
        "openvino": ov.__version__,
        "bin_bytes": bin_bytes,
        "max_abs_diff": max_diff,
        "parity_checked": parity_checked,
        "parity_within_tol_flips": parity_flips,
        "latency_ms": lat_ms,
    }


def rules_dict(cfg):
    """Exact bundle.json rules section (mirrored in ECC-Server RulesSHA256)."""
    _, canonical = I.links(cfg)
    priv = tomllib.loads((_private(cfg) / "bundle.toml").read_text(encoding="utf-8"))
    return {
        "channels": list(I.CHANNELS),
        "text": {
            "rule": "v4_text_v1",
            "limits": {"book": I.LIMITS["book"], "nick": I.LIMITS["nick"], "default": I.LIMIT},
            "url": {"over": I.URL_OVER, "keep": I.URL_KEEP, "mark": I.URL_CUT},
            "fold_seconds": 60,
            "discord_name_limit": I.NAME_LIMIT,
            "cut_mark": I.CUT,
            "ip_mark": I.IP,
            "whitespace": I.whitespace(),
            "patterns": {
                "section": I.SECTION.pattern,
                "codes": I.CODES.pattern,
                "url": I.URL.pattern,
                "ipv4": I.IPV4.pattern,
                "ipv6": I.IPV6.pattern,
                "not_secure": I.NOT_SECURE.pattern,
                "icons": I.ICONS.pattern,
                "discord_tags": I.TAGS.pattern,
            },
            "shown": "v4_shown_v1",
            "discord_name": "v4_discord_name_v1",
            "names": "v4_names_v1",
            "repeat": "v4_repeat_v1",
        },
        "links": {
            "canonical": canonical,
            "pattern": I.LINK.pattern,
            "rule": "v4_links_v1",
        },
        "coverage": {"rule": I.COVERAGE_RULE},
        "model_text": {"rule": T.RULE},
        "context": {
            "lines": I.CTX_LINES,
            "seconds": I.CTX_SECONDS,
            "recent_lines": I.RECENT_LINES,
            "recent_seconds": I.RECENT_SECONDS,
            "recent_chars": I.RECENT_CHARS,
            "public_channels": sorted(I.PUBLIC),
            "placed_channels": sorted(I.PLACED),
            "private_channel": I.PRIVATE,
            "rule": I.CONTEXT_RULE,
        },
        "judge_priv": priv["judge"],
    }


def compute_rules_hash(bundle_obj):
    """Exact mirror of ECC-Server model.RulesHash."""
    rules_of = [
        "context.rule", "context.recent_lines", "context.recent_seconds", "context.recent_chars",
        "classifier.roles", "classifier.line_string", "classifier.input_ids", "channels",
        "text.rule", "text.whitespace", "text.patterns.section", "text.patterns.codes", "text.patterns.url",
        "text.patterns.ipv4", "text.patterns.ipv6", "text.patterns.not_secure", "text.patterns.icons",
        "text.patterns.discord_tags", "text.shown", "text.discord_name", "text.names", "text.repeat", "links.pattern",
        "links.rule", "coverage.rule", "model_text.rule",
    ]

    def rule_text(v):
        if isinstance(v, str):
            return v
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
        if isinstance(v, list):
            return " ".join(rule_text(e) for e in v)
        raise ValueError(f"unsupported rule value: {type(v)}")

    vals = []
    for p in rules_of:
        cur = bundle_obj
        for k in p.split("."):
            cur = cur[k]
        vals.append(rule_text(cur))
    digest = hashlib.sha256("\x00".join(vals).encode("utf-8")).hexdigest()
    return {"of": rules_of, "sha256": digest, "how": "sha256 of UTF-8 values at rules.of joined by U+0000"}


def _rebuild_val_sequences(cfg, tok_path, max_tokens, bos_id, eos_id):
    allow, canon = I.links(cfg)
    builder = I.ClassifierInputs(tok_path, bos_id=bos_id, eos_id=eos_id)
    df = pd.read_parquet(cfg.data / "v5" / "tables" / "tf-v5.parquet")
    df["text"] = [I.model_text(t, allow, canon) if isinstance(t, str) else "" for t in df.text]
    ctx, routes = I.contexts_with_coverage(df, builder.tok, max_tokens, bos_id=bos_id, eos_id=eos_id)
    val_rows = np.flatnonzero(df["labeled"].to_numpy(bool) & (routes == "scored") & (df["split"].to_numpy() == "val"))
    return builder.build(I.render(df, ctx, val_rows), max_tokens)


def build_bundle(cfg, run_dir, threshold_name="1.5pct", upload_flag=False, allow_below_gate=False):
    run_dir = Path(run_dir)
    eval_sum = json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))
    best_dir = run_dir / "best"
    max_tokens = int(eval_sum["tokens"])
    bos_id = int(eval_sum["special"]["bos"])
    eos_id = int(eval_sum["special"]["eos"])

    # Verify preprocessing provenance matches current rules (prevents exporting stale checkpoints!)
    expected_prov = TR.current_rules_provenance(max_tokens, eval_sum["special"])
    actual_prov = eval_sum.get("rules_provenance")
    if actual_prov != expected_prov:
        raise SystemExit(f"PROVENANCE MISMATCH: run was trained with {actual_prov}, current code expects {expected_prov}")

    val_sc = pd.read_parquet(run_dir / "val_scores.parquet")
    vh = val_sc["logit_hold"].to_numpy(np.float64)
    raw_cuts = {
        "0.5pct": E.kth_cut(vh, 0.005),
        "0.75pct": E.kth_cut(vh, 0.0075),
        "1pct": E.kth_cut(vh, 0.01),
        "1.5pct": E.kth_cut(vh, 0.015),
        "2pct": E.kth_cut(vh, 0.02),
    }
    if threshold_name not in raw_cuts:
        raise SystemExit(f"unknown threshold {threshold_name!r}; expected one of {sorted(raw_cuts)}")

    hold_cuts = {k: float(v) - CPU_TOLERANCE for k, v in raw_cuts.items()}
    hold_cuts["recall"] = hold_cuts[threshold_name]
    served_thr = hold_cuts["recall"]

    # Ship gates evaluated directly on unrounded validation scores
    known_off = cfg.raw.get("eval", {}).get("known_offenders", [])
    val_eval = E.eval_split(val_sc, vh, {"recall": served_thr}, name="val")["cuts"]["recall"]
    ko_eval = E.eval_known_offenders(val_sc, vh, served_thr, known_off)
    any_num, any_den = (int(x) for x in val_eval["ban_sessions_any"].split("/"))
    ban_any_rate = any_num / max(1, any_den)
    log.info(
        "Ship gate @ %s (thr=%.4f): KO in-time=%s, Val ban in-time=%s (%.1f%%), ban any=%s (%.1f%%), Val held=%.2f%%",
        threshold_name, served_thr, ko_eval["passed"], val_eval["ban_sessions_in_time"],
        val_eval["ban_sessions_in_time_rate"] * 100, val_eval["ban_sessions_any"], ban_any_rate * 100, val_eval["held_pct"],
    )
    if not ko_eval["passed"]:
        raise SystemExit(f"SHIP GATE FAILED: known offenders missed in time: {ko_eval}")
    if (val_eval["ban_sessions_in_time_rate"] < MIN_VAL_BAN_IN_TIME or ban_any_rate < MIN_VAL_BAN_ANY) and not allow_below_gate:
        raise SystemExit(
            f"SHIP GATE FAILED: Val ban sessions in-time={val_eval['ban_sessions_in_time']} "
            f"(min {MIN_VAL_BAN_IN_TIME:.0%}), any={val_eval['ban_sessions_any']} (min {MIN_VAL_BAN_ANY:.0%})"
        )

    # Calibrate category hint thresholds cleanly at top-1% of validation logits (no 0.0 clamp!)
    cat_cuts = {k: float(E.kth_cut(val_sc[f"logit_{k}"].to_numpy(np.float64), 0.01)) for k in I.CATEGORIES}

    val_seqs = _rebuild_val_sequences(cfg, best_dir / "tokenizer.json", max_tokens, bos_id, eos_id)
    if len(val_seqs) != len(val_sc):
        raise SystemExit(f"val_scores length ({len(val_sc)}) differs from current validation table ({len(val_seqs)})")

    export_slot = cfg.work / "export" / run_dir.name
    models_dir = export_slot / "models"
    ov_info = export_fp16(
        best_dir, models_dir, max_tokens, bos_id, eos_id,
        val_seqs=val_seqs, val_df=val_sc, recall_thr=served_thr, known_offenders=known_off,
    )

    question_md, examples_json = judge_texts(cfg)
    rinfo = rules_dict(cfg)
    judge_render = dict(rinfo["judge_priv"]["render"])
    judge_render["categories"] = JUDGE_CATS

    sources = {
        "models/classifier.xml": models_dir / "classifier.xml",
        "models/classifier.bin": models_dir / "classifier.bin",
        "models/classifier_tokenizer.json": best_dir / "tokenizer.json",
    }
    hashes = {k: sha256(p) for k, p in sources.items()}

    content = {
        "graphs": {
            "classifier": {
                "xml": "models/classifier.xml",
                "bin": "models/classifier.bin",
                "xml_sha256": hashes["models/classifier.xml"],
                "bin_sha256": hashes["models/classifier.bin"],
                "inputs": [{"name": "input_ids"}, {"name": "attention_mask"}],
                "outputs": [{"name": "logits"}],
            }
        },
        "tokenizers": {
            "classifier": {
                "file": "models/classifier_tokenizer.json",
                "sha256": hashes["models/classifier_tokenizer.json"],
            }
        },
        "special_tokens": {"bos": bos_id, "eos": eos_id},
        "outputs": list(I.OUTS),
        "categories": list(I.CATEGORIES),
        "openvino": {"version": ov_info["openvino"], "device": "CPU", "compile": COMPILE, "batch": 1},
        "channels": rinfo["channels"],
        "text": rinfo["text"],
        "links": rinfo["links"],
        "coverage": rinfo["coverage"],
        "model_text": rinfo["model_text"],
        "context": rinfo["context"],
        "classifier": {
            "max_tokens": max_tokens,
            "roles": I.ROLES_RULE,
            "line_string": I.LINE_STRING_RULE,
            "input_ids": I.INPUT_IDS_RULE,
        },
        "thresholds": {
            "default": "recall",
            "hold": hold_cuts,
            "categories": cat_cuts,
        },
        "judge": {
            "question": "judge/question.md",
            "examples": "judge/examples.json",
            "checkpoints": rinfo["judge_priv"]["checkpoints"],
            "render": judge_render,
        },
    }
    content["rules"] = compute_rules_hash(content)

    h = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode())
    h.update(hashlib.sha256(question_md.encode()).digest())
    h.update(hashlib.sha256(examples_json.encode()).digest())
    version = f"ecc-{h.hexdigest()[:12]}"

    out = cfg.work / "bundles" / version
    if out.exists():
        shutil.rmtree(out)
    tmp = out.with_name(f"{version}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    (tmp / "models").mkdir(parents=True)
    (tmp / "judge").mkdir(parents=True)
    for rel, src in sources.items():
        shutil.copy2(src, tmp / rel)
    bundle_obj = {"version": version, **content}
    (tmp / "bundle.json").write_text(json.dumps(bundle_obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (tmp / "judge" / "question.md").write_text(question_md, encoding="utf-8", newline="\n")
    (tmp / "judge" / "examples.json").write_text(examples_json, encoding="utf-8", newline="\n")
    readme = f"# ECC-ML Bundle {version}\n\n- Backbone: {eval_sum['base']}\n- FP16 IR size: {ov_info['bin_bytes'] / 1e6:.1f} MB\n- Rules SHA256: `{content['rules']['sha256']}`\n"
    (tmp / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    files = {}
    for p in sorted(tmp.rglob("*")):
        if p.is_file():
            rel = p.relative_to(tmp).as_posix()
            files[rel] = {"sha256": hashes.get(rel) or sha256(p), "bytes": p.stat().st_size}
    (tmp / "manifest.json").write_text(json.dumps({"version": version, "files": files}, indent=1) + "\n", encoding="utf-8")
    verified_manifest(tmp, version)
    os.replace(tmp, out)
    tot_mb = sum(v["bytes"] for v in files.values()) / 1e6
    log.info("built verified bundle %s at %s (%.1f MB, rules.sha256=%s)", version, out, tot_mb, content["rules"]["sha256"])

    if upload_flag:
        upload(cfg, version, out)
    return version, out, content["rules"]["sha256"]


def main():
    p = argparse.ArgumentParser(description="Export classifier to FP16 OpenVINO and build verified bundle")
    p.add_argument("run_dir", nargs="?", help="Trained run directory (under <work>/train/<name>)")
    p.add_argument("--threshold", default="2pct", help="Validation cut name for recall default")
    p.add_argument("--upload", action="store_true", help="Upload verified bundle to W&B")
    p.add_argument("--allow-below-gate", action="store_true", help="Allow export below 90%% Val ban-in-time gate (dev only)")
    p.add_argument("--prune-wandb", action="store_true", help="Prune stale W&B bundles not carrying 'production'")
    p.add_argument("--dry-run", action="store_true", help="Dry-run W&B prune")

    def _body(cfg, args):
        if args.prune_wandb:
            prune_wandb(cfg, dry_run=args.dry_run)
        if args.run_dir:
            build_bundle(cfg, args.run_dir, args.threshold, args.upload, allow_below_gate=args.allow_below_gate)

    run("export", _body, p)


if __name__ == "__main__":
    main()
