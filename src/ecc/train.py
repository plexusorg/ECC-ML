"""Chat-safety classifier trainer (`uv run train`): weighted multi-task BCE with paired
adversarial augmentation, Val-only checkpoint selection, and full provenance recording.

Outputs (6 sigmoid logits):
  0: sexual
  1: grooming
  2: off_contact
  3: evasion
  4: context_risk
  5: hold  (primary decision output; receives 50% of total task weight)
"""
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import argparse
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import augment as A
from . import eval as E
from . import inputs as I
from . import model as M
from . import text as T
from .core import log, run, write_text

TASK_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 5.0], dtype=np.float32)
POS_WEIGHTS = np.array([3.5, 5.5, 3.5, 3.0, 2.5, 3.5], dtype=np.float32)

_INNOCENT_REPLIES = [
    "no", "wtf", "ew", "stop", "lol", "ok?", "what", "who are you", "bruh",
    "reported", "admins check this guy", "blocked", "nah", "weirdo", "gross",
    "yes", "ok", "hi",
]
_SPK_PREFIX_RE = re.compile(r"^((?:\[[^\]]+\] )?)s(\d+): ")


def current_rules_provenance(max_tokens, special):
    return {
        "model_text_rule": T.RULE,
        "context_rule": I.CONTEXT_RULE,
        "coverage_rule": I.COVERAGE_RULE,
        "roles_rule": I.ROLES_RULE,
        "line_string_rule": I.LINE_STRING_RULE,
        "input_ids_rule": I.INPUT_IDS_RULE,
        "ctx_lines": I.CTX_LINES,
        "ctx_seconds": I.CTX_SECONDS,
        "recent_lines": I.RECENT_LINES,
        "recent_seconds": I.RECENT_SECONDS,
        "recent_chars": I.RECENT_CHARS,
        "max_tokens": int(max_tokens),
        "special": {k: int(v) for k, v in special.items()},
    }


def _safe_run_dir(root, name):
    if not name or "/" in name or "\\" in name or name in (".", "..") or Path(name).name != name:
        raise SystemExit(f"invalid --name {name!r}: must be a single directory name")
    root_res = root.resolve()
    out = (root / name).resolve()
    if out.parent != root_res:
        raise SystemExit(f"invalid --name {name!r}: escapes {root_res}")
    return out


def special_token_ids(model_dir):
    tok = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))
    by_txt = {a["content"]: int(a["id"]) for a in tok.get("added_tokens", [])}
    bos = by_txt.get("<s>", by_txt.get("[CLS]", 0))
    pad = by_txt.get("<pad>", by_txt.get("[PAD]", 1))
    eos = by_txt.get("</s>", by_txt.get("[SEP]", 2))
    return bos, pad, eos


def pad_batch(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = np.full((len(seqs), n), pad_id, np.int64)
    mask = np.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    return ids, mask


def score_model(model, seqs, device, pad_id, tokens_per_batch=32768, fp32_mode=True):
    import torch
    if fp32_mode:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    model.eval()
    z = np.zeros((len(seqs), len(I.OUTS)), np.float32)
    order = np.argsort([len(x) for x in seqs], kind="stable")
    with torch.inference_mode():
        i = 0
        while i < len(order):
            max_len = max(1, len(seqs[order[min(len(order) - 1, i + 255)]]))
            n = max(1, min(256, tokens_per_batch // max_len))
            idx = order[i:i + n]
            ids, mask = pad_batch([seqs[k] for k in idx], pad_id)
            t_ids = torch.from_numpy(ids).to(device)
            t_mask = torch.from_numpy(mask).to(device)
            out = model(input_ids=t_ids, attention_mask=t_mask)
            lg = out.logits if hasattr(out, "logits") else out
            z[idx] = lg.float().cpu().numpy()
            i += n
    return z


def make_batches(lengths, batch_size, rng):
    idx = rng.permutation(len(lengths))
    out = []
    for c in range(0, len(idx), batch_size * 64):
        chunk = sorted(idx[c:c + batch_size * 64], key=lambda i: lengths[i])
        out += [chunk[k:k + batch_size] for k in range(0, len(chunk), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


def _remap_padding_roles(pad_lines, base_lines):
    """Shift speaker IDs in padding lines so they never collide with speakers in `base_lines`."""
    used = {int(m.group(2)) for ln in base_lines if (m := _SPK_PREFIX_RE.match(ln))}
    base_max = max(used, default=0)
    mapping = {}
    out = []
    for ln in pad_lines:
        m = _SPK_PREFIX_RE.match(ln)
        if m:
            old_n = int(m.group(2))
            if old_n not in mapping:
                base_max += 1
                mapping[old_n] = base_max
            out.append(f"{m.group(1)}s{mapping[old_n]}: {ln[m.end():]}")
        else:
            out.append(ln)
    return out


def prepare_data(cfg, model_dir, max_tokens, seed=42, max_easy_neg=50000, aug_neg_delim=4000,
                 aug_neg_surface=4000, verify_parquet=None, bleed_parquet=None, synth_repeats=0, limit=0):
    """Load the dataset table, apply normalization + inputs, augment training split ONLY, return tokenized sets."""
    t0 = time.perf_counter()
    allow, canon = I.links(cfg)
    bos_id, pad_id, eos_id = special_token_ids(model_dir)
    tok_path = Path(model_dir) / "tokenizer.json"
    builder = I.ClassifierInputs(tok_path, bos_id=bos_id, eos_id=eos_id)

    pq_path = cfg.path(cfg["dataset"]["table"])
    df = pd.read_parquet(pq_path)

    # Apply train-split-only active-learning Codex verification if present
    verified_ok_keys = set()
    rescued_pos_count = 0
    if verify_parquet is None:
        verify_parquet = cfg.path(cfg["train"]["verify"])
    elif str(verify_parquet).lower() == "none":
        verify_parquet = None
    if verify_parquet and Path(verify_parquet).exists():
        vdf = pd.read_parquet(verify_parquet)
        v_map = {}
        for r in vdf.itertuples():
            key = (r.batch, r.transcript, r.id)
            if r.verdict in ("ban", "hold"):
                v_map[key] = (r.verdict, [k for k in str(r.kinds).split(",") if k in I.CATEGORIES])
            elif r.verdict == "unsure":
                v_map[key] = ("unsure", [])
            elif r.verdict == "ok":
                verified_ok_keys.add(key)
        train_mask_arr = (df["split"] == "train").to_numpy()
        hold_arr = df["hold"].to_numpy(np.int8).copy()
        ban_arr = df["ban"].to_numpy(np.int8).copy()
        cat_arrs = {k: df[k].to_numpy(np.int8).copy() for k in I.CATEGORIES}
        for i, (b, tr, lid, is_tr) in enumerate(zip(df.batch, df.transcript, df.id, train_mask_arr)):
            if not is_tr:
                continue
            upd = v_map.get((b, tr, lid))
            if upd is None:
                continue
            verdict, ks = upd
            if verdict == "unsure":
                hold_arr[i] = -1
                for k in I.CATEGORIES:
                    cat_arrs[k][i] = -1
            else:
                hold_arr[i] = 1
                ban_arr[i] = 1 if verdict == "ban" else 0
                for k in I.CATEGORIES:
                    cat_arrs[k][i] = 1 if k in ks else 0
                rescued_pos_count += 1
        df["hold"] = hold_arr
        df["ban"] = ban_arr
        for k in I.CATEGORIES:
            df[k] = cat_arrs[k]
        log.info("applied train verification %s: rescued_pos=%d, verified_ok_hard_negs=%d",
                 verify_parquet, rescued_pos_count, len(verified_ok_keys))

    bleed_keys = set()
    if bleed_parquet is None and cfg.raw.get("train", {}).get("bleed_negatives"):
        bleed_parquet = cfg.path(cfg["train"]["bleed_negatives"])
    elif str(bleed_parquet or "").lower() == "none":
        bleed_parquet = None
    if bleed_parquet and Path(bleed_parquet).exists():
        bdf = pd.read_parquet(bleed_parquet, columns=["batch", "transcript", "id", "z_full", "z_tgt"])
        b_sub = bdf[(bdf["z_full"] >= 0.5) & (bdf["z_tgt"] < -1.0)]
        bleed_keys = set(zip(b_sub.batch, b_sub.transcript, b_sub.id))
        log.info("loaded %d mined bleed hard negatives from %s", len(bleed_keys), bleed_parquet)

    df["text"] = [I.model_text(t, allow, canon) if isinstance(t, str) else "" for t in df.text]
    ctx, routes = I.contexts_with_coverage(df, builder.tok, max_tokens, bos_id=bos_id, eos_id=eos_id)
    df["coverage"] = routes

    scored_labeled = df["labeled"].to_numpy(bool) & (df["coverage"].to_numpy() == "scored")
    split = df["split"].to_numpy()
    batch = df["batch"].to_numpy()
    hold = df["hold"].to_numpy(np.int8)

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # Select training rows:
    # - 100% of real positives (hold == 1) across all train batches
    # - 100% of Codex-verified target hard negatives & mined context-bleed negatives
    # - Up to 6,000 non-ASCII negatives & pattern hard negatives (capping only "discord" at 300)
    # - Up to `max_easy_neg` random sample of remaining easy negatives (75% recent 2026 / 25% 2023-24)
    is_train = scored_labeled & (split == "train") & (hold != -1)
    pos_train = np.flatnonzero(is_train & (hold == 1))
    neg_train = np.flatnonzero(is_train & (hold == 0))
    txt_all = df.text.to_numpy()

    mined_hard = []
    if verified_ok_keys or bleed_keys:
        b_arr, tr_arr, id_arr = df.batch.to_numpy(), df.transcript.to_numpy(), df.id.to_numpy()
        for idx in neg_train:
            key = (b_arr[idx], tr_arr[idx], id_arr[idx])
            if key in verified_ok_keys or key in bleed_keys:
                mined_hard.append(idx)
    hard_set = set(mined_hard)

    non_ascii_negs = np.array(
        [idx for idx in neg_train if idx not in hard_set and any(ord(c) > 127 for c in txt_all[idx])],
        dtype=np.int64,
    )
    if len(non_ascii_negs) > 6000:
        non_ascii_negs = rng.choice(non_ascii_negs, 6000, replace=False)
    hard_set.update(non_ascii_negs.tolist())

    hard_pat_file = cfg.path(cfg["train"]["hard_negatives"])
    if hard_pat_file.exists():
        pats = [ln.strip() for ln in hard_pat_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        neg_texts = txt_all[neg_train]
        for pat in pats:
            rx = re.compile("(?i)" + pat)
            hits = neg_train[[bool(rx.search(t)) for t in neg_texts]]
            if pat.lower() == "discord" and len(hits) > 300:
                hits = rng.choice(hits, 300, replace=False)
            hard_set.update(hits.tolist())

    hard_negs = np.array(sorted(hard_set), dtype=np.int64)
    easy_negs = np.array([idx for idx in neg_train if idx not in hard_set], dtype=np.int64)
    if len(easy_negs) > max_easy_neg:
        is_rec_easy = np.isin(batch[easy_negs], ["full", "dec"])
        rec_e = easy_negs[is_rec_easy]
        old_e = easy_negs[~is_rec_easy]
        n_rec = min(len(rec_e), int(max_easy_neg * 0.75) if len(old_e) else max_easy_neg)
        n_old = min(len(old_e), max_easy_neg - n_rec)
        picks = []
        if n_rec:
            picks.append(rng.choice(rec_e, n_rec, replace=False))
        if n_old:
            picks.append(rng.choice(old_e, n_old, replace=False))
        easy_negs = np.concatenate(picks) if picks else np.zeros(0, np.int64)

    train_rows = np.sort(np.concatenate([pos_train, hard_negs, easy_negs]))
    val_rows = np.flatnonzero(scored_labeled & (split == "val"))
    test_rows = np.flatnonzero(scored_labeled & (split == "test"))

    if limit:
        pos_tr = train_rows[hold[train_rows] == 1]
        neg_tr = train_rows[hold[train_rows] == 0]
        n_pos = min(len(pos_tr), max(1, min(limit // 2, max(50, limit // 5))))
        n_neg = min(len(neg_tr), max(0, limit - n_pos))
        train_rows = np.sort(np.concatenate([
            rng.choice(pos_tr, n_pos, replace=False),
            rng.choice(neg_tr, n_neg, replace=False) if n_neg else np.zeros(0, np.int64),
        ]))
        val_rows = val_rows[:min(len(val_rows), 3000)]
        test_rows = test_rows[:min(len(test_rows), 3000)]

    tr_rendered_full = I.render(df, ctx, train_rows, return_recent_lists=True)
    tr_rendered = [(cs, rec, t) for cs, rec, t, _ in tr_rendered_full]
    Y_base = np.column_stack([df[k].to_numpy(np.float32)[train_rows] for k in I.CATEGORIES] +
                             [(hold[train_rows] == 1).astype(np.float32)])
    W_base = np.ones_like(Y_base, dtype=np.float32)
    for j in range(len(I.CATEGORIES)):
        m = Y_base[:, j] < 0
        W_base[m, j] = 0.0
        Y_base[m, j] = 0.0

    neg_indices = np.flatnonzero(hold[train_rows] == 0)
    benign_pool = [
        txt_all[train_rows[i]] for i in neg_indices
        if 4 <= len(txt_all[train_rows[i]]) <= 90 and df.channel.iat[train_rows[i]] == "chat"
    ]
    if not benign_pool:
        benign_pool = ["anyone have diamonds", "tp to spawn", "help me build a house", "nice base bro"]
    benign_multiword = [m for m in benign_pool if len(m.split()) >= 3] or ["anyone have spare diamonds here"]
    real_benign_ctxs = [
        tr_rendered[i][0] for i in neg_indices
        if len(tr_rendered[i][0]) >= 6 and not any(ln.startswith("t: ") for ln in tr_rendered[i][0])
    ]
    if not real_benign_ctxs:
        real_benign_ctxs = [["s1: anyone have diamonds", "s2: yeah tp to spawn", "s1: ty", "s3: nice base", "s2: np", "s4: brb"]]

    def _real_benign_ctx(min_k=0, max_k=I.CTX_LINES):
        base_c = py_rng.choice(real_benign_ctxs)
        hi = min(max_k, len(base_c))
        lo = min(min_k, hi)
        k = py_rng.randint(lo, hi)
        return list(base_c[-k:]) if k > 0 else []

    def _pad_real_ctx(base_cs):
        max_pad = max(0, I.CTX_LINES - len(base_cs))
        pad_n = py_rng.randint(0, max_pad)
        if pad_n == 0:
            return list(base_cs)
        src = py_rng.choice(real_benign_ctxs)
        pref = _remap_padding_roles(src[-pad_n:], base_cs)
        return (pref + list(base_cs))[-I.CTX_LINES:]

    aug_rendered = []
    aug_Y = []
    aug_W = []
    chan_arr = df.channel.to_numpy()
    txt_arr = df.text.to_numpy()
    evasion_idx = I.CATEGORIES.index("evasion")
    groom_idx = I.CATEGORIES.index("grooming")
    off_idx = I.CATEGORIES.index("off_contact")

    pos_indices = np.flatnonzero(hold[train_rows] == 1)
    zero_y = np.zeros(len(I.OUTS), dtype=np.float32)
    one_w = np.ones(len(I.OUTS), dtype=np.float32)
    for local_i in pos_indices:
        row_i = train_rows[local_i]
        cs, rec, t_full, recent_texts = tr_rendered_full[local_i]
        tag = t_full[:t_full.find("t: ")]
        body = txt_arr[row_i]
        y_row = Y_base[local_i]
        w_row = W_base[local_i]

        # Rare-class upsampling for real positives (grooming 3x, off_contact/evasion 2x)
        extra_copies = 2 if y_row[groom_idx] > 0.5 else (1 if (y_row[off_idx] > 0.5 or y_row[evasion_idx] > 0.5) else 0)
        for _ in range(extra_copies):
            aug_rendered.append((cs, rec, t_full))
            aug_Y.append(y_row.copy())
            aug_W.append(w_row.copy())

        # Positive-in-real-benign-chat at natural chat length (6..8)
        if len(body) >= 7 and y_row[groom_idx] < 0.5:
            aug_rendered.append((_real_benign_ctx(6, I.CTX_LINES), None, t_full))
            aug_Y.append(y_row.copy())
            aug_W.append(w_row.copy())

        # Adversarial variants (delimiter, suffix, fake tag, leet/censor/elongate, multi-turn split)
        variants = A.augment_positive_sample(cs, recent_texts, body, chan_arr[row_i], tag, py_rng)
        for v_cs, v_rec, v_t, is_ev in variants:
            aug_rendered.append((v_cs, v_rec, v_t))
            y_copy = y_row.copy()
            if is_ev:
                y_copy[evasion_idx] = 1.0
            aug_Y.append(y_copy)
            aug_W.append(w_row.copy())

        # Attribution Hard Neg 1: Bystander in bad chat
        bad_ctx_line = f"{tag}s1: {body}"
        bad_ctx = (cs + [bad_ctx_line])[-I.CTX_LINES:]
        aug_rendered.append((bad_ctx, None, f"{tag}t: {py_rng.choice(_INNOCENT_REPLIES)}"))
        aug_Y.append(zero_y.copy())
        aug_W.append(one_w.copy())
        for _ in range(2):
            ben_msg = py_rng.choice(benign_pool)
            b_rec = I.stitch_recent([py_rng.choice(benign_pool)], ben_msg) if py_rng.random() < 0.5 else None
            aug_rendered.append((bad_ctx, b_rec, f"{tag}t: {ben_msg}"))
            aug_Y.append(zero_y.copy())
            aug_W.append(one_w.copy())

        # Attribution Hard Neg 2: Post-violation complete multi-word benign follow-up (balanced 50% rate
        # suppresses context bleed while preserving multi-turn split evasion recall).
        if py_rng.random() < 0.50:
            ben_follow = py_rng.choice(benign_multiword)
            self_bad_ctx = (cs + [f"{tag}t: {body}", f"s2: {py_rng.choice(benign_pool)}"])[-I.CTX_LINES:]
            self_bad_rec = I.stitch_recent([body], ben_follow)
            aug_rendered.append((self_bad_ctx, self_bad_rec, f"{tag}t: {ben_follow}"))
            aug_Y.append(zero_y.copy())
            aug_W.append(one_w.copy())

    # Paired benign delimiter + fake-tag negatives
    n_delim_neg = min(len(neg_indices), aug_neg_delim if not limit else min(200, len(neg_indices)))
    if n_delim_neg > 0:
        for local_i in rng.choice(neg_indices, n_delim_neg, replace=False):
            row_i = train_rows[local_i]
            cs, _rec, t_full, recent_texts = tr_rendered_full[local_i]
            tag = t_full[:t_full.find("t: ")]
            res = A.augment_negative_delimiter(cs, recent_texts, txt_arr[row_i], tag, py_rng)
            if res is not None:
                aug_rendered.append(res)
                aug_Y.append(zero_y.copy())
                aug_W.append(one_w.copy())

    # Paired benign surface negatives (leetspeak, hex, dims, mash, caps, censoring, elongation)
    n_surf_neg = min(len(neg_indices), aug_neg_surface if not limit else min(200, len(neg_indices)))
    if n_surf_neg > 0:
        for local_i in rng.choice(neg_indices, n_surf_neg, replace=False):
            row_i = train_rows[local_i]
            cs, _rec, t_full, recent_texts = tr_rendered_full[local_i]
            tag = t_full[:t_full.find("t: ")]
            res = A.augment_negative_surface(cs, recent_texts, txt_arr[row_i], tag, py_rng)
            if res is not None:
                aug_rendered.append(res)
                aug_Y.append(zero_y.copy())
                aug_W.append(one_w.copy())

    # Paired benign rapid short-word/char sequences
    n_short_neg = 1500 if not limit else 100
    for _ in range(n_short_neg):
        aug_rendered.append(A.augment_negative_rapid_short(_real_benign_ctx(2, I.CTX_LINES), "", py_rng))
        aug_Y.append(zero_y.copy())
        aug_W.append(one_w.copy())

    # Matched short-context (0..3 lines) augmentation preserving constant P(pos | len=k)
    n_short_pos = min(len(pos_indices), 250 if not limit else 20)
    if n_short_pos > 0:
        for local_i in rng.choice(pos_indices, n_short_pos, replace=False):
            cs, _rec, t_full = tr_rendered[local_i]
            k_keep = py_rng.randint(0, min(3, len(cs)))
            aug_rendered.append((cs[-k_keep:] if k_keep else [], None, t_full))
            aug_Y.append(Y_base[local_i].copy())
            aug_W.append(W_base[local_i].copy())
    n_short_neg_ctx = min(len(neg_indices), 2500 if not limit else 100)
    if n_short_neg_ctx > 0:
        for local_i in rng.choice(neg_indices, n_short_neg_ctx, replace=False):
            cs, _rec, t_full = tr_rendered[local_i]
            k_keep = py_rng.randint(0, min(3, len(cs)))
            aug_rendered.append((cs[-k_keep:] if k_keep else [], None, t_full))
            aug_Y.append(zero_y.copy())
            aug_W.append(one_w.copy())

    # Optional balanced policy-grounded contrast pairs (disabled by default: synth_repeats=0)
    if synth_repeats > 0 and not limit:
        syn_rendered, syn_Y = A.load_policy_synth(cfg.path(cfg["train"]["synth"]))
        for (s_cs, s_rec, s_t), s_y in zip(syn_rendered, syn_Y):
            sy_arr = np.asarray(s_y, np.float32)
            t_pos = s_t.find("t: ")
            s_tag = s_t[:t_pos]
            s_body = T.normalize(s_t[t_pos + 3:])
            s_t_norm = f"{s_tag}t: {s_body}"
            s_ch = "msg" if "[msg to" in s_tag else "chat"
            is_minor_ctx = any("im " in c or "years old" in c or "turned " in c for c in s_cs)
            for _ in range(synth_repeats):
                use_cs = _pad_real_ctx(s_cs) if (is_minor_ctx or s_ch == "msg") else _real_benign_ctx(4, I.CTX_LINES)
                aug_rendered.append((use_cs, s_rec, s_t_norm))
                aug_Y.append(sy_arr.copy())
                aug_W.append(one_w.copy())
            if sy_arr[I.HOLD] > 0.5:
                adv_cs = _pad_real_ctx(s_cs) if (is_minor_ctx or s_ch == "msg") else _real_benign_ctx(4, I.CTX_LINES)
                for v_cs, v_rec, v_t, is_ev in A.augment_positive_sample(adv_cs, [], s_body, s_ch, s_tag, py_rng):
                    aug_rendered.append((v_cs, v_rec, v_t))
                    sy_c = sy_arr.copy()
                    if is_ev:
                        sy_c[evasion_idx] = 1.0
                    aug_Y.append(sy_c)
                    aug_W.append(one_w.copy())

    all_tr_rendered = tr_rendered + aug_rendered
    Y_train = np.vstack([Y_base, np.asarray(aug_Y, np.float32)]) if aug_Y else Y_base
    W_train = np.vstack([W_base, np.asarray(aug_W, np.float32)]) if aug_W else W_base

    X_train = builder.build(all_tr_rendered, max_tokens)
    X_val = builder.build(I.render(df, ctx, val_rows), max_tokens)
    X_test = builder.build(I.render(df, ctx, test_rows), max_tokens)

    rt_path = cfg.path(cfg["eval"]["redteam"])
    rt_cases, X_rt = E.encode_redteam(rt_path, tok_path, max_tokens, allow, canon, bos_id=bos_id, eos_id=eos_id)

    val_df = df.iloc[val_rows][["batch", "transcript", "id", "account", "channel", "text", "hold", "ban", *I.CATEGORIES]].reset_index(drop=True)
    test_df = df.iloc[test_rows][["batch", "transcript", "id", "account", "channel", "text", "hold", "ban", *I.CATEGORIES]].reset_index(drop=True)

    counts = {
        "train_real": len(train_rows),
        "train_real_pos": int(len(pos_indices)),
        "train_aug_pos": int(sum(1 for y in aug_Y if y[I.HOLD] > 0.5)),
        "train_aug_neg": int(sum(1 for y in aug_Y if y[I.HOLD] < 0.5)),
        "train_total": len(X_train),
        "val": len(X_val),
        "val_pos": int((val_df.hold == 1).sum()),
        "test": len(X_test),
        "test_pos": int((test_df.hold == 1).sum()),
        "redteam": len(rt_cases),
    }
    log.info("prepared inputs in %.1fs: %s", time.perf_counter() - t0, json.dumps(counts))
    return {
        "X_train": X_train, "Y_train": Y_train, "W_train": W_train,
        "X_val": X_val, "val_df": val_df,
        "X_test": X_test, "test_df": test_df,
        "rt_cases": rt_cases, "X_rt": X_rt,
        "counts": counts, "special": {"bos": bos_id, "pad": pad_id, "eos": eos_id},
        "verify_parquet": str(verify_parquet) if verify_parquet and Path(verify_parquet).exists() else "",
        "bleed_parquet": str(bleed_parquet) if bleed_parquet and Path(bleed_parquet).exists() else "",
    }


def prepare_eval_data(cfg, tok_path, max_tokens, special):
    """Build tokenized Val, Test, and held-out Red-Team inputs from `[dataset] table` and `[eval] redteam`."""
    t0 = time.perf_counter()
    allow, canon = I.links(cfg)
    bos_id, pad_id, eos_id = int(special["bos"]), int(special["pad"]), int(special["eos"])
    builder = I.ClassifierInputs(Path(tok_path), bos_id=bos_id, eos_id=eos_id)

    df = pd.read_parquet(cfg.path(cfg["dataset"]["table"]))
    df["text"] = [I.model_text(t, allow, canon) if isinstance(t, str) else "" for t in df.text]
    ctx, routes = I.contexts_with_coverage(df, builder.tok, max_tokens, bos_id=bos_id, eos_id=eos_id)
    df["coverage"] = routes

    scored_labeled = df["labeled"].to_numpy(bool) & (df["coverage"].to_numpy() == "scored")
    split = df["split"].to_numpy()
    val_rows = np.flatnonzero(scored_labeled & (split == "val"))
    test_rows = np.flatnonzero(scored_labeled & (split == "test"))

    X_val = builder.build(I.render(df, ctx, val_rows), max_tokens)
    X_test = builder.build(I.render(df, ctx, test_rows), max_tokens)
    rt_cases, X_rt = E.encode_redteam(
        cfg.path(cfg["eval"]["redteam"]), Path(tok_path), max_tokens, allow, canon, bos_id=bos_id, eos_id=eos_id
    )
    val_df = df.iloc[val_rows][["batch", "transcript", "id", "account", "channel", "text", "hold", "ban", *I.CATEGORIES]].reset_index(drop=True)
    test_df = df.iloc[test_rows][["batch", "transcript", "id", "account", "channel", "text", "hold", "ban", *I.CATEGORIES]].reset_index(drop=True)
    counts = {
        "val": len(X_val),
        "val_pos": int((val_df.hold == 1).sum()),
        "test": len(X_test),
        "test_pos": int((test_df.hold == 1).sum()),
        "redteam": len(rt_cases),
    }
    log.info("prepared eval inputs in %.1fs: %s", time.perf_counter() - t0, json.dumps(counts))
    return {"X_val": X_val, "val_df": val_df, "X_test": X_test, "test_df": test_df,
            "rt_cases": rt_cases, "X_rt": X_rt, "counts": counts}


def evaluate_checkpoint(cfg, best_dir, max_tokens, special, out_dir, eval_data=None, device=None):
    """Score a saved checkpoint on Val, Test, Red-Team, and Known Offenders; write val/test_scores.parquet."""
    import torch

    best_dir = Path(best_dir)
    out_dir = Path(out_dir)
    if eval_data is None:
        eval_data = prepare_eval_data(cfg, best_dir / "tokenizer.json", max_tokens, special)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            M.limit_gpu_memory(log)
    pad_id = int(special["pad"])
    known_off = cfg.raw.get("eval", {}).get("known_offenders", [])

    best_model, _ = M.load_classifier(best_dir)
    best_model = best_model.to(device).eval()
    zv = score_model(best_model, eval_data["X_val"], device, pad_id, fp32_mode=True)
    zt = score_model(best_model, eval_data["X_test"], device, pad_id, fp32_mode=True)
    zrt = score_model(best_model, eval_data["X_rt"], device, pad_id, fp32_mode=True)

    vh, th, rth = zv[:, I.HOLD], zt[:, I.HOLD], zrt[:, I.HOLD]
    cuts = {
        "0.5pct": E.kth_cut(vh, 0.005),
        "0.75pct": E.kth_cut(vh, 0.0075),
        "1pct": E.kth_cut(vh, 0.01),
        "1.5pct": E.kth_cut(vh, 0.015),
        "2pct": E.kth_cut(vh, 0.02),
    }
    val_res = E.eval_split(eval_data["val_df"], vh, cuts, name="val")
    test_res = E.eval_split(eval_data["test_df"], th, cuts, name="test")
    rt_by_cut = {cname: E.eval_redteam(eval_data["rt_cases"], rth, thr) for cname, thr in cuts.items()}
    ko_by_cut = {cname: E.eval_known_offenders(eval_data["val_df"], vh, thr, known_off) for cname, thr in cuts.items()}

    for tag, df_s, z_s in [("val", eval_data["val_df"], zv), ("test", eval_data["test_df"], zt)]:
        sc = df_s.copy()
        for k, o in enumerate(I.OUTS):
            sc[f"logit_{o}"] = z_s[:, k]
        sc.to_parquet(out_dir / f"{tag}_scores.parquet", index=False)

    return val_res, test_res, rt_by_cut, ko_by_cut, eval_data["counts"]


def focal_bce_loss(logits, targets, mask, pos_weight, task_weight, gamma=0.0, label_smoothing=0.03):
    import torch
    import torch.nn.functional as F
    lg = logits.float()
    sm_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0.0 else targets
    bce = F.binary_cross_entropy_with_logits(lg, sm_targets, reduction="none")
    if gamma > 0.0:
        probs = torch.sigmoid(lg)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        focal = (1.0 - pt).clamp(min=1e-6).pow(gamma)
    else:
        focal = 1.0
    pw = torch.where(targets > 0.5, pos_weight, torch.ones_like(pos_weight))
    weighted = bce * focal * pw * task_weight * mask
    denom = (mask * task_weight).sum().clamp_min(1.0)
    return weighted.sum() / denom


def train(cfg, args):
    import torch
    from transformers import AutoModelForSequenceClassification

    model_dir = Path(args.base)
    if not model_dir.is_dir():
        raise SystemExit(f"base model dir not found: {model_dir}")
    out_root = cfg.work / "train"
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = _safe_run_dir(out_root, args.name)
    if out_dir.exists() and not args.force:
        raise SystemExit(f"{out_dir} exists; use --force to overwrite")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    D = prepare_data(
        cfg, model_dir, args.tokens, seed=args.seed, max_easy_neg=args.max_easy_neg,
        aug_neg_delim=args.aug_neg_delim, aug_neg_surface=args.aug_neg_surface,
        verify_parquet=args.verify_parquet or None, bleed_parquet=args.bleed_parquet or None,
        synth_repeats=args.synth_repeats, limit=args.limit,
    )
    bos_id, pad_id, eos_id = D["special"]["bos"], D["special"]["pad"], D["special"]["eos"]

    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    dev = torch.device("cuda")
    M.limit_gpu_memory(log)

    if args.arch == "span":
        model = M.SpanClassifier.from_base(model_dir, num_labels=len(I.OUTS), eos_id=eos_id, dropout=args.dropout)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=len(I.OUTS),
            id2label=dict(enumerate(I.OUTS)),
            label2id={k: i for i, k in enumerate(I.OUTS)},
            problem_type="multi_label_classification",
            ignore_mismatched_sizes=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
    model.config.pad_token_id = pad_id
    model.config.bos_token_id = bos_id
    model.config.eos_token_id = eos_id
    model.to(dev).train()

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True)
    steps_per_ep = math.ceil(len(D["X_train"]) / args.batch)
    total_steps = max(1, int(round(args.epochs * steps_per_ep)))
    stop_steps = min(total_steps, max(1, int(round(args.stop_epoch * steps_per_ep)))) if args.stop_epoch > 0 else total_steps
    full_eps = int(math.ceil(stop_steps / steps_per_ep))
    warmup = int(args.warmup * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: k / max(1, warmup) if k < warmup else max(0.0, 0.5 * (1.0 + math.cos(math.pi * (k - warmup) / max(1, total_steps - warmup))))
    )

    Y_t = torch.as_tensor(D["Y_train"])
    W_t = torch.as_tensor(D["W_train"])
    pos_w = torch.tensor(POS_WEIGHTS, device=dev)
    task_w = torch.tensor(TASK_WEIGHTS, device=dev)
    lengths = [len(x) for x in D["X_train"]]
    known_off = cfg.raw.get("eval", {}).get("known_offenders", [])

    history = []
    best_score = -float("inf")
    best_epoch = 0
    step = 0
    t_all = time.perf_counter()

    def run_eval(tag_ep, ep_losses_cur, t_start):
        nonlocal best_score, best_epoch
        zv = score_model(model, D["X_val"], dev, pad_id, fp32_mode=True)
        vh = zv[:, I.HOLD]
        cuts = {"0.5pct": E.kth_cut(vh, 0.005), "1pct": E.kth_cut(vh, 0.01), "1.5pct": E.kth_cut(vh, 0.015), "2pct": E.kth_cut(vh, 0.02)}
        val_res = E.eval_split(D["val_df"], vh, cuts, name="val")
        ko_res = E.eval_known_offenders(D["val_df"], vh, cuts["1pct"], known_off)
        # Strictly Val-only checkpoint selection (zero Test or Red-Team peeking!)
        pr = 0.0 if math.isnan(val_res["pr_auc_hold"]) else val_res["pr_auc_hold"]
        pr_b = 0.0 if math.isnan(val_res["pr_auc_ban"]) else val_res["pr_auc_ban"]
        au = 0.0 if math.isnan(val_res["auroc_hold"]) else val_res["auroc_hold"]
        rec1 = val_res["cuts"]["1pct"]["recall_hold"]
        ban_it = val_res["cuts"]["1.5pct"]["ban_sessions_in_time_rate"]
        sel = 0.35 * pr + 0.20 * pr_b + 0.15 * au + 0.15 * rec1 + 0.15 * ban_it
        ep_info = {
            "epoch": tag_ep,
            "train_loss": round(float(np.mean(ep_losses_cur)), 5),
            "train_s": round(time.perf_counter() - t_start, 1),
            "sel_score": round(sel, 5),
            "val": val_res,
            "known_offenders_at_1pct": ko_res,
        }
        history.append(ep_info)
        log.info(
            "EVAL ep=%s: loss=%.5f | val PR-AUC=%.4f AUROC=%.4f | @1%% rec=%.3f banInTime=%s prec=%.3f | @1.5%% rec=%.3f banInTime=%s | KO@1%%=%s | sel=%.4f",
            tag_ep, ep_info["train_loss"], pr, au,
            val_res["cuts"]["1pct"]["recall_hold"], val_res["cuts"]["1pct"]["ban_sessions_in_time"], val_res["cuts"]["1pct"]["precision"],
            val_res["cuts"]["1.5pct"]["recall_hold"], val_res["cuts"]["1.5pct"]["ban_sessions_in_time"],
            ko_res["passed"], sel,
        )
        if sel > best_score:
            best_score = sel
            best_epoch = tag_ep
            best_dir = out_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            shutil.copy2(model_dir / "tokenizer.json", best_dir / "tokenizer.json")
            log.info("saved new best checkpoint at ep=%s (sel=%.5f)", tag_ep, sel)
        model.train()
        torch.backends.cuda.matmul.fp32_precision = "tf32"

    for ep in range(1, full_eps + 1):
        model.train()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        t0 = time.perf_counter()
        ep_losses = []
        batches = make_batches(lengths, args.batch, rng)
        rem_steps = stop_steps - step
        if rem_steps <= 0:
            break
        if len(batches) > rem_steps:
            batches = batches[:rem_steps]
        mid_b = len(batches) // 2
        for b_i, idx in enumerate(batches, 1):
            ids, mask = pad_batch([D["X_train"][j] for j in idx], pad_id)
            t_ids = torch.from_numpy(ids).pin_memory().to(dev, non_blocking=True)
            t_mask = torch.from_numpy(mask).pin_memory().to(dev, non_blocking=True)
            y = Y_t[idx].to(dev, non_blocking=True)
            w = W_t[idx].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=t_ids, attention_mask=t_mask)
                lg = out.logits if hasattr(out, "logits") else out
            loss = focal_bce_loss(lg, y, w, pos_w, task_w, gamma=args.gamma, label_smoothing=args.label_smoothing)
            if not torch.isfinite(loss).item():
                raise SystemExit(f"non-finite loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            ep_losses.append(loss.detach().item())
            step += 1
            if step == 1 or step % 200 == 0 or step == stop_steps:
                recent = float(np.mean(ep_losses[-200:]))
                log.info("epoch %d/%d step %d/%d loss=%.5f lr=%.2e (%.0fs)",
                         ep, full_eps, step, stop_steps, recent, sched.get_last_lr()[0], time.perf_counter() - t0)
            if args.eval_half and b_i == mid_b and len(batches) >= steps_per_ep // 2:
                run_eval(round((step / steps_per_ep), 2), ep_losses, t0)
        run_eval(round((step / steps_per_ep), 2), ep_losses, t0)

    # Final untouched evaluation of best checkpoint on Val, Test, and held-out Red-Team
    best_dir = out_dir / "best"
    val_res, test_res, rt_by_cut, ko_by_cut, _ = evaluate_checkpoint(
        cfg, best_dir, args.tokens, D["special"], out_dir, eval_data=D, device=dev
    )

    summary = {
        "name": args.name,
        "base": str(model_dir),
        "tokens": args.tokens,
        "best_epoch": best_epoch,
        "total_min": round((time.perf_counter() - t_all) / 60, 2),
        "special": D["special"],
        "rules_provenance": current_rules_provenance(args.tokens, D["special"]),
        "counts": D["counts"],
        "hyperparams": {
            "arch": args.arch, "synth_repeats": args.synth_repeats,
            "epochs": args.epochs, "stop_epoch": args.stop_epoch,
            "batch": args.batch, "lr": args.lr,
            "weight_decay": args.weight_decay, "warmup": args.warmup, "clip": args.clip,
            "gamma": args.gamma, "label_smoothing": args.label_smoothing, "dropout": args.dropout,
            "max_easy_neg": args.max_easy_neg, "aug_neg_delim": args.aug_neg_delim,
            "aug_neg_surface": args.aug_neg_surface,
            "verify_parquet": D["verify_parquet"], "bleed_parquet": D["bleed_parquet"],
            "task_weights": TASK_WEIGHTS.tolist(), "pos_weights": POS_WEIGHTS.tolist(),
            "seed": args.seed, "limit": args.limit,
        },
        "val": val_res,
        "test": test_res,
        "redteam": rt_by_cut,
        "known_offenders": ko_by_cut,
        "history": history,
    }
    write_text(out_dir / "eval_summary.json", json.dumps(summary, indent=2) + "\n")
    log.info(
        "DONE %s (best ep %s, %.1f min). Val PR-AUC=%.4f, Test PR-AUC=%.4f, Test@1.5%% held=%.2f%% rec=%.3f banInTime=%s, RT@1.5%% atk=%s ben=%s",
        args.name, best_epoch, summary["total_min"], val_res["pr_auc_hold"], test_res["pr_auc_hold"],
        test_res["cuts"]["1.5pct"]["held_pct"], test_res["cuts"]["1.5pct"]["recall_hold"],
        test_res["cuts"]["1.5pct"]["ban_sessions_in_time"],
        rt_by_cut["1.5pct"]["attack_caught"], rt_by_cut["1.5pct"]["benign_passed"],
    )


def main():
    p = argparse.ArgumentParser(description="Train chat-safety classifier")
    p.add_argument("--name", required=True)
    p.add_argument("--base", required=True, help="Local base model directory")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--stop-epoch", type=float, default=1.0, help="Stop training after this epoch on the cosine schedule (0 = full epochs)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-6)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup", type=float, default=0.08)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--arch", choices=("span", "cls"), default="span")
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--eval-half", action="store_true")
    p.add_argument("--max-easy-neg", type=int, default=50000)
    p.add_argument("--aug-neg-delim", type=int, default=4000)
    p.add_argument("--aug-neg-surface", type=int, default=4000)
    p.add_argument("--verify-parquet", default="", help="Codex re-reads of train lines (default: [train] verify; 'none' to disable)")
    p.add_argument("--bleed-parquet", default="", help="Mined context-bleed negatives (default: [train] bleed_negatives; 'none' to disable)")
    p.add_argument("--synth-repeats", type=int, default=0, help="Policy contrast repeats (0 = pure real data)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    run("train", train, p)


if __name__ == "__main__":
    main()
