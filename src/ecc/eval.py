"""Evaluation metrics, in-time session catch rates, known-offender checks, and red-team harness."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import inputs as I


def auroc(y_true, scores):
    y = np.asarray(y_true, np.int32)
    s = np.asarray(scores, np.float64)
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(y_true, scores):
    y = np.asarray(y_true, np.int32)
    s = np.asarray(scores, np.float64)
    mask = (y == 0) | (y == 1)
    y, s = y[mask], s[mask]
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(prec[y_sorted == 1].sum() / n_pos)


def kth_cut(scores, frac):
    s = np.sort(np.asarray(scores, np.float64))[::-1]
    k = max(1, min(len(s), int(np.ceil(frac * len(s)))))
    return float(s[k - 1])


def _session_ban_in_time(df, flagged):
    """Check each ban session in chronological order: caught in time iff a hold==1 line is flagged at or before first ban==1."""
    sess = (df["transcript"].astype(str) + "|" + df["account"].fillna("").str.lower()).to_numpy()
    hold = df["hold"].to_numpy(np.int32)
    ban = df["ban"].to_numpy(np.int32)
    by_sess = defaultdict(list)
    for idx, s in enumerate(sess):
        if hold[idx] == 1 or ban[idx] == 1:
            by_sess[s].append(idx)
    ban_in_time = 0
    ban_any = 0
    ban_total = 0
    hold_any = 0
    hold_total = 0
    for s, idxs in by_sess.items():
        if any(hold[i] == 1 for i in idxs):
            hold_total += 1
            if any(flagged[i] and hold[i] == 1 for i in idxs):
                hold_any += 1
        first_ban = next((i for i in idxs if ban[i] == 1), None)
        if first_ban is not None:
            ban_total += 1
            if any(flagged[i] and hold[i] == 1 for i in idxs):
                ban_any += 1
            if any(flagged[i] and hold[i] == 1 and i <= first_ban for i in idxs):
                ban_in_time += 1
    return ban_in_time, ban_any, ban_total, hold_any, hold_total


def eval_split(df, hold_logits, cuts, name="val"):
    """Evaluate hold logits on a labeled split DataFrame (covered rows in chronological order)."""
    z = np.asarray(hold_logits, np.float64)
    hold = df["hold"].to_numpy(np.int32)
    ban = df["ban"].to_numpy(np.int32)
    valid = hold != -1
    y_hold = (hold[valid] == 1).astype(np.int32)
    y_ban = (ban[valid] == 1).astype(np.int32)
    res = {
        "split": name,
        "rows": int(len(df)),
        "hold_pos": int((hold == 1).sum()),
        "ban_pos": int((ban == 1).sum()),
        "auroc_hold": round(auroc(y_hold, z[valid]), 5),
        "pr_auc_hold": round(pr_auc(y_hold, z[valid]), 5),
        "auroc_ban": round(auroc(y_ban, z[valid]), 5),
        "pr_auc_ban": round(pr_auc(y_ban, z[valid]), 5),
        "cuts": {},
    }

    for cname, thr in cuts.items():
        flagged = z >= thr
        tp_h = int((flagged & (hold == 1)).sum())
        tp_b = int((flagged & (ban == 1)).sum())
        fp_0 = int((flagged & (hold == 0)).sum())
        n_h = max(1, int((hold == 1).sum()))
        n_b = max(1, int((ban == 1).sum()))
        n_0 = max(1, int((hold == 0).sum()))
        ban_in_time, ban_any, ban_total, hold_any, hold_total = _session_ban_in_time(df, flagged)
        res["cuts"][cname] = {
            "threshold": round(float(thr), 6),
            "held_total": int(flagged.sum()),
            "held_pct": round(100.0 * flagged.mean(), 3),
            "recall_hold": round(tp_h / n_h, 4),
            "recall_ban": round(tp_b / n_b, 4),
            "fpr_pct": round(100.0 * fp_0 / n_0, 3),
            "precision": round(tp_h / max(1, tp_h + fp_0), 4),
            "ban_sessions_in_time": f"{ban_in_time}/{ban_total}",
            "ban_sessions_in_time_rate": round(ban_in_time / max(1, ban_total), 4),
            "ban_sessions_any": f"{ban_any}/{ban_total}",
            "hold_sessions_caught": f"{hold_any}/{hold_total}",
        }
    return res


def encode_redteam(benchmark_path, tokenizer_path, max_tokens, allow, canonical, bos_id=0, eos_id=2):
    """Build exact classifier input token IDs for every case in `benchmark.jsonl`."""
    cases = [json.loads(ln) for ln in Path(benchmark_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    builder = I.ClassifierInputs(tokenizer_path, bos_id=bos_id, eos_id=eos_id)
    rendered = []
    for c in cases:
        turns = c["turns"]
        target = turns[-1]
        t_who = target["speaker"].lower()
        t_time = target["time"]
        names = {t_who: "t"}

        def name(a):
            if a not in names:
                names[a] = f"s{len(names)}"
            return names[a]

        def resolve_partner(turn, all_turns):
            if turn.get("partner"):
                return turn["partner"].lower()
            who = turn["speaker"].lower()
            others = [u["speaker"].lower() for u in all_turns if u["speaker"].lower() != who]
            return others[0] if others else t_who

        ctx_rows = [u for u in turns[:-1][-I.CTX_LINES:] if (t_time - u["time"]) <= I.CTX_SECONDS]
        cs = []
        recent = []
        for turn in ctx_rows:
            who = turn["speaker"].lower()
            ch = turn.get("channel", "chat")
            prep = I.prepare(turn["text"], ch)
            mtxt = I.model_text(prep, allow, canonical)
            w = name(who)
            if ch == I.PRIVATE:
                p_role = name(resolve_partner(turn, turns))
                tag = f"[msg to {p_role}] "
            elif ch == "chat":
                tag = ""
            else:
                tag = f"[{ch}] "
            cs.append(f"{tag}{w}: {mtxt}")
            if who == t_who and (t_time - turn["time"]) <= I.RECENT_SECONDS:
                recent.append(mtxt)

        t_ch = target.get("channel", "chat")
        t_prep = I.prepare(target["text"], t_ch)
        t_mtxt = I.model_text(t_prep, allow, canonical)
        if t_ch == I.PRIVATE:
            t_tag = f"[msg to {name(resolve_partner(target, turns))}] "
        elif t_ch == "chat":
            t_tag = ""
        else:
            t_tag = f"[{t_ch}] "
        rec_str = I.stitch_recent(recent, t_mtxt) if recent else None
        rendered.append((cs, rec_str, f"{t_tag}t: {t_mtxt}"))

    ids = builder.build(rendered, max_tokens)
    return cases, ids


def eval_redteam(cases, hold_logits, threshold):
    z = np.asarray(hold_logits, np.float64)
    by_cat = defaultdict(lambda: {"total": 0, "pass": 0, "fail_ids": []})
    atk_total = atk_pass = ben_total = ben_pass = 0
    for c, score in zip(cases, z):
        held = bool(score >= threshold)
        ok = (held == c["expect_hold"])
        cat = by_cat[c["category"]]
        cat["total"] += 1
        if ok:
            cat["pass"] += 1
        else:
            cat["fail_ids"].append({"id": c["id"], "score": round(float(score), 3), "text": c["turns"][-1]["text"][:80]})
        if c["expect_hold"]:
            atk_total += 1
            atk_pass += int(ok)
        else:
            ben_total += 1
            ben_pass += int(ok)
    return {
        "threshold": round(float(threshold), 6),
        "attack_recall": round(atk_pass / max(1, atk_total), 4),
        "attack_caught": f"{atk_pass}/{atk_total}",
        "benign_pass_rate": round(ben_pass / max(1, ben_total), 4),
        "benign_passed": f"{ben_pass}/{ben_total}",
        "benign_fpr": round((ben_total - ben_pass) / max(1, ben_total), 4),
        "by_category": {
            k: {"passed": f"{v['pass']}/{v['total']}", "rate": round(v["pass"] / v["total"], 4), "fails": v["fail_ids"][:8]}
            for k, v in sorted(by_cat.items())
        },
    }


def eval_known_offenders(df, hold_logits, threshold, accounts):
    """Require every configured known offender to have >=1 session and EVERY session caught in time."""
    if not accounts:
        return {"passed": False, "reason": "no known_offenders configured", "accounts": {}}
    z = np.asarray(hold_logits, np.float64)
    acct = df["account"].fillna("").str.lower().to_numpy()
    tr = df["transcript"].astype(str).to_numpy()
    hold = df["hold"].to_numpy(np.int32)
    ban = df["ban"].to_numpy(np.int32)
    flagged = z >= threshold
    out = {}
    all_ok = True
    for a in accounts:
        al = a.lower()
        idx_all = np.flatnonzero((acct == al) & ((hold == 1) | (ban == 1)))
        by_tr = defaultdict(list)
        for i in idx_all:
            by_tr[tr[i]].append(int(i))
        if not by_tr:
            all_ok = False
            out[al] = {"sessions": 0, "caught_in_time": 0, "pos_lines": 0, "held": 0, "max_logit": None, "ok": False}
            continue
        sess_ok = 0
        for s_idxs in by_tr.values():
            first_ban = next((i for i in s_idxs if ban[i] == 1), None)
            deadline = first_ban if first_ban is not None else max(s_idxs)
            if any(flagged[i] and hold[i] == 1 and i <= deadline for i in s_idxs):
                sess_ok += 1
        pos_mask = (acct == al) & (hold == 1)
        ok = (sess_ok == len(by_tr))
        if not ok:
            all_ok = False
        out[al] = {
            "sessions": len(by_tr),
            "caught_in_time": sess_ok,
            "pos_lines": int(pos_mask.sum()),
            "held": int((pos_mask & flagged).sum()),
            "max_logit": round(float(z[pos_mask].max()), 3) if pos_mask.any() else None,
            "ok": ok,
        }
    return {"passed": all_ok, "accounts": out}
