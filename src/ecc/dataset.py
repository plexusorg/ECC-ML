"""Dataset builder: parse Total Freedom batches, merge policy-faithful Codex line labels,
and write the unified line-label parquet ([dataset] table).
"""
import argparse
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from . import inputs as I
from . import transcript as T
from .core import log, run, write_parquet, write_text

KINDS = I.CATEGORIES


def _part_body_ids(part_path):
    lines = part_path.read_text(encoding="utf-8").splitlines()
    marks = [i for i, ln in enumerate(lines) if re.match(r"^--- part \d+ begins here ---$", ln)]
    start = marks[0] + 1 if marks else 0
    return {m.group(1) for ln in lines[start:] if (m := re.match(r"^([LR]\d+) ", ln))}


def load_reads(folder, read_name):
    """Load validated Codex JSON answers of the batch in `folder`, rejecting malformed or empty objects."""
    rdir = folder / "reads" / read_name
    pdir = folder / "parts"
    if not rdir.is_dir():
        return {}, set(), set()
    marks = {}
    unsure = set()
    covered = set()
    for f in sorted(rdir.glob("*.json")):
        stem = f.stem
        pfile = pdir / f"{stem}.txt"
        if not pfile.exists():
            continue
        try:
            o = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            log.warning("skipping unreadable read JSON %s", f)
            continue
        if not isinstance(o, dict) or not isinstance(o.get("lines"), list) or not isinstance(o.get("unsure"), list):
            log.warning("skipping malformed read JSON %s (missing lines/unsure lists)", f)
            continue
        covered.add(stem)
        tr = T.transcript_of(stem)
        body = _part_body_ids(pfile)
        for e in o["lines"]:
            if not isinstance(e, dict):
                continue
            lid = e.get("id")
            if lid not in body:
                continue
            action = e.get("action")
            kinds = [k for k in (e.get("kinds") or []) if k in KINDS]
            if action not in ("ban", "hold") or not kinds:
                continue
            key = (tr, lid)
            prev = marks.get(key)
            if prev is None:
                marks[key] = {"action": action, "kinds": set(kinds), "why": str(e.get("why") or "")}
            else:
                if action == "ban":
                    prev["action"] = "ban"
                prev["kinds"] |= set(kinds)
        for e in o["unsure"]:
            if not isinstance(e, dict):
                continue
            lid = e.get("id")
            if lid in body:
                unsure.add((tr, lid))
    return marks, unsure, covered


def extract_server_batch_rows(cfg, batch, folder):
    """Return DataFrame of player lines for `batch` using structured records from `T.build_batch`.

    Reading structured records directly avoids regex-splitting rendered transcript lines on ": ",
    which breaks speaker names containing ": " (e.g. "Name (ign: account)" or "RANK: A+ Player").
    """
    manifest = T.load_manifest(folder)
    logs = cfg.path(cfg["transcript"]["logs"])
    run_of, order = {}, {}
    for folder_name in sorted({m["source"].split("/")[0] for m in manifest["transcripts"]}):
        for k, (f, r) in enumerate(T.runs(logs / folder_name).items()):
            run_of[f"{folder_name}/{f}"] = r[:2]
            order[f"{folder_name}/{f}"] = (folder_name, k)
    offset = {}
    for m in manifest["transcripts"]:
        rn, first_day = run_of[m["source"]]
        offset[m["transcript"]] = (rn, (date.fromisoformat(m["day"]) - date.fromisoformat(first_day)).days * 86400)

    id_to_part = {}
    for m in manifest["transcripts"]:
        tr = m["transcript"]
        for p in m["parts"]:
            stem = p["file"][:-4]
            for lid in _part_body_ids(folder / "parts" / p["file"]):
                id_to_part[(tr, lid)] = stem

    by_tr = {}
    for _m, d in T.build_batch(cfg, manifest, folder):
        if d is not None:
            by_tr[d["stem"]] = d

    rows = []
    for m in sorted(manifest["transcripts"], key=lambda x: order[x["source"]]):
        tr = m["transcript"]
        d = by_tr.get(tr)
        if d is None:
            continue
        rn, off = offset[tr]
        for lid, acct_pair, r in zip(d["ids"], d["accounts"], d["raw"]):
            ch_raw = r["channel"]
            ch, partner = ch_raw.split(">", 1) if ">" in ch_raw else (ch_raw, "")
            if ch not in I.CHANNELS:
                continue
            spk = r["name"].split("=", 1)[0]
            if not spk:
                continue
            txt = r["text"]
            raw_text = r["raw"] if isinstance(r.get("raw"), str) else txt
            acct = acct_pair[0] if isinstance(acct_pair, (tuple, list)) and acct_pair else ""
            rows.append({
                "batch": batch,
                "transcript": tr,
                "run": rn,
                "id": lid,
                "time": off + r["sec"],
                "channel": ch,
                "partner": partner,
                "speaker": spk,
                "account": acct,
                "text": txt,
                "raw_text": raw_text,
                "judged": ch != "discord",
                "part": id_to_part.get((tr, lid), ""),
            })
    return pd.DataFrame(rows)


def assign_split(batch, transcript):
    """Strict chronological split:
    - old, old2 (2023-2024): train
    - full <= 2026-10-19: train
    - full 2026-10-20 .. 2026-11-11: val (contains known offenders)
    - dec  2026-11-12 .. 2026-11-30: train
    - dec  2026-12-01 .. 2026-12-17: test (17 strictly future unseen days)
    """
    if batch in ("old", "old2"):
        return "train"
    day = transcript[:10]
    if batch == "full":
        return "val" if day >= "2026-10-20" else "train"
    if batch == "dec":
        return "test" if day >= "2026-12-01" else "train"
    return "train"


def build_tables(cfg, batches, read_name):
    from .read import batch_folder
    all_parts = []
    for b in batches:
        folder = batch_folder(cfg, b)
        marks, unsure, covered = load_reads(folder, read_name)
        if not covered:
            log.warning("batch %s has 0 reads in %s; skipping", b, read_name)
            continue
        df = extract_server_batch_rows(cfg, b, folder)
        is_covered = df["part"].isin(covered).to_numpy()
        df["labeled"] = is_covered & df["judged"].to_numpy(bool)
        df["split"] = [assign_split(b, tr) for tr in df.transcript]
        n = len(df)
        hold = np.zeros(n, np.int8)
        ban = np.zeros(n, np.int8)
        cat_cols = {k: np.zeros(n, np.int8) for k in KINDS}
        whys = [""] * n
        for idx, (tr, lid, lab) in enumerate(zip(df.transcript, df.id, df.labeled)):
            if not lab:
                hold[idx] = -1
                for k in KINDS:
                    cat_cols[k][idx] = -1
                continue
            key = (tr, lid)
            m = marks.get(key)
            if m is not None:
                hold[idx] = 1
                ban[idx] = 1 if m["action"] == "ban" else 0
                whys[idx] = m["why"]
                for k in m["kinds"]:
                    if k in cat_cols:
                        cat_cols[k][idx] = 1
            elif key in unsure:
                hold[idx] = -1
                for k in KINDS:
                    cat_cols[k][idx] = -1
        df["hold"] = hold
        df["ban"] = ban
        for k in KINDS:
            df[k] = cat_cols[k]
        df["why"] = whys
        df = df.reset_index(drop=True)
        log.info(
            "batch %s: %s rows (%s labeled, %d/%d parts read), hold=1: %d (ban=%d, hold-only=%d), unsure/masked=%d",
            b, f"{len(df):,}", f"{int(df.labeled.sum()):,}", len(covered),
            len(T.part_files(folder)), int((hold == 1).sum()), int((ban == 1).sum()),
            int(((hold == 1) & (ban == 0)).sum()), int((hold == -1).sum()),
        )
        all_parts.append(df)

    if not all_parts:
        raise SystemExit("no batches had reads")
    full_df = pd.concat(all_parts, ignore_index=True)
    for col in ("batch", "transcript", "run", "id", "channel", "partner", "speaker", "account", "text", "raw_text", "part", "split", "why"):
        if col in full_df.columns:
            full_df[col] = full_df[col].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    full_df["run"] = full_df["batch"] + "/" + full_df["run"]
    out_path = cfg.path(cfg["dataset"]["table"])
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(pa.Table.from_pandas(full_df, preserve_index=False), out_path)
    summary = {}
    for sp, g in full_df[full_df.labeled].groupby("split"):
        summary[sp] = {
            "rows": int(len(g)),
            "hold_1": int((g.hold == 1).sum()),
            "ban_1": int((g.ban == 1).sum()),
            "hold_0": int((g.hold == 0).sum()),
            "masked": int((g.hold == -1).sum()),
            "kinds": {k: int((g[k] == 1).sum()) for k in KINDS},
        }
    write_text(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    log.info("wrote %s (%s rows):\n%s", out_path, f"{len(full_df):,}", json.dumps(summary, indent=2))
    return full_df


def main():
    p = argparse.ArgumentParser(description="Build line-label parquet from Codex reads")
    p.add_argument("--batches", nargs="+", default=["full", "dec", "old", "old2"])
    p.add_argument("--read-name", help="the read to merge (default: [read] name)")
    run("dataset", lambda cfg, args: build_tables(cfg, args.batches, args.read_name or cfg["read"]["name"]), p)


if __name__ == "__main__":
    main()
