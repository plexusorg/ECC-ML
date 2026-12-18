"""Policy-faithful Codex line labeler (`uv run read`).

Reads transcript parts from a batch and writes validated line-level labels
(`action`: ban|hold, `kinds`: sexual|grooming|off_contact|evasion|context_risk) into
`<batch>/reads/<read_name>/<part>.json` under [transcript] batches.
"""
import argparse
import json
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import inputs as I
from . import transcript as T
from .core import log, run, write_text

KINDS = tuple(I.CATEGORIES)
ACTIONS = ("ban", "hold")
LIMIT_RE = re.compile(r"rate.?limit|usage limit|too many requests|429|at capacity|try again (in|later)", re.I)
FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*)\n```\s*$", re.S)


def batch_folder(cfg, batch):
    folder = T.batch_dir(cfg, batch)
    if (folder / "manifest.json").exists():
        return folder
    raise SystemExit(f"batch {batch!r} not found in {folder.parent}")


def load_question(path):
    text = Path(path).read_text(encoding="utf-8")
    parts = text.split("## Question", 1)[1].split("## Answer format", 1)
    q = parts[0].split("\n", 1)[1].strip()
    fmt = parts[1].split("## For whoever runs", 1)[0].strip()
    return f"# Question\n\n{q}\n\n# Answer format\n\n{fmt}"


def validate_answer(raw, part_text):
    raw = raw.strip()
    m = FENCE_RE.match(raw)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except Exception as e:
        return None, f"not JSON: {e}"
    if not isinstance(obj, dict):
        return None, "not an object"
    for k in ("lines", "unsure"):
        if not isinstance(obj.get(k), list):
            return None, f"{k} missing or not a list"
    ids = set(re.findall(r"^([LR]\d+) ", part_text, re.M))
    clean_lines = []
    for e in obj["lines"]:
        if not isinstance(e, dict) or e.get("id") not in ids:
            return None, f"line id not in part: {e}"
        if e.get("action") not in ACTIONS:
            return None, f"bad action: {e.get('action')}"
        kinds = e.get("kinds")
        if not isinstance(kinds, list) or not kinds or any(k not in KINDS for k in kinds):
            return None, f"bad kinds: {kinds}"
        clean_lines.append({
            "id": e["id"],
            "action": e["action"],
            "kinds": list(dict.fromkeys(kinds)),
            "why": str(e.get("why") or "")[:160],
        })
    clean_unsure = []
    for e in obj["unsure"]:
        if not isinstance(e, dict) or e.get("id") not in ids:
            return None, f"unsure id not in part: {e}"
        clean_unsure.append({"id": e["id"], "why": str(e.get("why") or "")[:160]})
    return {"lines": clean_lines, "unsure": clean_unsure}, None


def _is_valid_saved(json_path, part_path):
    if not json_path.exists():
        return False
    obj, _why = validate_answer(json_path.read_text(encoding="utf-8"), part_path.read_text(encoding="utf-8"))
    return obj is not None


def codex_cmd(exe, model, effort, work, last):
    return [
        exe, "exec", "--skip-git-repo-check", "--ephemeral", "--json",
        "--ignore-user-config", "--ignore-rules",
        "-m", model, "-c", f'model_reasoning_effort="{effort}"',
        "--sandbox", "read-only", "-C", str(work), "-o", str(last), "-",
    ]


def body(cfg, args):
    folder = batch_folder(cfg, args.batch)
    manifest = T.load_manifest(folder)
    read_name = args.read_name or cfg["read"]["name"]
    head = load_question(args.question or cfg.path(cfg["read"]["question"]))
    out_dir = folder / "reads" / read_name
    parts = T.part_files(folder)
    if args.parts:
        want = set(args.parts.split(","))
        parts = [p for p in parts if p.stem in want]
    if args.parts_file:
        want = {ln.strip() for ln in Path(args.parts_file).read_text(encoding="utf-8").splitlines() if ln.strip()}
        parts = [p for p in parts if p.stem in want]
    todo = [p for p in parts if not _is_valid_saved(out_dir / f"{p.stem}.json", p)]
    if args.limit:
        todo = todo[:args.limit]
    log.info("read %s/%s: %d total parts, %d todo, parallel=%d, model=%s (%s)",
             args.batch, read_name, len(parts), len(todo), args.parallel, args.model, args.effort)
    if not todo:
        log.info("nothing to do")
        return
    exe = shutil.which("codex")
    if exe is None:
        raise SystemExit("codex CLI not found")
    checker = T.Checker(cfg, manifest)
    runs = cfg.work / "read" / f"{args.batch}-{read_name}"
    (out_dir / "invalid").mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    pause_until = [0.0]
    limited_run = [0]
    counts = {"ok": 0, "invalid": 0, "refused": 0, "limited": 0, "gave_up": 0, "marked_lines": 0}
    t_all = time.perf_counter()

    def note(rec):
        with lock:
            with open(out_dir / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def one(part):
        text = part.read_text(encoding="utf-8")
        problems, _ = checker.part(part.name, text)
        if problems:
            log.warning("%s: refused by security check (%s)", part.stem, problems[0])
            with lock:
                counts["refused"] += 1
            return
        prompt = head + "\n\n# Dossier part\n\n" + text
        work = runs / part.stem
        last = runs / f"{part.stem}.last.txt"
        cmd = codex_cmd(exe, args.model, args.effort, work, last)
        for attempt in range(1, args.tries + 1):
            with lock:
                if limited_run[0] >= args.stop_after:
                    counts["limited"] += 1
                    return
                wait = pause_until[0] - time.time()
            if wait > 0:
                time.sleep(wait)
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True, exist_ok=True)
            last.unlink(missing_ok=True)
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", timeout=args.timeout)
                secs = time.time() - t0
                answer = last.read_text(encoding="utf-8") if last.exists() else ""
                limited = proc.returncode != 0 and bool(LIMIT_RE.search(proc.stdout + proc.stderr))
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                secs = time.time() - t0
                answer = ""
                limited = False
                rc = -1
            with lock:
                limited_run[0] = limited_run[0] + 1 if limited else 0
                if limited:
                    pause_until[0] = max(pause_until[0], time.time() + 120 * attempt)
            if rc == 0:
                obj, why = validate_answer(answer, text)
            else:
                obj, why = None, f"exit {rc}"
            note({"part": part.stem, "attempt": attempt, "seconds": round(secs, 1), "exit": rc,
                  "limited": limited, "invalid": why, "n_lines": len(obj["lines"]) if obj else None})
            if obj is not None:
                write_text(out_dir / f"{part.stem}.json", json.dumps(obj, indent=1) + "\n")
                shutil.rmtree(work, ignore_errors=True)
                last.unlink(missing_ok=True)
                with lock:
                    counts["ok"] += 1
                    counts["marked_lines"] += len(obj["lines"])
                    done = counts["ok"] + counts["gave_up"] + counts["refused"]
                    if done % 10 == 0 or done == len(todo) or len(todo) <= 10:
                        elapsed = time.perf_counter() - t_all
                        rate = done / max(elapsed, 0.1)
                        eta = (len(todo) - done) / max(rate, 1e-6) / 60
                        log.info("progress %d/%d ok=%d marked=%d (%.1f parts/min, ETA %.1f min) last=%s (%d marks, %.0fs)",
                                 done, len(todo), counts["ok"], counts["marked_lines"], rate * 60, eta,
                                 part.stem, len(obj["lines"]), secs)
                return
            write_text(out_dir / "invalid" / f"{part.stem}.try{attempt}.txt", f"{why}\n---\n{answer}")
            log.warning("%s: try %d invalid (%s)", part.stem, attempt, str(why)[:160])
            with lock:
                counts["invalid"] += 1
        with lock:
            counts["gave_up"] += 1

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(one, todo))
    log.info("done: %s in %.1f min", json.dumps(counts), (time.perf_counter() - t_all) / 60)
    if counts["limited"]:
        raise SystemExit("stopped on usage limit; rerun to resume")
    if counts["refused"] or counts["gave_up"]:
        raise SystemExit(f"incomplete read: refused={counts['refused']}, gave_up={counts['gave_up']}")


def main():
    p = argparse.ArgumentParser(description="Policy-faithful Codex line labeler")
    p.add_argument("batch", help="the batch: a folder under [transcript] batches")
    p.add_argument("read_name", nargs="?", help="the read to write (default: [read] name)")
    p.add_argument("--question", help="the question file (default: [read] question)")
    p.add_argument("--model", default="gpt-6.1-sol")
    p.add_argument("--effort", default="medium")
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--parts", default="")
    p.add_argument("--parts-file", default="")
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--stop-after", type=int, default=8)
    run("read", body, p)


if __name__ == "__main__":
    main()
