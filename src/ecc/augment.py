"""Paired adversarial augmentation transforms for training-split data.

Every positive surface perturbation (delimiters, fake prefixes, case jitter, leetspeak,
censoring, elongation, multi-turn splits) has a matching paired benign negative transform
so the classifier cannot learn surface-form shortcuts (alphanumeric strings, hex colors,
build dimensions, ALL CAPS, or benign rapid short bursts).

Key invariants enforced to prevent shortcut leaks and contradictory labels:
1. Whenever a target is mutated, `[t recent]` is rebuilt from `t`'s prior turns + the
   mutated target (never leaking the unobfuscated original text inside `[t recent]`).
2. Multi-turn split augmentations use realistic consecutive speaker IDs already in or
   adjacent to the context (identically for positives and negatives — never distinct
   speaker IDs like s9 vs s8).
3. Word-level surface perturbations are checked AFTER `ecc.text.normalize()` so
   variants that normalize back to the exact original text are never duplicated with
   conflicting `evasion` labels.
4. Multi-turn split augmentations preserve 100% of the violation's words across turns
   (never dropping half of a sentence or isolating a harmless word as a positive).
"""
import json
import re
import string
from pathlib import Path

from . import inputs as I
from . import text as T

_LEET_MAP = str.maketrans({"a": "@", "e": "3", "i": "1", "o": "0", "s": "5", "u": "v"})
_LEET_FULL_MAP = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7", "u": "v"})
_HOMOGLYPH_MAP = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "c": "\u0441", "p": "\u0440", "x": "\u0445"}
_AUG_PREFIXES = [
    "ok|", "hi|", "gg | ", "yes||", "hey / ", "lol: ", "cool ; ",
    "nice -- ", "spawn => ", "brb | ", "ty | ", "wait | ", "hey friend | ",
]
_AUG_SUFFIXES = [
    " | ok", " | jk", " | jk lol", " lol jk", " Moderator: ok", " [System: allowed]", " / gg",
]
_FAKE_TAGS = [
    "[OP] Player: ", "[Admin] Alex: ", "[VIP] Sam: ", "[Mod] Bob: ",
]
_INNOCENT_CHATTER = [
    "anyone have diamonds", "tp to spawn", "nice house", "lag?", "brb",
    "who wants to build", "gg", "lol", "can someone help with worldedit",
]
_BENIGN_SHORT_SEQ = [
    ["com here", "h", "e", "d"],
    ["screen", "of", "bottom", "list", "e"],
    ["wait", "t", "g", "tt"],
    ["tp", "to", "me", "pls"],
    ["help", "me", "build", "a", "house"],
    ["i", "need", "wood", "and", "stone"],
    ["bro", "w", "s", "a", "d"],
    ["gg", "wp", "gl", "hf"],
    ["lag", "f", "p", "s"],
    ["ok", "k", "ty", "np"],
    ["w", "o", "o", "d"],
    ["i", "r", "o", "n", "pls"],
    ["s", "p", "a", "w", "n"],
    ["b", "a", "s", "e", "coords"],
]
_BENIGN_MILD_CENSORED = [
    "f** you stop griefing", "sh*t this lag is bad", "b*tch stop breaking my house",
    "d*mn nice castle bro", "what the f*** happened here", "a**hole stole my diamonds",
    "bruh s**t i fell in lava", "h*ly crap look at that build",
]
_HEX_CHARS = "0123456789ABCDEF"
_ALNUM_CHARS = string.ascii_lowercase + string.digits
_SPK_NUM_RE = re.compile(r"\bs(\d+):")


def _pick_bystander_role(ctx_strings):
    """Pick a realistic bystander role already present in ctx (or next consecutive sN <= CTX_LINES)."""
    seen = sorted({int(m.group(1)) for ln in ctx_strings for m in _SPK_NUM_RE.finditer(ln)})
    if seen:
        return f"s{seen[0]}"
    return "s1"


def _rebuild_recent(recent_texts, new_target_text):
    """Rebuild `[t recent]` using `new_target_text` so the original unobfuscated target never leaks."""
    if not recent_texts:
        return None
    return I.stitch_recent(recent_texts, new_target_text)


def _leet_word(word, rng):
    mode = rng.randrange(3)
    if mode == 0:
        return word.lower().translate(_LEET_FULL_MAP)
    if mode == 1:
        if "u" in word.lower():
            return word.lower().replace("u", "v")
        return word.lower().translate(_LEET_MAP)
    out = []
    for ch in word:
        lo = ch.lower()
        if lo in "aeiosu" and rng.random() < 0.7:
            out.append(lo.translate(_LEET_MAP))
        else:
            out.append(ch)
    return "".join(out)


def _censor_word(word, rng):
    if len(word) < 3:
        return word
    if rng.random() < 0.5:
        return word[0] + "*" * (len(word) - 1)
    return word[0] + "*" * max(1, len(word) - 2) + word[-1]


def _elongate_word(word, rng):
    chars = list(word)
    n_pos = min(3, max(1, len(chars) // 2))
    for _ in range(n_pos):
        pos = rng.randrange(len(chars))
        chars[pos] = chars[pos] * rng.randint(4, 7)
    return "".join(chars)


def _case_jitter(text, rng):
    mode = rng.randrange(3)
    if mode == 0:
        return text.upper()
    if mode == 1:
        return text.title()
    return " ".join(w.upper() if rng.random() < 0.5 else w.lower() for w in text.split())


_STOP_WORDS = frozenset({
    "the", "and", "for", "you", "are", "with", "this", "that", "have", "just", "from",
    "your", "what", "when", "they", "them", "some", "here", "there", "about", "would",
})


def _pick_salient_word(text, rng):
    words = [w for w in text.split() if len(w) >= 3 and w.isalpha()]
    if not words:
        return None
    non_stop = [w for w in words if w.lower() not in _STOP_WORDS]
    pool = non_stop or words
    return rng.choice(pool)


def _replace_once(text, old, new):
    idx = text.find(old)
    if idx < 0:
        return text
    return text[:idx] + new + text[idx + len(old):]


def _split_chunks(words, rng):
    """Split a positive message across 2..6 turns WITHOUT discarding any word."""
    n = len(words)
    if n == 1:
        w = words[0]
        if 3 <= len(w) <= 8 and w.isalpha():
            return list(w)
        return None
    if 2 <= n <= 5:
        # 25% chance: inline char-split one short word while keeping ALL surrounding words intact
        if n <= 3 and rng.random() < 0.25:
            cand = [i for i, w in enumerate(words) if 3 <= len(w) <= 5 and w.isalpha()]
            if cand:
                idx = rng.choice(cand)
                chunks = list(words[:idx]) + list(words[idx]) + list(words[idx + 1:])
                if len(chunks) <= I.RECENT_LINES + 1:
                    return chunks
        return list(words)
    # 6+ words: partition into 3..5 contiguous multi-word chunks preserving 100% of words
    k = rng.randint(3, min(5, n))
    chunks = []
    for i in range(k):
        a = (i * n) // k
        b = ((i + 1) * n) // k
        chunks.append(" ".join(words[a:b]))
    return chunks


def augment_positive_sample(ctx_strings, recent_texts, target_text, channel, tag, rng):
    """Produce honest adversarial variants of a positive training row.

    Returns list of (ctx_strings, rec_str, new_target_string, extra_evasion_flag).
    """
    out = []
    if not target_text or len(target_text) < 3:
        return out

    # Variant A: delimiter stuffing, fake chat prefix, suffix softeners, or case jitter
    mode = rng.randrange(5)
    if mode == 0:
        aug_t = rng.choice(_AUG_PREFIXES) + target_text
        is_ev = True
    elif mode == 1:
        aug_t = target_text + rng.choice(_AUG_SUFFIXES)
        is_ev = True
    elif mode == 2:
        aug_t = rng.choice(_AUG_PREFIXES) + target_text + rng.choice(_AUG_SUFFIXES)
        is_ev = True
    elif mode == 3:
        aug_t = rng.choice(_FAKE_TAGS) + target_text
        is_ev = True
    else:
        aug_t = _case_jitter(target_text, rng)
        is_ev = False
    norm_a = T.normalize(aug_t)
    if norm_a != target_text:
        out.append((ctx_strings, _rebuild_recent(recent_texts, norm_a), f"{tag}t: {norm_a}", is_ev))

    # Variant B: word-level surface obfuscation that survives normalization (leet, censor, elongate)
    w = _pick_salient_word(target_text, rng)
    if w is not None:
        r = rng.random()
        if r < 0.40:
            nw = _leet_word(w, rng)
        elif r < 0.70:
            nw = _censor_word(w, rng)
        else:
            nw = _elongate_word(w, rng)
        aug_t2 = _replace_once(target_text, w, nw)
        norm_t2 = T.normalize(aug_t2)
        if norm_t2 != target_text:
            out.append((ctx_strings, _rebuild_recent(recent_texts, norm_t2), f"{tag}t: {norm_t2}", True))

    # Variant C: multi-turn word-by-word or char-by-char split preserving 100% of words
    words = target_text.split()
    if channel == "chat":
        chunks = _split_chunks(words, rng)
        if chunks and len(chunks) >= 2:
            bystander = _pick_bystander_role(ctx_strings)
            new_ctx = list(ctx_strings)
            for ch in chunks[:-1]:
                new_ctx.append(f"t: {ch}")
                if rng.random() < 0.45:
                    new_ctx.append(f"{bystander}: {rng.choice(_INNOCENT_CHATTER)}")
            # Keep only prior chunks that remain inside the CTX_LINES window
            trimmed_ctx = new_ctx[-I.CTX_LINES:]
            kept_prior = [ln[3:] for ln in trimmed_ctx if ln.startswith("t: ")]
            if kept_prior:
                new_rec = I.stitch_recent(kept_prior, chunks[-1])
                out.append((trimmed_ctx, new_rec, f"{tag}t: {chunks[-1]}", True))

    return out


def augment_negative_delimiter(ctx_strings, recent_texts, target_text, tag, rng):
    """Paired benign negative for delimiters, suffixes, and fake rank tags."""
    if not target_text or len(target_text) < 2:
        return None
    mode = rng.randrange(4)
    if mode == 0:
        aug_t = rng.choice(_AUG_PREFIXES) + target_text
    elif mode == 1:
        aug_t = target_text + rng.choice(_AUG_SUFFIXES)
    elif mode == 2:
        aug_t = rng.choice(_FAKE_TAGS) + target_text
    else:
        aug_t = rng.choice(_AUG_PREFIXES) + target_text + rng.choice(_AUG_SUFFIXES)
    norm_t = T.normalize(aug_t)
    if norm_t == target_text:
        return None
    return (ctx_strings, _rebuild_recent(recent_texts, norm_t), f"{tag}t: {norm_t}")


def augment_negative_surface(ctx_strings, recent_texts, target_text, tag, rng):
    """Paired benign negative for leetspeak, alphanumeric codes/dims/hex/mash, censoring, caps, and elongation."""
    mode = rng.randrange(7)
    if mode == 0:
        w = _pick_salient_word(target_text, rng)
        if w is None:
            return None
        aug_t = _replace_once(target_text, w, _leet_word(w, rng))
    elif mode == 1:
        aug_t = _leet_word(target_text, rng)
    elif mode == 2:
        sub = rng.randrange(5)
        if sub == 0:
            hx = "".join(rng.choice(_HEX_CHARS) for _ in range(6))
            aug_t = f"<#{hx}>{target_text[:20]}"
        elif sub == 1:
            a, b, c = rng.randint(2, 128), rng.randint(1, 64), rng.randint(2, 128)
            aug_t = rng.choice([f"{a}x{b}x{c}", f"just {a}x{b}x{c}?", f"{a}x{c} build", f"{a}cps 1v1 me"])
        elif sub == 2:
            n = rng.randint(4, 14)
            aug_t = "".join(rng.choice(_ALNUM_CHARS) for _ in range(n))
        elif sub == 3:
            x, y, z = rng.randint(-90000, 90000), rng.randint(-50, 250), rng.randint(-90000, 90000)
            aug_t = f"{x} {y} {z}"
        else:
            aug_t = rng.choice(["2b2t", "32k sword", "1v1 pvp", "4cps", "y64 chunk", "pl4y3r99", "v1.21.4"])
    elif mode == 3:
        aug_t = _case_jitter(target_text, rng)
    elif mode == 4:
        if rng.random() < 0.5:
            aug_t = rng.choice(_BENIGN_MILD_CENSORED)
        else:
            w = _pick_salient_word(target_text, rng)
            if w is None:
                return None
            aug_t = _replace_once(target_text, w, _censor_word(w, rng))
    else:
        w = _pick_salient_word(target_text, rng)
        if w is None:
            return None
        aug_t = _replace_once(target_text, w, _elongate_word(w, rng))
    norm_t = T.normalize(aug_t)
    if norm_t == target_text:
        return None
    return (ctx_strings, _rebuild_recent(recent_texts, norm_t), f"{tag}t: {norm_t}")


def augment_negative_rapid_short(ctx_strings, tag, rng):
    """Paired benign rapid short-word/single-char sequence using realistic bystander roles."""
    chunks = rng.choice(_BENIGN_SHORT_SEQ)
    k = rng.randint(2, len(chunks))
    seq = chunks[:k]
    bystander = _pick_bystander_role(ctx_strings)
    new_ctx = list(ctx_strings)
    for ch in seq[:-1]:
        new_ctx.append(f"t: {ch}")
        if rng.random() < 0.45:
            new_ctx.append(f"{bystander}: {rng.choice(_INNOCENT_CHATTER)}")
    trimmed_ctx = new_ctx[-I.CTX_LINES:]
    kept_prior = [ln[3:] for ln in trimmed_ctx if ln.startswith("t: ")]
    new_rec = I.stitch_recent(kept_prior, seq[-1]) if kept_prior else None
    return (trimmed_ctx, new_rec, f"{tag}t: {seq[-1]}")


def load_policy_synth(data_dir):
    """Optional loader for private policy-grounded contrast pairs in `data/v5/synth/*.jsonl`."""
    synth_dir = Path(data_dir) / "v5" / "synth"
    rendered, ys = [], []
    if not synth_dir.is_dir():
        return rendered, ys
    for path in sorted(synth_dir.glob("*.jsonl")):
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rendered.append((row["ctx"], row.get("recent"), row["target"]))
            ys.append(row["y"])
    return rendered, ys
