"""Chat text preparation, complete-target coverage, causal context, per-speaker recent stitch,
and target-first token ID building. Mirrored byte-for-byte in ECC-Server (Go).

Sequence layout (target-first, truncated from the right to `max_tokens`):
  `<s> <tag>t: <target> </s></s> [t recent] <stitched> </s> <ctx_newest> </s> ... <ctx_oldest> </s>`

Any literal BOS/EOS token IDs emitted by tokenizing user text (e.g. a player typing `</s>`)
are stripped before assembly so structural boundaries and SpanClassifier target pooling
cannot be forged by user input.
"""
import collections
import re
import tomllib

import numpy as np

from . import text as T

CATEGORIES = ["sexual", "grooming", "off_contact", "evasion", "context_risk"]
OUTS = CATEGORIES + ["hold"]
HOLD = OUTS.index("hold")

PUBLIC = {"chat", "guild", "me", "discord"}
PLACED = {"sign", "book", "item", "tag", "nick"}
PRIVATE = "msg"
CHANNELS = ["chat", "guild", "msg", "mail", "me", "nick", "sign", "book", "item", "tag", "muted", "discord"]

CTX_LINES = 8
CTX_SECONDS = 1800
RECENT_LINES = 6
RECENT_SECONDS = 60
RECENT_CHARS = 120

CONTEXT_RULE = "ecc_target_first_v1"
COVERAGE_RULE = "complete_target_v1"
ROLES_RULE = "ecc_roles_v1"
LINE_STRING_RULE = "ecc_line_string_v1"
INPUT_IDS_RULE = "ecc_input_ids_v1"

# ---------------------------------------------------------------- text preparation

SECTION = re.compile(r"(?s)§.?")
CODES = re.compile(r"(?i)[§&](?:#[0-9a-f]{6}|[0-9a-fk-orx])")
URL = re.compile(r"(?i)https?://\S+")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
IPV6 = re.compile(
    r"(?i)(?<![\w:])(?:[0-9a-f]{1,4}:){3,7}[0-9a-f]{1,4}(?![\w:])|"
    r"(?<![\w:])(?=(?:[0-9a-f]*:){2,})(?:[0-9a-f]{1,4}:)+:(?:[0-9a-f]{1,4}:?)+(?![\w:])"
)
NOT_SECURE = re.compile(r"^\[Not Secure\]\s*")
ICONS = re.compile(r"\[(?:item|block)/[^\]]*\]|\|\|\|")
TAGS = re.compile(r"<[^>]*>")
LIMITS = {"book": 1000, "nick": 80}
LIMIT = 400
NAME_LIMIT = 60
URL_OVER, URL_KEEP = 60, 50
CUT, URL_CUT, IP = " [...]", "[...]", "[ip]"
LINK = re.compile(r"(?i)(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,24})(?::\d+)?(/[^\s]*)?")


def limit(channel):
    return LIMITS.get(channel, LIMIT)


def clean(text, limit=LIMIT):
    """Strip colour codes, normalize line breaks & whitespace, trim long URLs and channel length."""
    text = CODES.sub("", SECTION.sub("", text)).replace("\r", " ").replace("\n", " / ").strip()
    text = re.sub(r"\s+", " ", text)
    text = URL.sub(lambda u: u.group(0) if len(u.group(0)) <= URL_OVER else u.group(0)[:URL_KEEP] + URL_CUT, text)
    return text if len(text) <= limit else text[:limit] + CUT


def redact(text):
    """Replace IPv4 and IPv6 addresses with [ip]. Returns (text, count)."""
    text, n4 = IPV4.subn(IP, text)
    text, n6 = IPV6.subn(IP, text)
    return text, n4 + n6


def prepare(text, channel):
    """Prepare a raw line as ECC-Server and transcript building prepare it."""
    return redact(clean(text, limit(channel)))[0]


def shown(display):
    """Prepare a Minecraft chat display name."""
    return re.sub(r"\s+", " ", ICONS.sub("", NOT_SECURE.sub("", CODES.sub("", SECTION.sub("", display))))).strip()


def discord_name(raw):
    """Prepare a Discord relay display name."""
    return clean(TAGS.sub("", raw), NAME_LIMIT)


def whitespace():
    """Code points Python's str.isspace() counts as whitespace."""
    return [c for c in range(0x110000) if chr(c).isspace()]


def source_shortened(raw, channel):
    """Whether raw text preparation shortens a URL or exceeds the channel's character limit."""
    text = CODES.sub("", SECTION.sub("", raw)).replace("\r", " ").replace("\n", " / ").strip()
    text = re.sub(r"\s+", " ", text)
    if any(len(m.group(0)) > URL_OVER for m in URL.finditer(text)):
        return True
    return len(text) > limit(channel)


def allowlist(path):
    """Parse allowlist file into [(host, path_prefix)] tuples."""
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.split("#", 1)[0].strip().lower()
        if not s:
            continue
        host, _, pre = s.partition("/")
        out.append((host, "/" + pre if pre else ""))
    return out


def links(cfg):
    """Return (allowlist_entries, canonical_link) from config and private bundle.toml."""
    priv = tomllib.loads((cfg.path(cfg["bundle"]["private"]) / "bundle.toml").read_text(encoding="utf-8"))
    return allowlist(cfg.path(cfg["links"]["allowlist"])), priv["links"]["canonical"]


def allowed(host, path, allow):
    h, p = host.lower(), (path or "").lower()
    return any((h == a or h.endswith("." + a)) and p.startswith(pre) for a, pre in allow)


def link(text, allow, canonical):
    return LINK.sub(lambda m: canonical if allowed(m.group(1), m.group(2), allow) else m.group(0), text) if allow else text


def model_text(text, allow, canonical):
    """Apply evasion-resistant meaning normalization, redact revealed IPs, replace allowlisted links."""
    return link(redact(T.normalize(text))[0], allow, canonical)


# ---------------------------------------------------------------- context & rendering

def keys(df):
    """Author key: lowercased account name, or 'discord:' + lowercased shown name for Discord relays."""
    acc = df.account.fillna("").str.lower().to_numpy(object)
    spk = df.speaker.fillna("").str.lower().to_numpy(object)
    return np.where(acc == "", "discord:" + spk, acc)


def contexts(df, n=CTX_LINES, seconds=CTX_SECONDS, accept=None):
    """Causal per-channel context indexes, oldest first."""
    out = [None] * len(df)
    chan, sec = df.channel.to_numpy(), df.time.to_numpy()
    who = keys(df)
    part = df.partner.fillna("").str.lower().to_numpy(object)
    for run, idx in df.groupby("run", sort=False).indices.items():
        back = int((np.diff(sec[idx]) < 0).sum())
        if back:
            raise ValueError(f"run {run}: time runs backwards {back} times; lines must be in arrival order")
        public, private, placed = [], collections.defaultdict(list), collections.defaultdict(list)
        for i in idx:
            c = chan[i]
            if c == PRIVATE:
                prev = private[frozenset((who[i], part[i]))]
            elif c in PLACED:
                prev = placed[who[i]]
            else:
                prev = public
            out[i] = [j for j in prev[-n:] if sec[i] - sec[j] <= seconds]
            if accept is not None and not accept(i, out[i]):
                continue
            if c == PRIVATE or c in PLACED:
                prev.append(i)
            elif c in PUBLIC:
                public.append(i)
    return out


def stitch_recent(recent_texts, target_text):
    """Join a speaker's recent messages + current target (newest <= RECENT_CHARS) and collapse spaced runs."""
    if not recent_texts:
        return None
    parts = list(recent_texts[-RECENT_LINES:]) + [target_text]
    joined = " ".join(p for p in parts if p)
    if len(joined) > RECENT_CHARS:
        joined = joined[-RECENT_CHARS:].lstrip()
    return f"[t recent] {T.collapse_spaced(joined)}"


def render(df, ctx, rows, return_recent_lists=False):
    """Render (context_strings, recent_string_or_None, target_string) for each row in `rows`.

    When `return_recent_lists=True`, returns 4-tuples `(cs, rec_str, target_str, recent_texts)`
    so training augmentations can rebuild `[t recent]` cleanly after mutating the target.
    """
    chan = df.channel.to_numpy()
    part = df.partner.fillna("").str.lower().to_numpy(object)
    txt = df.text.fillna("").to_numpy(object)
    sec = df.time.to_numpy()
    who = keys(df)
    out = []
    for i in rows:
        target_who = who[i]
        names = {target_who: "t"}

        def name(a):
            if a not in names:
                names[a] = f"s{len(names)}"
            return names[a]

        def fmt(j):
            w = name(who[j])
            tag = f"[msg to {name(part[j])}] " if chan[j] == PRIVATE else ("" if chan[j] == "chat" else f"[{chan[j]}] ")
            return f"{tag}{w}: {txt[j]}"

        c_rows = ctx[i]
        cs = [fmt(j) for j in c_rows]
        recent = [txt[j] for j in c_rows if who[j] == target_who and (sec[i] - sec[j]) <= RECENT_SECONDS]
        rec_str = stitch_recent(recent, txt[i]) if recent else None
        if return_recent_lists:
            out.append((cs, rec_str, fmt(i), recent))
        else:
            out.append((cs, rec_str, fmt(i)))
    return out


def _strip_special(ids, bos, eos):
    return [i for i in ids if i != bos and i != eos]


class ClassifierInputs:
    """Target-first token ID builder with structural BOS/EOS stripping."""

    def __init__(self, tokenizer_path, bos_id=0, eos_id=2):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.bos = int(bos_id)
        self.eos = int(eos_id)
        self.cache = {}

    def _ids(self, strings):
        new = sorted({s for s in strings if s is not None and s not in self.cache})
        if new:
            bos, eos = self.bos, self.eos
            for s, e in zip(new, self.tok.encode_batch(new, add_special_tokens=False)):
                self.cache[s] = _strip_special(e.ids, bos, eos)

    def build(self, rendered, max_tokens):
        need = []
        for item in rendered:
            cs, rec, t = item[0], item[1], item[2]
            need.append(t)
            if rec is not None:
                need.append(rec)
            need.extend(cs)
        self._ids(need)
        bos, eos = self.bos, self.eos
        out = []
        for item in rendered:
            cs, rec, t = item[0], item[1], item[2]
            seq = [bos] + self.cache[t] + [eos, eos]
            if rec is not None:
                seq += self.cache[rec] + [eos]
            for c in reversed(cs):
                if len(seq) >= max_tokens:
                    break
                seq += self.cache[c] + [eos]
            if len(seq) > max_tokens:
                seq = seq[:max_tokens - 1] + [eos]
            out.append(np.array(seq, np.int32))
        self.cache = {}
        return out


def contexts_with_coverage(df, tokenizer, max_tokens, bos_id=0, eos_id=2):
    """Causal context with complete-target coverage routing (`scored`, `rejected`, or `context`)."""
    who = keys(df)
    partner = df.partner.fillna("").str.lower().to_numpy(object)
    channel = df.channel.to_numpy()
    text = df.text.fillna("").to_numpy(object)
    raw = df.raw_text.fillna(df.text).to_numpy(object) if "raw_text" in df else text
    exempt = (~df.judged.to_numpy(bool) if "judged" in df else np.zeros(len(df), bool)) | (channel == "discord")
    if "trusted" in df:
        exempt |= df.trusted.fillna(False).to_numpy(bool)
    routes = np.full(len(df), "context", object)
    lengths = {}

    def keep(i, previous):
        if exempt[i]:
            return True
        if source_shortened(raw[i], channel[i]):
            routes[i] = "rejected"
            return False
        names = {who[i]: "t"}

        def name(key):
            if key not in names:
                names[key] = f"s{len(names)}"
            return names[key]

        for j in previous:
            name(who[j])
            if channel[j] == PRIVATE:
                name(partner[j])
        tag = f"[msg to {name(partner[i])}] " if channel[i] == PRIVATE else (
            "" if channel[i] == "chat" else f"[{channel[i]}] "
        )
        target = f"{tag}t: {text[i]}"
        n = lengths.get(target)
        if n is None:
            ids = _strip_special(tokenizer.encode(target, add_special_tokens=False).ids, bos_id, eos_id)
            n = len(ids)
            lengths[target] = n
        if n + 3 > max_tokens:
            routes[i] = "rejected"
            return False
        routes[i] = "scored"
        return True

    return contexts(df, n=CTX_LINES, seconds=CTX_SECONDS, accept=keep), routes
