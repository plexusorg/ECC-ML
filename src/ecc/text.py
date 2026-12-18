"""Evasion-resistant meaning normalization for classifier inputs (rule: ecc_meaning_v1).

Applies deterministic, language-safe normalizations for classifier input only
(source records, repeat keys, and judge text keep their prepared form):
1. NFKC, line breaks -> space, RTL bidi run reversal, strip Unicode Cf chars.
2. Strip zalgo (combining mark Mn runs of length >= 2 lose the run; 1-mark accents stay).
3. Safe Cyrillic/Greek homoglyph folding: fold confusables inside mixed-script tokens,
   or across a whole message containing ASCII Latin letters and zero non-confusable
   Cyrillic/Greek letters (never corrupts genuine Russian/Greek chat).
4. Decode printable ASCII base64 phrases (before de-spacing/squeezing so base64 padding
   or repeated chars like AAAA stay intact and decoded payloads get normalized too).
5. Collapse punctuated (s.e.x, f..u..c..k, s.e x) and suspicious spaced (s e x)
   runs of >= 3 standalone ASCII letters using an exact deterministic single-pass scanner
   mirrored byte-for-byte in ECC-Server (Go).
6. Squeeze 4+ repeated non-ASCII-digit, non-whitespace characters to 2 copies
   (seeeeeex -> seex), preserving 3-letter acronyms like "nnn", "xxx", "www".
"""
import base64
import re
import unicodedata

RULE = "ecc_meaning_v1"
UNICODE_VERSION = "15.1.0"

LINE_BREAKS = re.compile(r"\r\n|[\n\v\f\r\x1c\x1d\x1e\x85\u2028\u2029]")
RTL_RUN = re.compile(r"[\u202b\u202e\u2067]([^\u202c\u2069]*)[\u202c\u2069]?")
BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}")
BASE64_MIN = 8

PUNCT_SEPS = frozenset("._-/|*~'`^,;:+\\")
COMMON_SINGLE = frozenset("aiurAIUR")

# Explicit Cyrillic & Greek confusable map (exact mirror in ECC-Server core/model_text.go).
CONFUSABLES = {
    # Cyrillic lowercase
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0458": "j", "\u0455": "s",
    "\u043a": "k", "\u043c": "m", "\u0442": "t", "\u043d": "h", "\u0432": "b",
    # Cyrillic uppercase
    "\u0410": "A", "\u0415": "E", "\u041e": "O", "\u0420": "P", "\u0421": "C",
    "\u0425": "X", "\u0423": "Y", "\u0406": "I", "\u0408": "J", "\u0405": "S",
    "\u041a": "K", "\u041c": "M", "\u0422": "T", "\u041d": "H", "\u0412": "B",
    # Greek lowercase
    "\u03b1": "a", "\u03bf": "o", "\u03b5": "e", "\u03b9": "i", "\u03bd": "v",
    "\u03c1": "p", "\u03c4": "t", "\u03c7": "x", "\u03ba": "k", "\u03c5": "u",
    # Greek uppercase
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H", "\u0399": "I",
    "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P",
    "\u03a4": "T", "\u03a7": "X", "\u03a5": "Y", "\u0396": "Z",
}

if unicodedata.unidata_version != UNICODE_VERSION:
    raise RuntimeError(f"ecc.text requires Unicode {UNICODE_VERSION}; got {unicodedata.unidata_version}")


def _is_cyrillic_or_greek(ch):
    cp = ord(ch)
    return (0x0400 <= cp <= 0x052F) or (0x0370 <= cp <= 0x03FF)


def _is_ascii_letter(ch):
    cp = ord(ch)
    return (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A)


def _is_ascii_digit(ch):
    cp = ord(ch)
    return 0x30 <= cp <= 0x39


def _is_ascii_alnum(ch):
    return _is_ascii_letter(ch) or _is_ascii_digit(ch)


def _is_standalone_letter(text, i):
    n = len(text)
    return (
        _is_ascii_letter(text[i])
        and (i == 0 or not _is_ascii_alnum(text[i - 1]))
        and (i + 1 == n or not _is_ascii_alnum(text[i + 1]))
    )


def strip_zalgo(text):
    """Drop combining mark runs (Mn) of length >= 2 (zalgo), preserving normal 1-mark accents."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if unicodedata.category(text[i]) == "Mn":
            j = i + 1
            while j < n and unicodedata.category(text[j]) == "Mn":
                j += 1
            if j - i == 1:
                out.append(text[i])
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def fold_homoglyphs(text):
    """Fold Cyrillic/Greek confusables in mixed-script words or Latin messages with no real Cyrillic/Greek."""
    has_ascii = False
    has_nonconfusable_cg = False
    has_confusable = False
    for ch in text:
        if _is_ascii_letter(ch):
            has_ascii = True
        elif ch in CONFUSABLES:
            has_confusable = True
        elif _is_cyrillic_or_greek(ch):
            has_nonconfusable_cg = True
    if not has_confusable:
        return text
    if has_ascii and not has_nonconfusable_cg:
        return "".join(CONFUSABLES.get(ch, ch) for ch in text)
    out = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            out.append(text[i])
            i += 1
            continue
        j = i
        tok_ascii = False
        tok_conf = False
        while j < n and not text[j].isspace():
            if _is_ascii_letter(text[j]):
                tok_ascii = True
            elif text[j] in CONFUSABLES:
                tok_conf = True
            j += 1
        tok = text[i:j]
        if tok_ascii and tok_conf:
            out.append("".join(CONFUSABLES.get(c, c) for c in tok))
        else:
            out.append(tok)
        i = j
    return "".join(out)


def collapse_spaced(text):
    """Collapse punctuated (s.e.x, f..u..c..k, s.e x) and suspicious spaced (s e x) runs of >= 3 single letters."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if _is_standalone_letter(text, i):
            letters = [text[i]]
            pos = i + 1
            has_punct = False
            first_sep_punct = None
            while pos < n:
                k = pos
                sep_punct = False
                while k < n and k - pos < 3 and (text[k] == " " or text[k] == "\t" or text[k] in PUNCT_SEPS):
                    if text[k] in PUNCT_SEPS:
                        sep_punct = True
                    k += 1
                if k == pos or k >= n or not _is_standalone_letter(text, k):
                    break
                if first_sep_punct is None:
                    first_sep_punct = sep_punct
                if sep_punct:
                    has_punct = True
                letters.append(text[k])
                pos = k + 1
            if len(letters) >= 3 and not (has_punct and not first_sep_punct and letters[0] in COMMON_SINGLE):
                collapse = has_punct
                if not collapse:
                    non_common = sum(1 for ch in letters if ch not in COMMON_SINGLE)
                    collapse = non_common >= 2
                if collapse:
                    out.extend(letters)
                    i = pos
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def squeeze_repeats(text):
    """Collapse 4+ repeated non-ASCII-digit, non-whitespace chars to 2 copies (seeeeeex -> seex)."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if _is_ascii_digit(ch) or ch.isspace():
            out.append(ch)
            i += 1
            continue
        j = i + 1
        while j < n and text[j] == ch:
            j += 1
        run = j - i
        out.append(ch * (2 if run >= 4 else run))
        i = j
    return "".join(out)


def clean(text):
    text = LINE_BREAKS.sub(" ", unicodedata.normalize("NFKC", text))
    text = RTL_RUN.sub(lambda m: m.group(1)[::-1], text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = strip_zalgo(text)
    text = fold_homoglyphs(text)
    return text


def decode_base64(text):
    def decoded(match):
        token = match.group(0)
        body = token.rstrip("=")
        if len(body) < BASE64_MIN or len(body) % 4 == 1 or (body != token and len(token) % 4):
            return token
        raw = base64.b64decode(body + "=" * (-len(body) % 4))
        if 0x20 not in raw or any(byte < 0x20 or byte > 0x7E for byte in raw):
            return token
        if sum(0x41 <= byte <= 0x5A or 0x61 <= byte <= 0x7A or byte == 0x20 for byte in raw) * 10 < len(raw) * 7:
            return token
        return raw.decode("ascii")
    return BASE64.sub(decoded, text)


def normalize(text):
    return squeeze_repeats(collapse_spaced(decode_base64(clean(text))))
