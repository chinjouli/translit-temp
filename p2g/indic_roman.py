"""Indic spelling -> casual English romanization (rahi, raahi, ainak, kidhar).

Each akshara is romanized by indic_transliteration's ITRANS, then lowercased the
casual way (A = aa, T = t, Sh = sh). An inherent vowel is written only where the
source's epitran keeps it (its schwa deletion: कमरा = kəmraː -> kamraa, ऐनक = ainak).
Tamil is not here: the library voices Tamil consonants (தமிழ் = dhamizh).
"""

import re
import unicodedata

from indic_transliteration.sanscript import transliterate

from alphabet import _kind
from phones import is_vowel, segments
from source import to_ipa

SCHEME = {"Deva": "devanagari", "Beng": "bengali", "Guru": "gurmukhi",
          "Gujr": "gujarati", "Orya": "oriya", "Telu": "telugu", "Knda": "kannada",
          "Mlym": "malayalam", "Sinh": "sinhala"}
CASUAL = [("aॉ", "o"), ("aॅ", "e"), ("RRi", "ri"), ("RRI", "ri"), ("LLi", "li"),
          ("kSh", "ksh"), ("j~n", "gy"), ("~N", "n"), ("~n", "n"), (".Dh", "rh"),
          (".D", "r"), (".N", "n"), (".c", "e"),
          ("Ch", "chh"), ("Sh", "sh"), ("A", "aa"), ("I", "ii"), ("U", "uu"),
          ("è", "e"), ("ò", "o"), ("E", "e"), ("O", "o"), ("H", "h"), ("n2", "n"),
          ("ॉ", "o"), ("ऑ", "o"), ("ॅ", "e"), ("ऍ", "e")]
NASALS = set("nmŋɲɳ")
SHORT = {"Beng"}  # no length or v in casual Bengali: amar, bangla
FINAL_M = {"Telu", "Knda", "Mlym"}  # final anusvara is m: malayalam


def groups(word):
    """Aksharas: a consonant (+ nukta, vowel sign or virama, marks), a vowel letter
    (+ marks), or another character."""
    out = []
    for c in word:
        kind = _kind(c)
        attach = kind in ("sign", "virama", "nukta", "mark")
        if out and attach and out[-1][0] != "other":
            out[-1][1] += c
        else:
            out.append([kind if kind in ("consonant", "vowel") else "other", c])
    return out


def kept_vowels(code, groups_):
    """Per consonant group with an inherent vowel: does epitran's IPA keep it?
    Walk the IPA consonant by consonant; the inherent vowel is kept (as its IPA
    vowel, else None) if a vowel follows the consonant. None if the walk fails."""
    segs = segments(to_ipa(code, "".join(g for _, g in groups_)))
    pos, kept = 0, []
    for kind, g in groups_:
        if kind != "consonant":
            continue
        while pos < len(segs) and is_vowel(segs[pos]):
            pos += 1
        if pos == len(segs):
            return None
        pos += 1
        if not any(_kind(c) in ("sign", "virama") for c in g):
            kept.append(segs[pos] if pos < len(segs) and is_vowel(segs[pos]) else None)
        if any(_kind(c) == "mark" for c in g):  # anusvara: n m ŋ after the vowel
            nxt = pos + (pos < len(segs) and is_vowel(segs[pos]))
            pos = nxt + (nxt < len(segs) and segs[nxt][0] in NASALS)
    return kept


def romanize(code, word):
    """Indic `word` (epitran `code`, e.g. hin-Deva) -> casual romanization."""
    word = unicodedata.normalize("NFC", word)
    script = code.split("-")[-1]
    scheme = SCHEME[script]
    gs = groups(word)
    kept = iter(kept_vowels(code, gs) or [])
    out = []
    for i, (kind, g) in enumerate(gs):
        text = transliterate(g, scheme, "itrans")
        bare = kind == "consonant" and not any(_kind(c) in ("sign", "virama")
                                               for c in g)
        vowel = next(kept, "a") if bare else ""
        if bare and text.endswith("a"):  # inherent a: dropped, or Bengali ɔ = o
            o = vowel and vowel[0] in "ɔo"
            text = text[:-1] + ("o" if o else "a" * bool(vowel))
        nxt = gs[i + 1][1] if i + 1 < len(gs) else ""
        labial = transliterate(nxt[:1], scheme, "itrans")[:1] in ("p", "b", "m")
        last = i == len(gs) - 1 and script in FINAL_M
        nasal = "ng" if script == "Beng" else "m" if labial or last else "n"
        out.append(text.replace("M", nasal))
    text = "".join(out)
    if script in SHORT:
        text = text.replace("v", "b").translate(str.maketrans("AIU", "aiu"))
    for a, b in CASUAL:
        text = text.replace(a, b)
    text = re.sub(r"[^\w]|\d", "", unicodedata.normalize("NFC", text)).lower()
    return re.sub(r"(aa|ii|uu)$", lambda m: m.group()[0], text)  # final aa = a: rahi
