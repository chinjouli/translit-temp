"""English reduced vowels as spelled: loans in many scripts follow the letters, not
Flite's schwa (computer קומפיוטר, компьютер; doctor דוקטור, доктор; university
יוניברסיטי). Spelling and phones are aligned by edit distance; each ə and r-coloured
vowel aligned to a vowel letter takes that letter's vowel (r-coloured keep the r)."""

from phones import is_vowel, segments

LETTER = {"a": "a", "e": "ɛ", "i": "i", "o": "o", "u": "u", "y": "i"}
CONS = {"b": "b", "c": "kstʃ", "d": "dt", "f": "f", "g": "ɡdʒ", "h": "h", "j": "dʒ",
        "k": "k", "l": "l", "m": "m", "n": "nŋ", "p": "pf", "q": "k", "r": "ɹr",
        "s": "szʃʒ", "t": "tʃθð", "v": "v", "w": "w", "x": "ksz", "z": "zsʒ"}
REDUCED = {"ə", "ɜ˞", "ə˞", "ɚ", "ɝ"}
DROP, ADD = 0.5, 0.7  # silent letter (digraphs, final e); phone without a letter (x = ks)


def _sub(letter, phone):
    if letter in LETTER:
        return 0.0 if is_vowel(phone) else 0.5 if phone[0] in "jw" else 2.0
    return 0.0 if phone[0] in CONS.get(letter, "") else 2.0


def spelled(word, ipa, rhotic=True):
    """Flite IPA of English `word` with reduced vowels replaced by spelled ones; only
    plain ə without `rhotic` (Japanese keeps -er as ー: ドクター)."""
    letters, segs = word.lower(), segments(ipa, keep_length=True)
    n, m = len(letters), len(segs)
    d = [[i * DROP + j * ADD for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + DROP, d[i][j - 1] + ADD,
                          d[i - 1][j - 1] + _sub(letters[i - 1], segs[j - 1]))
    out, i, j = list(segs), n, m
    while i and j:
        if d[i][j] == d[i - 1][j - 1] + _sub(letters[i - 1], segs[j - 1]):
            seg, letter = segs[j - 1], letters[i - 1]
            reduced = seg.rstrip("̃") in (REDUCED if rhotic else {"ə"})
            if reduced and letter in LETTER:
                out[j - 1] = LETTER[letter] + ("ɹ" if "˞" in seg or seg == "ɚ" else "")
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + DROP:
            i -= 1
        else:
            j -= 1
    return "".join(out)
