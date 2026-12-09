"""IPA -> target script; one entry point for every target.

TARGET is an epitran-style code or an alias: pinyin, bopomofo, kor, jpn (katakana),
eng (romanization, eng-Roman; eng-Latn is the Flite-read respelling), or the ISO 639-3
code of any built language (data/<code>/align_wikipron.tsv: fra -> fra-Latn; 66
alphabets and abjads).
The module: Hangul -> korean.py; data/<code>/roman.csv -> roman.py;
data/<code>/syllables.txt -> syllabary.py; else alphabet.py.

With --orth SRC the inputs are words in SRC's orthography (an epitran code): they go
through epitran G2P and our training-data normalization first (source.py). For
English, stops starting a stressed syllable are aspirated too, from Flite's stress
marks (hotel -> hoʊtʰɛl̴); --no-stress keeps the data's word-initial-only rule.

Usage: python translit.py TARGET IPA [IPA ...]   (one word per argument)
       python translit.py TARGET --orth SRC WORD [WORD ...]
       e.g. python translit.py bopomofo 'pʰaʁi'
            python translit.py kor --orth eng-Latn computer hotel
"""

import argparse
import csv
import unicodedata
from functools import lru_cache

import alphabet
import eng_spelling
import indic_roman
import roman
import source
import syllabary
from engine import DATA, _rules

SOURCE_ROMAN = {**{s: "eng-Indic" for s in alphabet.BRAHMIC},
                "Hira": "eng-Jpan", "Kana": "eng-Jpan",  # source script -> eng table
                "Hang": "eng-Hang", "Arab": "eng-Arab"}
ENG_SOURCE = _rules(DATA / "default/eng-source.txt")  # English into any script
ENG_TO_INDIC = _rules(DATA / "default/eng-to-indic.txt")  # English loans in Indic
# English reduced vowels as spelled (eng_spelling), per target: all (True) or schwa
# only; chosen on attested loans (scripts/loan_check.py, loanword_check.py --spelled)
SPELLED = {**dict.fromkeys(["heb-Hebr", "ara-Arab", "ben-Beng", "rus-Cyrl", "ukr-Cyrl",
                            "kaz-Cyrl"], True),
           "jpn-Kana": "schwa", "yid-Hebr": "schwa"}  # -er stays ー, ער
CONJUNCT = 0.05  # per silent inherent vowel, English loans only (कम्प over कमप)
HIATUS = 0.1  # per independent vowel after a consonant, English loans only (ডঅ)
ALIASES = {"kor": "kor-Hang", "pinyin": "cmn-Latn2", "bopomofo": "cmn-Bopo2",
           "eng": "eng-Roman", "jpn": "jpn-Kana"}


def resolve(name):
    """Alias or ISO 639-3 code of a built language -> epitran code."""
    if name in ALIASES:
        return ALIASES[name]
    built = [p.parent.name for p in DATA.glob(f"{name}-*/align_wikipron.tsv")]
    return built[0] if len(built) == 1 else name


def reader(name):
    """epitran code that reads `name`'s spelling (eng -> eng-Latn, Flite)."""
    code = resolve(name)
    return "eng-Latn" if code == "eng-Roman" else code


@lru_cache(maxsize=None)
def romanizer(src):
    """IPA from `src` -> its standard romanization, for English output:
    Indic, Japanese (Hepburn), Korean (Revised) and Arabic-script (ALA-LC style)
    tables on the IPA; Mandarin pinyin without tones, joined; a Latin-script
    language's own spelling; Serbian Latin; Cyrillic and Georgian spelled natively,
    then data/romanize/<code>.csv (BGN/PCGN Russian, national Ukrainian, Georgian).
    English and the rest: the phonetic table (eng-Roman)."""
    code = resolve(src)
    lang, script = code.split("-")[0], code.split("-")[-1]
    if script in SOURCE_ROMAN:
        return roman.converter(SOURCE_ROMAN[script])
    if lang == "cmn":
        pinyin = converter("pinyin")
        return lambda ipa: pinyin(ipa).replace(" ", "")
    if code == "srp-Cyrl":
        return converter("srp-Latn")
    table = DATA / "romanize" / f"{code}.csv"
    if table.exists():
        with open(table, encoding="utf-8") as f:
            latin = {r["Letter"]: r["Latin"] for r in csv.DictReader(f)}
        native = converter(code)
        return lambda ipa: "".join(latin.get(c, c) for c in native(ipa).lower())
    built = (DATA / code / "ngrams.tsv").exists()
    if script == "Latn" and code != "eng-Latn" and built:
        return converter(code)  # the language's own spelling
    return roman.converter("eng-Roman")


@lru_cache(maxsize=None)
def converter(target, src=None):
    """Callable IPA -> spelling for `target` (code or alias). With a `src`, English
    is that language's standard romanization (romanizer); an English source gets
    data/default/eng-source.txt (initial b d g, no nasalization), the Indic loanword
    conventions (eng-to-indic.txt) and the target's data/<code>/from-eng.txt; other
    sources the target's data/<code>/from-<lang>.txt if it has one (kor: from-jpn)."""
    code = resolve(target)
    if code == "eng-Roman" and src:
        return romanizer(src)
    if src and reader(src) == "eng-Latn" and not code.startswith("eng-"):
        indic = code.split("-")[-1] in alphabet.BRAHMIC
        conv = alphabet.Alphabet(code) if indic else converter(code)
        if indic:  # its own instance: conjuncts, vowel signs
            conv.implicit = CONJUNCT if code.endswith("-Deva") else 0.0
            conv.hiatus = HIATUS
        hindustani = indic or code == "urd-Arab"  # Urdu loans follow Hindi: ڈاکٹر
        rules = [ENG_SOURCE, ENG_TO_INDIC if hindustani else None,
                 _rules(DATA / code / "from-eng.txt")]
        rules = [r for r in rules if r]
        post = _rules(DATA / code / "from-eng-post.txt")  # loan-only letters (ॉ)

        def english(ipa):
            ipa = unicodedata.normalize("NFD", ipa)
            for r in rules:
                ipa = r.apply(ipa)
            out = conv(ipa)
            return unicodedata.normalize("NFC", post.apply(out)) if post else out
        return english
    lang = resolve(src).split("-")[0] if src else None
    if lang and (DATA / code / f"from-{lang}.txt").exists():  # from-jpn, from-cmn
        rules, conv = _rules(DATA / code / f"from-{lang}.txt"), converter(code)
        return lambda ipa: conv(rules.apply(unicodedata.normalize("NFD", ipa)))
    if code == "kor-Hang":
        from korean import to_hangul
        return to_hangul
    if (DATA / code / "roman.csv").exists():
        return roman.converter(code)
    if (DATA / code / "syllables.txt").exists():
        return syllabary.converter(code)
    return alphabet.converter(code)


def spell(target, src, word, stress=True, spelled=None):
    """A `src` word in `target`'s script. Indic words into English are romanized
    from their spelling (indic_roman: indic_transliteration + epitran's schwa
    deletion; Tamil, which the library voices, goes through the IPA table). English
    reduced vowels take their spelled vowel for SPELLED targets (eng_spelling)."""
    code, script = resolve(src), resolve(src).split("-")[-1]
    if resolve(target) == "eng-Roman" and script in indic_roman.SCHEME:
        return indic_roman.romanize(code, word)
    ipa = source.to_ipa(reader(src), word, stress)
    english = reader(src) == "eng-Latn"
    mode = SPELLED.get(resolve(target)) if spelled is None else spelled
    if english and mode is not None and mode is not False:
        ipa = eng_spelling.spelled(word, ipa, rhotic=mode is True)
    return converter(target, src)(ipa)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IPA (or --orth words) -> target script")
    ap.add_argument("target", help="epitran code, ISO 639-3 code of a built "
                    "language, or alias: " + " ".join(ALIASES))
    ap.add_argument("words", nargs="+")
    ap.add_argument("--orth", metavar="SRC", help="inputs are SRC orthography")
    ap.add_argument("--no-stress", action="store_true", help="English --orth only: "
                    "aspirate word-initial stops only, as the training data does")
    args = ap.parse_args()
    conv = converter(args.target, args.orth)
    for word in args.words:
        if not args.orth:
            print(word, conv(word))
            continue
        ipa = source.to_ipa(reader(args.orth), word, not args.no_stress)
        print(word, ipa, spell(args.target, args.orth, word, not args.no_stress),
              sep="\t")
