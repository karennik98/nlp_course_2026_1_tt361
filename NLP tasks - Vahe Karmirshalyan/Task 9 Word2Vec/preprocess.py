"""
preprocess.py - turns the raw iLur news corpus into clean sentences for Word2Vec.

Steps (one function each):
    0. load_lines      - read all files, drop empty files, code blocks,
                         lines without Armenian letters and repeated lines
    1. remove_urls     - replace web addresses and site names by a space
    2. normalize_chars - fix spaces, invisible and broken characters, dashes,
                         comma look-alikes and Latin/Cyrillic look-alike letters
    3. delete_marks    - delete question / emphasis / exclamation marks and
                         apostrophes, which stand inside or right after words
    4. remove_numbers  - replace numbers, with everything glued to them, by a space
    5. split_sentences - cut every line into sentences at ։ : ? ! … and at "."
                         (but not after abbreviations and initials)
    6. normalize_case  - lowercase; write "and" one way: եւ -> և, the word եվ -> և
    7. tokenize        - cut sentences into Armenian words; drop foreign words,
                         single letters and sentences shorter than 2 words
    8. save_sentences  - write data/processed/sentences.txt, one sentence per line

Run from the task folder:
    python preprocess.py
"""

import os
import re
from collections import Counter
from pathlib import Path

RAW_DIR = Path(__file__).parent / "data" / "raw" / "ilur-news-corpus"
OUT_FILE = Path(__file__).parent / "data" / "processed" / "sentences.txt"

ARM = "Ա-Ֆա-և"                                 # all Armenian letters, for use inside [...]
ARMENIAN_LETTER = re.compile(f"[{ARM}]")
NOT_ARMENIAN = re.compile(f"[^{ARM}]")
WORD = re.compile(r"[^\W\d_]+")                # a run of letters of any alphabet
DIGIT = re.compile(r"\d")
WHITESPACE = re.compile(r"\s+")

# Step 0: the chess widget copied from the web pages
CODE_START = "ChessBomb code start"
CODE_END = "ChessBomb code end"

# Step 1: full web addresses, e.g. http://galatv.am/hy/news/133072/ or www.police.am
URL = re.compile(r"(?:https?://|www\.)\S+")

# Step 1: site names, e.g. iLur.am, news.am-ը, echo.msk.ru, shamshyan.com-ի
DOMAIN = re.compile(
    r"(?<![a-z0-9])[a-z0-9-]+(?:\.[a-z0-9-]+)*"                            # name: news, echo.msk
    r"\.(?:am|com|ru|net|org|info|de|es|ua|az|by|bg|kz|ge|pro|tv|eu|uk|fr)\b"  # known ending
    rf"(?:-[{ARM}]+)?",                                                    # Armenian ending: -ի, -ը
    re.IGNORECASE,
)

# Step 2: character -> replacement ("" means delete)
CHAR_REPLACEMENTS = {
    # unusual spaces -> normal space
    "\N{NO-BREAK SPACE}": " ",
    "\N{EM SPACE}": " ",
    "\N{SIX-PER-EM SPACE}": " ",
    "\N{THIN SPACE}": " ",
    "\N{LINE SEPARATOR}": " ",
    "\N{PARAGRAPH SEPARATOR}": " ",
    chr(0xF0D8): " ", chr(0xF6B6): " ", chr(0xF6B7): " ",   # private-use symbols (broken fonts)
    # invisible characters inside words -> delete
    "\N{SOFT HYPHEN}": "",
    "\N{ZERO WIDTH SPACE}": "",
    "\N{ZERO WIDTH NON-JOINER}": "",
    "\N{ZERO WIDTH JOINER}": "",
    "\N{LEFT-TO-RIGHT MARK}": "",
    "\N{ZERO WIDTH NO-BREAK SPACE}": "",
    "\x83": "",                                            # control character
    # broken Armenian letters -> correct letters
    "\N{DIAERESIS}": "և",                                  # ¨ was used instead of և
    "ﬓ": "մն", "ﬔ": "մե", "ﬕ": "մի", "ﬖ": "վն", "ﬗ": "խն",  # Armenian ligatures
    "\N{ARABIC LETTER ALEF WITH WAVY HAMZA BELOW}": "ու",  # ٳ was used instead of ու
    # hyphen and dash variants -> "-"
    "\N{ARMENIAN HYPHEN}": "-",
    "\N{HYPHEN}": "-",
    "\N{NON-BREAKING HYPHEN}": "-",
    "\N{EN DASH}": "-",
    "\N{EM DASH}": "-",
    "\N{HORIZONTAL BAR}": "-",
    # Armenian comma and comma look-alikes -> space
    "\N{ARMENIAN COMMA}": " ",
    "\N{GRAVE ACCENT}": " ",                               # the backtick `
    "\N{REVERSED PRIME}": " ",
    "\N{SINGLE HIGH-REVERSED-9 QUOTATION MARK}": " ",
    "\N{MODIFIER LETTER GRAVE ACCENT}": " ",
    "\N{GREEK VARIA}": " ",
}
CHAR_TABLE = str.maketrans(CHAR_REPLACEMENTS)

# Step 2: Latin / Cyrillic letters that look like Armenian ones
LOOKALIKE_TABLE = str.maketrans({
    "u": "ս", "o": "օ", "O": "Օ", "h": "հ", "g": "գ", "n": "ն",   # Latin
    "\N{CYRILLIC SMALL LETTER O}": "օ",
    "\N{CYRILLIC CAPITAL LETTER O}": "Օ",
})

# Step 3: marks that sit inside or right after a word -> delete
MARKS = (
    "՞՛՜՟"                              # Armenian question, emphasis, exclamation, abbreviation
    "՚ՙ"                                # Armenian apostrophe, left half ring
    "'\N{RIGHT SINGLE QUOTATION MARK}\N{LEFT SINGLE QUOTATION MARK}"   # look-alikes used
    "\N{ACUTE ACCENT}\N{PRIME}\N{GREEK NUMERAL SIGN}\N{GREEK TONOS}"   # instead of them
)
MARK_TABLE = str.maketrans("", "", MARKS)

# Step 4: a year with the abbreviation թ. ("year") or թթ. ("years"):
#         2014թ.  2014 թ.  1996-2018թթ.  2008թ-ի   (but not 2014 թվականին)
YEAR = re.compile(rf"\d+(?:-\d+)?\s?թթ?\.?(?:-[{ARM}]+)?(?![{ARM}])")

# Step 4: any other number, with what is glued to it
NUMBER = re.compile(
    r"[+-]?\d+(?:[.,:/]\d+)*"                            # 12  2.30  105,7  12:20  22.12.14  06/28
    r"(?:-[+-]?\d+(?:[.,:/]\d+)*)*"                      # range or chain: 15-20  1-4  +8-+11
    rf"(?:\s?%|°?[oO]?C(?![A-Za-z])|-?[{ARM}]+)?"        # %   0C / °C   or ending: -ին -րդ մգ
    rf"(?:-[{ARM}]+)?"                                   # ending after %: 20%-ը
)

# Step 5: characters that always end a sentence: ։ : ? ! … and "..."
SENTENCE_END = re.compile(r"[։:?!…]+|\.{2,}")

# Step 5: a single "." together with the word right before it (the word may be empty)
DOT = re.compile(rf"([{ARM}A-Za-z]*)\.")

# Step 5: words that are followed by "." but do not end a sentence (found in the corpus)
ABBREVIATIONS = {
    "թթ",                       # թվականներ  - years
    "փող", "պող", "նրբ", "թաղ",  # street, avenue, lane, district
    "ծնվ",                      # ծնված      - born
    "հազ", "մլն", "մլրդ", "տրլն",  # thousand, million, billion, trillion
    "վրկ", "ճտպ", "քր", "ռեժ", "պրն", "խճ", "զանգ",  # second, accident, criminal,
                                                        # director, Mr., junction, block
    "գր", "խմբ", "սբ", "սրբ",   # gram, editor, saint, saint
}

# Step 5: one-letter words that are real words, so "." after them ends a sentence
ONE_LETTER_WORDS = {"է", "և"}

# Step 6: the conjunction "and" written as the word եվ (from Եվ / ԵՎ at a sentence start)
EV_WORD = re.compile(rf"(?<![{ARM}])եվ(?![{ARM}])")

# Step 7: a chunk = letters of any alphabet, maybe joined by hyphens: կբ-ի, twitter-ում
CHUNK = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")

# Step 7: an Armenian word = only Armenian letters, maybe joined by hyphens: հարավ-արևմտյան
ARMENIAN_WORD = re.compile(rf"[{ARM}]+(?:-[{ARM}]+)*")

# Step 7: single letters that are real words (all other single letters are dropped)
KEEP_ONE_LETTER = {"է", "և", "ի"}
MIN_SENTENCE_LENGTH = 2


def repeat_key(line):
    """The form used to compare lines: no digits, all whitespace as one space."""
    line = DIGIT.sub("", line)
    return WHITESPACE.sub(" ", line).strip()


def load_lines(raw_dir):
    """Step 0: read every file and return the useful, non-repeated lines."""
    stats = {"files": 0, "empty files": 0, "lines": 0, "code": 0,
             "no armenian": 0, "repeated": 0, "kept": 0}
    seen = set()
    kept = []

    for path in sorted(raw_dir.glob("*/*/*.txt")):   # train/test / category / file
        text = path.read_text(encoding="utf-8")       # text mode turns \r\n into \n
        assert "\r" not in text, path
        stats["files"] += 1

        if not text.strip():
            stats["empty files"] += 1
            continue

        inside_code = False
        for line in text.split("\n"):
            line = line.strip()                       # also removes NBSP at the ends
            if not line:
                continue
            stats["lines"] += 1

            if line == CODE_START:
                inside_code = True
            if inside_code:
                stats["code"] += 1
                if line == CODE_END:
                    inside_code = False
                continue

            if not ARMENIAN_LETTER.search(line):
                stats["no armenian"] += 1
                continue

            key = repeat_key(line)
            if key in seen:
                stats["repeated"] += 1
                continue
            seen.add(key)

            kept.append(line)
            stats["kept"] += 1

    return kept, stats


def remove_urls(lines):
    """Step 1: replace web addresses and site names (with their Armenian ending) by a space."""
    stats = {"urls": 0, "domains": 0, "lines changed": 0}
    result = []

    for line in lines:
        new, n_urls = URL.subn(" ", line)          # first full addresses ...
        new, n_domains = DOMAIN.subn(" ", new)     # ... then bare site names
        stats["urls"] += n_urls
        stats["domains"] += n_domains
        if new != line:
            stats["lines changed"] += 1
        result.append(new)

    return result, stats


def fix_lookalike(word):
    """An Armenian word with 1 or 2 foreign letters gets them replaced by Armenian ones."""
    n_foreign = len(NOT_ARMENIAN.findall(word))
    if ARMENIAN_LETTER.search(word) and 1 <= n_foreign <= 2:
        return word.translate(LOOKALIKE_TABLE)
    return word


def normalize_chars(lines):
    """Step 2: replace or delete single characters, then fix look-alike letters."""
    stats = {"chars replaced": 0, "words fixed": 0, "lines changed": 0}
    replaced = Counter()
    result = []

    for line in lines:
        replaced.update(c for c in line if c in CHAR_REPLACEMENTS)
        new = line.translate(CHAR_TABLE)

        words = WORD.findall(new)
        stats["words fixed"] += sum(1 for w in words if fix_lookalike(w) != w)
        new = WORD.sub(lambda m: fix_lookalike(m.group()), new)

        if new != line:
            stats["lines changed"] += 1
        result.append(new)

    stats["chars replaced"] = sum(replaced.values())
    return result, stats, replaced


def delete_marks(lines):
    """Step 3: delete the marks, so that ի՞նչ -> ինչ and ինչո՞ւ -> ինչու."""
    stats = {"marks deleted": 0, "lines changed": 0}
    deleted = Counter()
    result = []

    for line in lines:
        deleted.update(c for c in line if c in MARKS)
        new = line.translate(MARK_TABLE)
        if new != line:
            stats["lines changed"] += 1
        result.append(new)

    stats["marks deleted"] = sum(deleted.values())
    return result, stats, deleted


def remove_numbers(lines):
    """Step 4: replace years (2014թ.) and all other numbers with their endings by a space."""
    stats = {"years": 0, "numbers": 0, "lines changed": 0}
    result = []

    for line in lines:
        new, n_years = YEAR.subn(" ", line)        # first years with թ. ...
        new, n_numbers = NUMBER.subn(" ", new)     # ... then every other number
        stats["years"] += n_years
        stats["numbers"] += n_numbers
        if new != line:
            stats["lines changed"] += 1
        result.append(new)

    return result, stats


def is_abbreviation(word):
    """True for a known abbreviation or a single letter (an initial like Ա. or the ս. of ս.թ.)."""
    if word in ONE_LETTER_WORDS:            # "... է." is a normal sentence end
        return False
    return len(word) == 1 or word.lower() in ABBREVIATIONS


def split_sentences(lines):
    """Step 5: cut every line into sentences. Returns a list of sentences."""
    stats = {"lines": len(lines), "dots kept": 0, "dots split": 0, "sentences": 0}
    sentences = []

    for line in lines:
        for m in DOT.finditer(line):                   # count the two kinds of "."
            if is_abbreviation(m.group(1)):
                stats["dots kept"] += 1
            else:
                stats["dots split"] += 1

        line = SENTENCE_END.sub("\n", line)
        line = DOT.sub(lambda m: m.group() if is_abbreviation(m.group(1)) else m.group(1) + "\n",
                       line)

        for sentence in line.split("\n"):
            sentence = sentence.strip()
            if ARMENIAN_LETTER.search(sentence):
                sentences.append(sentence)

    stats["sentences"] = len(sentences)
    return sentences, stats


def normalize_case(sentences):
    """Step 6: lowercase, then write "and" one way: եւ -> և and the word եվ -> և."""
    stats = {"եւ -> և": 0, "եվ -> և": 0}
    result = []

    for sentence in sentences:
        new = sentence.lower()
        stats["եւ -> և"] += new.count("եւ")
        new = new.replace("եւ", "և")
        new, n_ev = EV_WORD.subn("և", new)
        stats["եվ -> և"] += n_ev
        result.append(new)

    return result, stats


def tokenize(sentences):
    """Step 7: cut sentences into Armenian words. Returns a list of word lists."""
    stats = {"foreign dropped": 0, "letters dropped": 0, "short dropped": 0,
             "sentences kept": 0, "words kept": 0}
    result = []

    for sentence in sentences:
        words = []
        for chunk in CHUNK.findall(sentence):
            if not ARMENIAN_WORD.fullmatch(chunk):          # twitter, twitter-ում, Сhess
                stats["foreign dropped"] += 1
            elif len(chunk) == 1 and chunk not in KEEP_ONE_LETTER:   # ա, մ, թ
                stats["letters dropped"] += 1
            else:
                words.append(chunk)

        if len(words) < MIN_SENTENCE_LENGTH:
            stats["short dropped"] += 1
            continue
        result.append(words)
        stats["words kept"] += len(words)

    stats["sentences kept"] = len(result)
    return result, stats


def save_sentences(sentences, path):
    """Step 8: write one sentence per line, words separated by one space."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(" ".join(words) for words in sentences) + "\n"
    path.write_text(text, encoding="utf-8")


def print_stats(title, stats):
    print(title)
    for name, value in stats.items():
        print(f"  {name:<14} {value:>8}")


def show_changes(before, after, n=3):
    """Print the first n changed lines, around the place where they start to differ."""
    changed = [(b, a) for b, a in zip(before, after) if b != a]
    for b, a in changed[:n]:
        i = len(os.path.commonprefix([b, a]))      # index of the first different character
        start = max(0, i - 40)
        print("    before:", b[start:i + 80])
        print("    after: ", a[start:i + 80])


def main():
    lines, stats = load_lines(RAW_DIR)
    print_stats("Step 0 - load_lines", stats)

    new_lines, stats = remove_urls(lines)
    print_stats("Step 1 - remove_urls", stats)
    show_changes(lines, new_lines)
    lines = new_lines

    new_lines, stats, replaced = normalize_chars(lines)
    print_stats("Step 2 - normalize_chars", stats)
    print("  per character:", {f"U+{ord(c):04X}": n for c, n in replaced.most_common()})
    show_changes(lines, new_lines)
    lines = new_lines

    new_lines, stats, deleted = delete_marks(lines)
    print_stats("Step 3 - delete_marks", stats)
    print("  per mark:", dict(deleted.most_common()))
    show_changes(lines, new_lines)
    lines = new_lines

    new_lines, stats = remove_numbers(lines)
    print_stats("Step 4 - remove_numbers", stats)
    show_changes(lines, new_lines)
    lines = new_lines

    sentences, stats = split_sentences(lines)
    print_stats("Step 5 - split_sentences", stats)
    print("  first line, cut into sentences:")
    for sentence in split_sentences(lines[:1])[0]:
        print("    |", sentence[:110])

    new_sentences, stats = normalize_case(sentences)
    print_stats("Step 6 - normalize_case", stats)
    show_changes(sentences, new_sentences)
    sentences = new_sentences

    tokenized, stats = tokenize(sentences)
    print_stats("Step 7 - tokenize", stats)
    print("  first 3 sentences as word lists:")
    for words in tokenized[:3]:
        print("    ", words[:12])

    save_sentences(tokenized, OUT_FILE)
    counts = Counter(word for words in tokenized for word in words)
    print("Step 8 - save_sentences")
    print("  saved to:", OUT_FILE)
    print("  different words:", len(counts))
    print("  words with count >= 5:", sum(1 for n in counts.values() if n >= 5))
    print("  30 most frequent:", [w for w, _ in counts.most_common(30)])


if __name__ == "__main__":
    main()
