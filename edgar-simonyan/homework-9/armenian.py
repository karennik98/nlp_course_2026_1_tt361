import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from gensim.models import Word2Vec


ROOT = Path(sys.argv[1])
OUT = Path("models")
OUT.mkdir(exist_ok=True)
date_time = re.compile(r"\b\d+(?:[./:-]\d+)+\b")
boundary = re.compile(r"[։:.!?…\n]+")
word = re.compile(r"[ա-ֆ]+")


def sentences(path):
    text = unicodedata.normalize(
        "NFKC", path.read_text(encoding="utf-8-sig")
    ).lower()
    text = date_time.sub(" ", text)
    text = re.sub("[՚՛՜՞]", "", text)
    for part in boundary.split(text):
        tokens = word.findall(part)
        if tokens:
            yield tokens


if __name__ == "__main__":
    files = sorted((ROOT / "train").glob("*/*.txt"))
    lines = [sentence for file in files for sentence in sentences(file)]
    model = Word2Vec(
        sentences=lines,
        vector_size=300,
        window=5,
        sg=1,
        negative=15,
        min_count=5,
        epochs=20,
        seed=42,
        workers=3,
    )
    model.save(str(OUT / "armenian.model"))
    test_files = sorted((ROOT / "test").glob("*/*.txt"))
    tested = Counter(
        word for file in test_files for sentence in sentences(file) for word in sentence
    )
    covered = sum(count for word, count in tested.items() if word in model.wv)
    report = {
        "files": len(files),
        "categories": dict(Counter(file.parent.name for file in files)),
        "sentences": len(lines),
        "tokens": sum(map(len, lines)),
        "vocab": len(model.wv),
        "test_files": len(test_files),
        "test_tokens": tested.total(),
        "covered": covered,
        "neighbors": {
            word: model.wv.most_similar(word, topn=5)
            for word in ["ֆուտբոլի", "կառավարության", "հայաստանի"]
            if word in model.wv
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
