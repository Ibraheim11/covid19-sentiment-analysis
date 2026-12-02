"""Fixed offline recurrent preprocessing; raw transformer inputs are never mutated."""

from dataclasses import dataclass
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser
import importlib.metadata
import re
import unicodedata

from .contracts import canonical_digest

VERSION = "recurrent-v1"
NEGATIONS = frozenset({"not", "no", "nor", "never"})


class InvalidInputError(ValueError):
    pass


class ResourceError(RuntimeError):
    pass


class VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden.append(tag)
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.hidden:
            self.hidden = self.hidden[:self.hidden.index(tag)]
        self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


@dataclass(frozen=True)
class CleanResult:
    cleaned_text: str
    tokens: tuple[str, ...]
    raw_char_count: int
    status: str
    preprocessing_version: str
    resource_spec_sha256: str


@lru_cache(maxsize=1)
def offline_resources():
    from scripts.provision_nltk import verify_resources
    try:
        manifest = verify_resources()
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk.tag import PerceptronTagger
        return (set(stopwords.words("english")) - NEGATIONS,
                PerceptronTagger(), WordNetLemmatizer(), canonical_digest(manifest))
    except (LookupError, OSError, ValueError) as exc:
        raise ResourceError("Offline NLTK resources missing or mismatched; run explicit provision_nltk setup") from exc


def preprocessing_spec():
    return {"version": VERSION, "unicode": "NFC", "negations": sorted(NEGATIONS),
            "resource_sha256": offline_resources()[3],
            "packages": {p: importlib.metadata.version(p) for p in ("nltk", "emoji", "contractions")},
            "implementation_sha256": __import__('hashlib').sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()}


def preprocess_recurrent(text: str, spec=None) -> CleanResult:
    if not isinstance(text, str) or any(ord(c) < 32 and c not in "\t\n\r\v\f" for c in text):
        raise InvalidInputError("Expected text without unsafe C0 controls")
    stops, tagger, lemma, resource_hash = offline_resources()
    if spec is not None and spec != preprocessing_spec():
        raise ValueError("Preprocessing spec mismatch")
    import contractions
    import emoji
    from nltk.tokenize import TreebankWordTokenizer
    parser = VisibleHTML()
    parser.feed(unescape(text))
    parser.close()
    value = unicodedata.normalize("NFC", "".join(parser.parts)).lower().replace("’", "'").replace("‘", "'")
    value = re.sub(r"(?:https?://|www\.)[^\s<>]+", " ", value, flags=re.I)
    value = re.sub(r"(?<!\w)@\w+", " ", value)
    value = emoji.demojize(value, delimiters=(" ", " "), language="en").replace("_", " ")
    for pattern, replacement in ((r"\b(?:can't|cannot)\b", "can not"), (r"\bwon't\b", "will not"),
                                 (r"\bshan't\b", "shall not")):
        value = re.sub(pattern, replacement, value)
    value = contractions.fix(value).lower()
    value = re.sub(r"n['’]t\b", " not", value).replace("#", " ")
    value = "".join(c if unicodedata.category(c)[0] in "LM" or c.isspace() else " " for c in value)
    value = " ".join(value.split())
    tokens = TreebankWordTokenizer().tokenize(value)
    output = tuple(t if t in NEGATIONS else lemma.lemmatize(t, {"J": "a", "V": "v", "N": "n", "R": "r"}.get(pos[0], "n"))
                   for t, pos in tagger.tag(tokens) if t not in stops)
    assert all(output.count(n) >= tokens.count(n) for n in NEGATIONS)
    return CleanResult(" ".join(output), output, len(text), "ok" if output else "cleaned_empty", VERSION, resource_hash)
