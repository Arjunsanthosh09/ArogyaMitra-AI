"""Read-only lexical retrieval across the complete Phase 18.2 MedlinePlus corpus.

Uses no torch/FAISS/transformers in the Flask environment. A verified local hash
checks file consistency, not publisher authenticity or clinical relevance.
Never loads guideline pages, medical records or any user-uploaded file.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from .chatbot_query_service import tokenize

STOP = set("a an and are as at about be by can could define describe do does explain for from how i in is it its list me of on or please tell that the their these this to was what when where which who why will with would you your".split())
MAX_CORPUS_BYTES = 20_000_000


def words(text):
    return [w for w in tokenize(text) if w not in STOP and len(w) > 1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_url(url):
    if not isinstance(url, str) or len(url) > 500 or any(c.isspace() for c in url):
        return False
    try:
        p = urlsplit(url)
        return (p.scheme == "https" and p.netloc in {"medlineplus.gov", "www.medlineplus.gov"}
                and p.path.startswith("/") and not p.query and not p.fragment)
    except ValueError:
        return False


def bounded_read(path, maximum):
    with path.open("rb") as f:
        raw = f.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("Corpus file too large")
    return raw


@dataclass(frozen=True)
class Passage:
    title: str
    url: str
    text: str


class CorpusSearch:
    def __init__(self, documents):
        self.documents = []
        self.titles = []
        self.bodies = []
        seen = set()
        for doc in documents:
            title, url, body = doc["title"], doc["url"], doc["text"]
            if (doc.get("source") != "medlineplus"
                    or doc.get("language") != "English"
                    or doc.get("eligible_for_research_index") is not True
                    or doc.get("approved_for_patient_use") is not False
                    or not isinstance(title, str) or not 0 < len(title) <= 300
                    or not isinstance(body, str) or not 0 < len(body) <= 100_000
                    or not safe_url(url) or url in seen):
                raise ValueError("Invalid corpus document")
            aliases = doc.get("aliases", [])
            if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
                raise ValueError("Invalid corpus aliases")
            seen.add(url)
            self.documents.append(Passage(title, url, body))
            self.titles.append(set(words(title + " " + " ".join(aliases))))
            self.bodies.append(Counter(words(body)))
        if not self.documents:
            raise ValueError("Empty corpus")
        frequencies = Counter(w for ts, bs in zip(self.titles, self.bodies)
                              for w in ts | set(bs))
        self.idf = {w: math.log(1 + len(self.documents) / (1 + n)) for w,n in frequencies.items()}

    @classmethod
    def load(cls, root):
        base = Path(root).resolve() / "datasets/processed/medical_knowledge"
        pointer = base / "corpus_manifest.json"
        raw_manifest = bounded_read(pointer, 1_000_000)
        manifest = json.loads(raw_manifest.decode("utf-8-sig"))
        bid = manifest["build_id"]
        if (not isinstance(bid, str) or not re.fullmatch(r"\d{8}T\d{6}Z_[a-f0-9]{10}", bid)
                or manifest.get("phase") != "18.2"
                or manifest.get("status") != "corpus_prepared_for_research_review"
                or manifest.get("approved_for_patient_use") is not False):
            raise ValueError("Wrong corpus version")
        run = base / "runs" / bid
        path = run / "medlineplus_documents.jsonl"
        if not path.resolve().is_relative_to(base.resolve()) or run.is_symlink() or path.is_symlink():
            raise ValueError("Unsafe corpus path")
        if json.loads(bounded_read(run / "corpus_manifest.json", 1_000_000).decode("utf-8-sig")) != manifest:
            raise ValueError("Corpus manifest mismatch")
        entry = manifest["files"][path.name]
        if entry["path"] != f"runs/{bid}/{path.name}":
            raise ValueError("Wrong corpus path")
        raw = bounded_read(path, MAX_CORPUS_BYTES)
        if len(raw) != entry["size_bytes"] or digest(raw) != entry["sha256"]:
            raise ValueError("Corpus hash mismatch")
        docs = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
        if len(docs) != manifest["records"]["medlineplus"]:
            raise ValueError("Corpus count mismatch")
        if bounded_read(pointer, 1_000_000) != raw_manifest:
            raise ValueError("Corpus changed during load")
        return cls(docs)

    def search(self, query, *, limit=4):
        if type(limit) is not int or not 1 <= limit <= 4:
            raise ValueError("Invalid retrieval limit")
        terms = set(words(query))
        if not terms:
            return []
        ranked = []
        for i, (title, body) in enumerate(zip(self.titles, self.bodies)):
            title_hits, body_hits = terms & title, terms & body.keys()
            # A rare body match (e.g., ACL) can retrieve a broader topic even
            # if no topic title contains the abbreviation.
            if not title_hits and not any(self.idf.get(w, 0) >= 1.5 for w in body_hits):
                continue
            score = sum(3 * self.idf[w] for w in title_hits)
            score += sum(self.idf[w] * min(2.0, math.log1p(body[w])) for w in body_hits)
            coverage = len(title_hits | body_hits) / len(terms)
            if coverage >= 0.34 and score > 0:
                ranked.append((score * coverage, i))
        result = []
        for _, i in sorted(ranked, key=lambda p: (-p[0], p[1]))[:limit]:
            doc = self.documents[i]
            # Keep a short contiguous passage around a strong matching term.
            # Bound context; not a claim that the selected passage answers the question.
            body = doc.text
            if len(body) > 2400:
                sentences = re.split(r"(?<=[.!?])\s+|\n+", body)
                def relevance(s):
                    return sum(self.idf.get(w, 0) for w in set(words(s)) & terms)
                best = max(range(len(sentences)), key=lambda j: relevance(sentences[j]))
                excerpt = " ".join(sentences[max(0,best-1):])
                if len(excerpt) > 2400:
                    excerpt = excerpt[:2400].rsplit(" ", 1)[0] + " …"
                body = excerpt
            result.append(Passage(doc.title, doc.url, body))
        return result
