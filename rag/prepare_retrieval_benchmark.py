"""Generate deterministic, document-group-disjoint title-target proxy queries.

No queries are derived from private patient data, model ranking, or diagnosis.
Title-target labels are weak positives, NOT human judgments or gold clinical labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.build_medical_index import load_verified_index
from rag.document_loader import read_json, require, verify_sha
from rag.inspect_medical_datasets import digest
from rag.retrieval_policy import POLICY_PATH, load_policy

CONFIG = "datasets/custom/retrieval_evaluation_config.json"
REPORT_DIR = "reports/retrieval_evaluation"
BENCHMARK = REPORT_DIR + "/retrieval_benchmark.json"
KEYS = {"schema_version", "version", "seed", "maximum_document_groups",
        "development_fraction", "k_values", "selection_k", "thresholds",
        "maximum_development_hit_rate_drop", "research_only"}


def atomic_json(path, data, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        require(read_json(path) == data, f"{path.name} differs; preserve the previous experiment before recreating")
        return path
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    return path


def load_config(path, policy):
    c = read_json(path)
    require(isinstance(c, dict) and set(c) == KEYS
            and type(c["schema_version"]) is int and c["schema_version"] == 1
            and c["version"] == "18.7.1" and c["research_only"] is True,
            "Invalid evaluation config")
    require(type(c["seed"]) is int and type(c["maximum_document_groups"]) is int
            and 2 <= c["maximum_document_groups"] <= 1000, "Invalid benchmark sampling")
    for field, lo, hi in (("development_fraction", 0.1, 0.9),
                          ("maximum_development_hit_rate_drop", 0.0, 0.2)):
        v = c[field]
        require(type(v) in (float, int) and math.isfinite(v) and lo <= v <= hi,
                f"Invalid {field}")
    ks, thresholds = c["k_values"], c["thresholds"]
    require(isinstance(ks, list) and bool(ks)
            and all(type(k) is int and 1 <= k <= policy["max_top_k"] for k in ks)
            and ks == sorted(set(ks)) and type(c["selection_k"]) is int and c["selection_k"] in ks,
            "Invalid metric cutoffs")
    require(isinstance(thresholds, list) and 2 <= len(thresholds) <= 30
            and all(type(t) in (int, float) and math.isfinite(t) and 0 <= t <= 1 for t in thresholds)
            and thresholds == sorted(set(thresholds))
            and policy["min_cosine_similarity"] in thresholds,
            "Threshold grid must include the active baseline")
    return c


def document_catalog(rows):
    docs = {}
    for row in rows:
        doc = {k: row[k] for k in ("document_id", "title", "url", "document_text_sha256")}
        did = doc["document_id"]
        require(did not in docs or docs[did] == doc, "Inconsistent indexed document metadata")
        docs[did] = doc
    return docs


def title_key(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def group_documents(docs):
    """Connect equal normalized titles or identical full-source hashes.

    This prevents exact title/content duplicates straddling splits. It does
    not guarantee medical-topic or near-duplicate independence.
    """
    parent = {d: d for d in docs}
    def find(d):
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a,b)] = min(a,b)
    seen_title, seen_hash = {}, {}
    for did, doc in sorted(docs.items()):
        for store, key in ((seen_title, title_key(doc["title"])),
                           (seen_hash, doc["document_text_sha256"])):
            require(bool(key), "Empty document grouping key")
            if key in store:
                union(did, store[key])
            else:
                store[key] = did
    groups = defaultdict(list)
    for d in sorted(docs):
        groups[find(d)].append(d)
    return list(groups.values())


def make_benchmark(rows, config, policy, manifest, manifest_hash, config_hash, policy_hash):
    docs = document_catalog(rows)
    groups = group_documents(docs)
    candidates = []
    for group in groups:
        eligible = [d for d in group if 1 <= len(docs[d]["title"]) <= 160
                    and "\x00" not in docs[d]["title"]
                    and len("Overview of " + docs[d]["title"]) <= policy["max_query_characters"]]
        if not eligible:
            continue
        rep = min(eligible)
        gid = hashlib.sha256(json.dumps(group, ensure_ascii=True).encode()).hexdigest()
        ordering = hashlib.sha256(f'{config["seed"]}:{gid}'.encode()).hexdigest()
        candidates.append((ordering, gid, group, rep))
    candidates.sort()
    selected = candidates[:config["maximum_document_groups"]]
    require(len(selected) >= 2, "Need at least two distinct source-document groups")
    cut = min(len(selected)-1, max(1, int(len(selected)*config["development_fraction"])))
    cases = []
    for i, (_, gid, group, rep) in enumerate(selected):
        ref = docs[rep]
        # Group membership is for leakage prevention, not a relevance label.
        targets = sorted(d for d in group if title_key(docs[d]["title"]) == title_key(ref["title"])
                         or docs[d]["document_text_sha256"] == ref["document_text_sha256"])
        cases.append(dict(query_id="title_" + gid, group_id=gid, group_documents=group,
                          split="development" if i < cut else "heldout",
                          query="Overview of " + ref["title"], representative_document_id=rep,
                          judgments={d: 1 for d in targets}, label_type="title_target_proxy"))
    return dict(project="ArogyaMitra AI", phase="18.7", label_type="title_target_proxy",
                index_build_id=manifest["index_build_id"], index_manifest_sha256=manifest_hash,
                evaluation_config_sha256=config_hash, retrieval_policy_sha256=policy_hash,
                indexed_documents=len(docs), source_document_groups=len(groups),
                selected_document_groups=len(selected), development_queries=cut,
                heldout_queries=len(selected)-cut, cases=cases, research_only=True,
                approved_for_patient_use=False, clinical_accuracy_measured=False,
                human_relevance_reviewed=False,
                limitations=["Weak title-target labels: other relevant documents are unjudged.",
                             "Exact title/content grouping does not rule out near-duplicate or thematic leakage.",
                             "Search corpus is shared by both splits; only query/target groups are disjoint.",
                             "No medical relevance, diagnosis or patient-care validation is established."])


def freeze_from_index(root, saved):
    root = Path(root).resolve()
    policy_path, config_path = root / POLICY_PATH, root / CONFIG
    ph, ch = digest(policy_path), digest(config_path)
    policy = load_policy(policy_path)
    config = load_config(config_path, policy)
    b = make_benchmark(saved["rows"], config, policy, saved["manifest"], saved["manifest_hash"], ch, ph)
    verify_sha(policy_path, ph)
    verify_sha(config_path, ch)
    return b, config, policy


def prepare(root):
    root = Path(root).resolve()
    saved = load_verified_index(root)
    benchmark, _, _ = freeze_from_index(root, saved)
    atomic_json(root / BENCHMARK, benchmark, immutable=True)
    return {k: v for k, v in benchmark.items() if k != "cases"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--research-only", action="store_true")
    args = p.parse_args()
    if not args.research_only:
        p.error("--research-only is required")
    try:
        print(json.dumps(prepare(args.root), indent=2, ensure_ascii=True))
        print("Benchmark:", args.root.resolve() / BENCHMARK)
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
