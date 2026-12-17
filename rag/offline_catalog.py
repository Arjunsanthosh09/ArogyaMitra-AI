"""Phase 19.1 cross-environment catalog contract and standard-library reader.

Trusted local research files only. Hashes detect accidental changes; they are
not signatures or clinical validation. No embeddings, pickle, network or SQL.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

BASE = "datasets/processed/medical_knowledge"
CATALOG_DIR = BASE + "/offline_catalog"
POINTER = "catalog_manifest.json"
PAYLOAD = "catalog.json"
PREDICTION = "trained_models/runtime/prediction_manifest.json"
CONDITIONS = "datasets/ddxplus/release_conditions.json"
INTENTS = ("overview", "symptoms", "causes", "prevention", "care")
SCOPES = {
    "reviewed-specific": ("specific_candidate", "accept_specific_for_research"),
    "reviewed-context": ("context_candidate", "accept_context_for_research"),
    "specific-candidates": ("specific_candidate", "pending"),
    "context-candidates": ("context_candidate", "pending"),
}
IDENTITY_FIELDS = ("index_build_id", "index_manifest_sha256", "retrieval_policy_sha256",
                   "index_backend", "chunk_manifest_sha256", "corpus_build_id",
                   "care_information_policy_sha256")
IDENTITY_INPUTS = {
    "index_manifest_sha256": BASE + "/vector_index/index_manifest.json",
    "chunk_manifest_sha256": BASE + "/chunks/chunk_manifest.json",
    "retrieval_policy_sha256": "datasets/custom/retrieval_config.json",
    "care_information_policy_sha256": "datasets/custom/care_information_policy.json",
}
REQUIRED_INPUTS = {PREDICTION, CONDITIONS, *IDENTITY_INPUTS.values(),
                   BASE + "/corpus_manifest.json", BASE + "/mappings/mapping_manifest.json",
                   "datasets/custom/embedding_config.json", "datasets/custom/chunking_config.json",
                   "datasets/custom/medical_terminology.json"}
FLAGS = dict(research_only=True, approved_for_patient_use=False,
             clinical_use_permitted=False, clinical_accuracy_measured=False,
             clinical_care_content_approved=False, generated_medical_advice=False,
             experimental_threshold_applied=False, emergency_screening_performed=False)
LIMITATIONS = [
    "Simulated academic research only; not for patient care.",
    "Sources are unreviewed clinical content; accepted research mappings are not clinical equivalence.",
    "A broader source is background only; missing information does not imply absence of disease.",
    "Cosine similarity is not diagnostic probability or validated medical relevance.",
    "Precomputed source navigation only; no raw source passages, treatment instructions or generated medical advice.",
    "Catalog integrity is a local consistency check, not authentication or clinical validation."
]
SHA = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z_[0-9a-f]{10}")
MAX_JSON = 30 * 1024 * 1024


class CatalogError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise CatalogError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stamp(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino


def no_duplicates(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "Duplicate JSON key")
        result[k] = v
    return result


def read_json(path):
    require(path.is_file() and path.stat().st_size <= MAX_JSON, "Missing or oversized JSON file: " + path.name)
    def reject_constant(value):
        raise CatalogError("Invalid numeric constant in JSON")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=no_duplicates,
                      parse_constant=reject_constant)


def digest_value(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def string(value, max_len=512):
    return isinstance(value, str) and 0 < len(value) <= max_len and not any(ord(c) < 32 for c in value)


def safe_path(root, relative):
    require(isinstance(relative, str) and "\\" not in relative and ":" not in relative,
            "Unsafe catalog relative path")
    p = PurePosixPath(relative)
    require(not p.is_absolute() and p.as_posix() == relative and p.parts
            and all(part not in (".", "..") for part in p.parts), "Unsafe catalog relative path")
    path = root.joinpath(*p.parts)
    require(not any(x.is_symlink() for x in [path, *path.parents] if x != root and root in x.parents)
            and path.resolve().is_relative_to(root), "Symlink or escaping project path")
    return path


def input_path(root, relative):
    require(relative in (PREDICTION, CONDITIONS)
            or any(relative.startswith(prefix) for prefix in (
                "datasets/custom/", BASE + "/", "datasets/medlineplus/", "datasets/icmr/",
                "datasets/who/", "reports/medical_dataset_inspection/")),
            "Unexpected catalog dependency path")
    require(not relative.startswith(CATALOG_DIR + "/"), "Catalog cannot depend on itself")
    return safe_path(root, relative)


def medline_url(value):
    if not string(value, 2048) or any(c.isspace() for c in value):
        return False
    try:
        u = urlsplit(value)
        return (u.scheme == "https" and u.netloc.lower() in ("medlineplus.gov", "www.medlineplus.gov")
                and u.path.startswith("/") and not u.query and not u.fragment
                and not u.path.casefold().startswith("/spanish/"))
    except ValueError:
        return False


def valid_labels(labels, expected=49):
    require(isinstance(labels, list) and len(labels) == expected
            and all(string(c, 180) and c == c.strip() for c in labels)
            and len(set(labels)) == expected and len({c.casefold() for c in labels}) == expected,
            "Invalid or duplicate disease labels")
    return labels


def prediction_labels(root, expected=49):
    obj = read_json(input_path(root, PREDICTION))
    # This validates the research manifest identity, not the model weights.
    require(isinstance(obj, dict) and obj.get("clinical_use_permitted") is False
            and obj.get("research_only") is True, "Prediction manifest is not research-only")
    return valid_labels(obj.get("disease_names"), expected)


def validate_identity(identity):
    require(isinstance(identity, dict) and set(identity) == set(IDENTITY_FIELDS)
            and all(digest_value(identity[k]) for k in IDENTITY_INPUTS)
            and all(isinstance(identity[k], str) and RUN_ID.fullmatch(identity[k]) is not None
                    for k in ("index_build_id", "corpus_build_id"))
            and identity["index_backend"] in ("faiss", "numpy"), "Invalid Phase 18 identity")
    return identity


def span(s):
    require(type(s["char_start"]) is int and type(s["char_end"]) is int
            and 0 <= s["char_start"] < s["char_end"] and digest_value(s["text_sha256"]),
            "Invalid source offsets or checksum")
    return {k: s[k] for k in ("char_start", "char_end", "text_sha256")}


def compact_packet(packet, condition, intent, identity):
    """Whitelist only metadata; identical projection is required when reading disk.

    The live Phase 18.8 engine already verified source text and offsets.
    This function rechecks scope, citations, flags and link schemas without
    depending on model libraries. It never publishes source text previews.
    """
    require(isinstance(packet, dict) and packet.get("phase") in ("18.8", "19.1")
            and packet.get("condition") == condition and packet.get("intent") == intent
            and intent in INTENTS and packet.get("identity") == identity
            and all(packet.get(k) is v for k, v in FLAGS.items())
            and packet.get("treatment_recommendations") == []
            and packet.get("score_type") == "cosine_similarity_not_clinical_confidence",
            "Invalid packet identity or research safety flags")
    groups = packet.get("source_groups")
    require(isinstance(groups, dict) and set(groups) == set(SCOPES), "Invalid packet scopes")
    output = {}
    for scope, (tier, decision) in SCOPES.items():
        group = groups[scope]
        sources = group["sources"]
        require(isinstance(sources, list) and len(sources) <= 10
                and type(group["retrieved_chunks"]) is int and type(group["scoped_chunks"]) is int
                and 0 <= len(sources) <= group["retrieved_chunks"] <= group["scoped_chunks"],
                "Invalid scope counts")
        if sources:
            require(group["retrieval_status"] == "results_found_research_only" and group["reason"] is None,
                    "Source scope incorrectly marked unavailable")
        else:
            require(group["retrieval_status"] == "insufficient_information"
                    and group["retrieved_chunks"] == 0 and group["reason"] in
                    ("no_accepted_research_mapping", "no_pending_candidate_mapping", "no_passages_above_research_score_filter"),
                    "Missing-source reason is inconsistent")
        cleaned, ids = [], set()
        for s in sources:
            require(s["mapping_scope"] == scope and s["approved_for_patient_use"] is False
                    and s["clinical_equivalence_verified"] is False
                    and string(s["document_id"], 256) and s["document_id"].startswith("medlineplus:")
                    and s["document_id"] not in ids and string(s["title"], 1024)
                    and medline_url(s["url"]) and medline_url(s["terms_url"])
                    and s["source_attribution"] == "Source: MedlinePlus, National Library of Medicine"
                    and string(s["snapshot_date"], 100)
                    and digest_value(s["source_file_sha256"]) and digest_value(s["document_text_sha256"]),
                    "Invalid source identity or link")
            ids.add(s["document_id"])
            score = s["best_cosine_similarity"]
            require(type(score) in (int, float) and -1.0001 <= score <= 1.0001 and math.isfinite(score),
                    "Invalid retrieval similarity")
            links = []
            require(isinstance(s["mapping_links"], list) and bool(s["mapping_links"]), "Missing scope mapping")
            for link in s["mapping_links"]:
                require(link["condition"] == condition and link["tier"] == tier and link["decision"] == decision
                        and string(link["candidate_id"], 256) and link["approved_for_patient_use"] is False
                        and link["clinical_equivalence_verified"] is False
                        and link.get("baseline_decision_reference") != "reject", "Scope mapping mismatch")
                links.append({k: link[k] for k in ("condition", "candidate_id", "tier", "decision",
                                                 "approved_for_patient_use", "clinical_equivalence_verified")})
            cites = []
            require(isinstance(s["retrieval_citations"], list) and bool(s["retrieval_citations"]), "Missing retrieval citation")
            for c in s["retrieval_citations"]:
                require(all(c[k] == s[k] for k in ("document_id", "title", "url", "source_attribution",
                            "terms_url", "document_text_sha256")) and c["source"] == "medlineplus"
                        and string(c["chunk_id"], 256) and c["chunk_id"].startswith("chunk_")
                        and (c["section_heading_at_start"] is None or string(c["section_heading_at_start"], 1024)),
                        "Citation source mismatch")
                cites.append(dict(span(c), **{k: c[k] for k in (
                    "chunk_id", "document_id", "title", "url", "source", "source_attribution",
                    "terms_url", "document_text_sha256", "section_heading_at_start")}))
            require(len({c["chunk_id"] for c in cites}) == len(cites), "Duplicate cited chunk")
            sections = []
            require(isinstance(s["matching_source_sections"], list), "Invalid sections")
            for section in s["matching_source_sections"]:
                require(section["preview"] is None and section["approved_for_patient_use"] is False
                        and section["section_clinically_reviewed"] is False and section["intent"] == intent
                        and string(section["heading"], 1024)
                        and section["source"] == "medlineplus"
                        and all(section[k] == s[k] for k in ("document_id", "url", "source_attribution", "document_text_sha256"))
                        and section["supporting_chunk_id"] in {c["chunk_id"] for c in cites}
                        and section["offset_basis"] == "normalized_local_xml_full_summary_unicode_characters",
                        "Unexpected preview or unbound section reference")
                sections.append(dict(span(section), **{k: section[k] for k in (
                    "heading", "intent", "source", "document_id", "document_text_sha256", "url",
                    "source_attribution", "offset_basis", "preview", "approved_for_patient_use",
                    "section_clinically_reviewed", "supporting_chunk_id", "preview_status")}))
                require(sections[-1]["preview_status"] in ("care_and_prevention_link_only",
                        "broader_context_link_only", "research_preview_not_requested"), "Unexpected preview state")
            section_status = ("explicit_heading_navigation_match" if sections else
                              "no_matching_explicit_heading_in_retrieved_passages")
            require(s["section_status"] == section_status, "Section status mismatch")
            cleaned.append(dict(**{k: s[k] for k in ("document_id", "title", "url", "source_attribution",
                "terms_url", "snapshot_date", "source_file_sha256", "document_text_sha256",
                "mapping_scope", "best_cosine_similarity", "approved_for_patient_use",
                "clinical_equivalence_verified")}, mapping_links=links, retrieval_citations=cites,
                matching_source_sections=sections, section_status=section_status))
        require(sum(len(s["retrieval_citations"]) for s in cleaned) <= group["retrieved_chunks"],
                "Citation count exceeds retrieved chunks")
        output[scope] = dict(**{k: group[k] for k in ("retrieval_status", "reason", "scoped_chunks",
                             "retrieved_chunks")}, sources=cleaned)
    status = ("reviewed_specific_research_sources_found" if output["reviewed-specific"]["sources"]
              else "pending_specific_sources_for_review" if output["specific-candidates"]["sources"]
              else "broader_context_sources_only" if output["reviewed-context"]["sources"] or output["context-candidates"]["sources"]
              else "insufficient_research_sources")
    require(packet["status"] == status, "Packet status disagrees with review scopes")
    return dict(project="ArogyaMitra AI", phase="19.1", condition=condition, intent=intent,
                status=status, source_groups=output, identity=deepcopy(identity), **FLAGS,
                treatment_recommendations=[], score_type="cosine_similarity_not_clinical_confidence",
                limitations=list(LIMITATIONS), retrieval_mode="offline_precomputed_source_navigation")


def validate_catalog(payload, labels, identity):
    require(isinstance(payload, dict) and set(payload) == {"schema_version", "phase", "identity", "model_classes", "intents", "packets"}
            and type(payload["schema_version"]) is int and payload["schema_version"] == 1
            and payload["phase"] == "19.1" and payload["identity"] == identity
            and payload["model_classes"] == labels and payload["intents"] == list(INTENTS)
            and isinstance(payload["packets"], list), "Invalid catalog header")
    expected = [(c, i) for c in sorted(labels) for i in INTENTS]
    require(len(payload["packets"]) == len(expected), "Incomplete condition/intent matrix")
    pairs = {}
    for (condition, intent), p in zip(expected, payload["packets"]):
        require(p == compact_packet(p, condition, intent, identity), "Catalog packet contains unexpected fields")
        pairs[(condition, intent)] = p
    return pairs


class OfflineMedicalCatalog:
    """Verified cached catalog with the Phase 18.8 describe/build_packet interface."""

    def __init__(self, root, *, expected=49, research_only=False):
        require(research_only is True, "Explicit research_only=True required")
        self.root = Path(root).resolve()
        self._pointer = safe_path(self.root, CATALOG_DIR + "/" + POINTER)
        pointer_hash = sha256(self._pointer)
        m = read_json(self._pointer)
        require(isinstance(m, dict) and set(m) == {"schema_version", "phase", "status", "catalog_build_id",
                    "identity", "model_classes", "intents", "packet_count", "input_files", "payload",
                    "packet_status_counts", "retrieval_threshold", "research_only", "approved_for_patient_use",
                    "clinical_accuracy_measured", "clinical_care_content_approved"}
                and type(m["schema_version"]) is int and m["schema_version"] == 1 and m["phase"] == "19.1"
                and m["status"] == "offline_research_catalog_ready"
                and m["research_only"] is True and m["approved_for_patient_use"] is False
                and m["clinical_accuracy_measured"] is False and m["clinical_care_content_approved"] is False,
                "Invalid catalog manifest")
        rid = m["catalog_build_id"]
        require(isinstance(rid, str) and RUN_ID.fullmatch(rid) is not None, "Invalid catalog build ID")
        ident = validate_identity(m["identity"])
        labels = valid_labels(m["model_classes"], expected)
        require(m["intents"] == list(INTENTS) and m["packet_count"] == expected * len(INTENTS),
                "Manifest matrix mismatch")
        deps = m["input_files"]
        require(isinstance(deps, dict) and REQUIRED_INPUTS <= set(deps)
                and all(digest_value(v) for v in deps.values()), "Missing or invalid input hashes")
        require(all(deps[path] == ident[k] for k, path in IDENTITY_INPUTS.items()), "Identity hash mismatch")
        chunk_manifest = read_json(input_path(self.root, IDENTITY_INPUTS["chunk_manifest_sha256"]))
        if chunk_manifest.get("mapping_mode") == "coverage-proposal":
            require(BASE + "/mapping_coverage/coverage_manifest.json" in deps, "Missing coverage proposal dependency")
        run = CATALOG_DIR + "/runs/" + rid
        inner = safe_path(self.root, run + "/" + POINTER)
        payload_path = safe_path(self.root, run + "/" + PAYLOAD)
        rec = m["payload"]
        require(isinstance(rec, dict) and set(rec) == {"path", "sha256", "size_bytes"}
                and rec["path"] == run + "/" + PAYLOAD and digest_value(rec["sha256"])
                and type(rec["size_bytes"]) is int and 0 < rec["size_bytes"] <= MAX_JSON
                and payload_path.stat().st_size == rec["size_bytes"], "Invalid catalog payload record")
        self._hashes = {input_path(self.root, p): h for p, h in deps.items()}
        self._hashes.update({self._pointer: pointer_hash, inner: pointer_hash, payload_path: rec["sha256"]})
        self._stamps = {p: stamp(p) for p in self._hashes}
        for path, h in self._hashes.items():
            require(sha256(path) == h, "Catalog dependency changed: " + path.name + ". Rebuild catalog in env_rag.")
        require(prediction_labels(self.root, expected) == labels, "Locked prediction label order mismatch")
        idx = read_json(input_path(self.root, IDENTITY_INPUTS["index_manifest_sha256"]))
        corpus = read_json(input_path(self.root, BASE + "/corpus_manifest.json"))
        require(idx["index_build_id"] == ident["index_build_id"] and idx["backend"] == ident["index_backend"]
                and idx["chunk_manifest_sha256"] == ident["chunk_manifest_sha256"]
                and corpus["build_id"] == ident["corpus_build_id"]
                and chunk_manifest["corpus_build_id"] == ident["corpus_build_id"], "Upstream build identity mismatch")
        policy = read_json(input_path(self.root, IDENTITY_INPUTS["retrieval_policy_sha256"]))
        threshold = m["retrieval_threshold"]
        require(type(threshold) in (int, float) and 0 <= threshold <= 1
                and threshold == policy["min_cosine_similarity"], "Retrieval threshold mismatch")
        self._packets = validate_catalog(read_json(payload_path), labels, ident)
        require(dict(Counter(p["status"] for p in self._packets.values())) == m["packet_status_counts"],
                "Packet status count mismatch")
        self._manifest = deepcopy(m)
        self._labels = tuple(labels)
        self._assert_current()

    def _assert_current(self):
        try:
            require(all(stamp(p) == s for p, s in self._stamps.items()),
                    "Catalog inputs changed. Rebuild in env_rag and restart reader.")
            # Hash active and versioned manifests; unchanged bulk inputs are
            # checked via filesystem stamps after full startup verification.
            require(all(sha256(p) == h for p, h in self._hashes.items() if p.name.endswith("_manifest.json")),
                    "Catalog manifest changed. Restart reader.")
        except OSError as exc:
            raise CatalogError("Catalog input missing or inaccessible. Rebuild and restart.") from exc

    def describe(self):
        self._assert_current()
        m = self._manifest
        return dict(project="ArogyaMitra AI", phase="19.1", status=m["status"],
                    catalog_build_id=m["catalog_build_id"], identity=deepcopy(m["identity"]),
                    conditions=list(self._labels), intents=list(INTENTS), packet_count=m["packet_count"],
                    packet_status_counts=deepcopy(m["packet_status_counts"]),
                    retrieval_threshold=m["retrieval_threshold"], backend="offline_json",
                    research_only=True, approved_for_patient_use=False, clinical_accuracy_measured=False,
                    clinical_care_content_approved=False, runtime_embedding_required=False,
                    clinical_use_permitted=False)

    def build_packet(self, condition, *, intent="overview", research_only=False, previews=False):
        require(research_only is True and previews is False, "Explicit research-only source links; previews disabled")
        require(isinstance(condition, str) and isinstance(intent, str)
                and (condition, intent) in self._packets, "Unknown exact condition label or intent")
        self._assert_current()
        return deepcopy(self._packets[(condition, intent)])
