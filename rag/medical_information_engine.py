"""Phase 18.8: verified research information packets from fixed condition labels.

No generated remedies, clinical triage, model-score interpretation, real patient
input, or database operations. This is an offline source-navigation engine.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .chunk_index_loader import load_verified_chunks
from .citation_builder import section_reference, verified_citation
from .document_loader import require, verify_sha
from .evidence_selector import INTENTS, POLICY, SCOPES, exact_sections, load_policy
from .inspect_medical_datasets import digest
from .medical_retrieval_service import MedicalRetrievalService
from .retrieval_policy import canonical_condition

LIMITATIONS = [
    "Academic research only; never use these packets for diagnosis or patient care.",
    "Pending mapping candidates and accepted research mappings have different review scopes.",
    "Even an accepted research mapping does not establish clinical equivalence or approval.",
    "Retrieval similarity is not a disease probability or validated medical relevance score.",
    "Heading matches are navigational hints, not confirmation that a section answers a medical question.",
    "Optional whole-section previews are unreviewed local XML excerpts, never care instructions.",
    "Care and prevention return source links only; no treatment, dose, self-care plan or decision about seeing a doctor.",
    "Only existing verified MedlinePlus XML extraction is searched; no PDF guideline or web lookup.",
]


class MedicalInformationEngine:
    def __init__(self, root, *, retrieval_factory=MedicalRetrievalService, expected=49):
        self.root = Path(root).resolve()
        self._retrieval = retrieval_factory(self.root, expected=expected)
        info = self._retrieval.describe()
        require(info["research_only"] is True and info["approved_for_patient_use"] is False,
                "Unapproved retrieval scope")
        self._conditions = tuple(info["conditions"])
        self._identity = {k: info[k] for k in ("index_build_id", "index_manifest_sha256",
                                             "retrieval_policy_sha256", "index_backend")}
        self._policy_file = self.root / POLICY
        self._policy_hash = digest(self._policy_file)
        self._policy = load_policy(self._policy_file, info["policy"])
        # Independently replay all source offsets and mapping metadata at startup.
        upstream = load_verified_chunks(self.root, expected=expected)
        require(upstream["manifest_hash"] == self._retrieval._manifest["chunk_manifest_sha256"]
                and sorted(upstream["conditions"]) == sorted(self._conditions),
                "Source and retrieval snapshot differ")
        self._identity.update(chunk_manifest_sha256=upstream["manifest_hash"],
                              corpus_build_id=upstream["manifest"]["corpus_build_id"],
                              care_information_policy_sha256=self._policy_hash)
        self._chunks = {c["chunk_id"]: c for c in upstream["chunks"]}
        self._documents = {d["document_id"]: d for d in upstream["documents"]}
        require(len(self._chunks) == len(upstream["chunks"])
                and len(self._documents) == len(upstream["documents"]), "Duplicate source identifiers")
        self._assert_current()

    def _assert_current(self):
        self._retrieval._assert_current()
        verify_sha(self._policy_file, self._policy_hash)

    def describe(self):
        self._assert_current()
        return dict(project="ArogyaMitra AI", phase="18.8", **self._identity,
                    conditions=list(self._conditions), intents=list(INTENTS),
                    scope_coverage=self._retrieval.describe()["mode_coverage"],
                    retrieval_threshold=self._retrieval.describe()["policy"]["min_cosine_similarity"],
                    experimental_threshold_applied=False, research_only=True,
                    approved_for_patient_use=False, clinical_accuracy_measured=False)

    def condition_coverage(self):
        self._assert_current()
        return self._retrieval.condition_coverage()

    def build_packet(self, condition, *, intent="overview", research_only=False, previews=False):
        require(research_only is True, "Explicit research_only=True is required")
        require(type(previews) is bool and intent in INTENTS, "Invalid research information request")
        condition = canonical_condition(condition, self._conditions)
        self._assert_current()
        # No patient symptom text, history, demographics or probabilities enter retrieval.
        query = condition + " " + self._policy["intents"][intent]
        groups = {}
        for scope in SCOPES:
            r = self._retrieval.search(query, research_only=True, mode=scope,
                                       condition=condition, top_k=self._policy["top_k_per_scope"])
            require(r["condition"] == condition and r["mode"] == scope
                    and r["research_only"] is True and r["approved_for_patient_use"] is False
                    and all(r[k] == self._identity[k] for k in
                            ("index_build_id", "index_manifest_sha256", "retrieval_policy_sha256"))
                    and r["returned_count"] == len(r["results"]), "Retrieval packet mismatch")
            by_doc = {}
            for result in r["results"]:
                c = result["citation"]
                chunk = self._chunks.get(c["chunk_id"])
                doc = self._documents.get(c["document_id"])
                require(chunk is not None and doc is not None, "Source not in verified corpus")
                citation = verified_citation(result, chunk, doc, condition=condition, scope=scope)
                if c["document_id"] not in by_doc:
                    if len(by_doc) >= self._policy["max_sources_per_scope"]:
                        continue
                    by_doc[c["document_id"]] = dict(document_id=c["document_id"], title=c["title"],
                        url=c["url"], source_attribution=c["source_attribution"], terms_url=c["terms_url"],
                        snapshot_date=doc["snapshot_date"], source_file_sha256=doc["source_file_sha256"],
                        document_text_sha256=doc["text_sha256"],
                        mapping_scope=scope, mapping_links=deepcopy(result["matching_mapping_links"]),
                        best_cosine_similarity=result["score"], retrieval_citations=[],
                        matching_source_sections=[], section_status="no_matching_explicit_heading_in_retrieved_passages",
                        approved_for_patient_use=False, clinical_equivalence_verified=False)
                source = by_doc[c["document_id"]]
                source["retrieval_citations"].append(citation)
                sections = exact_sections(doc, intent, support_start=c["char_start"], support_end=c["char_end"])
                seen = {s["char_start"] for s in source["matching_source_sections"]}
                for section in sections:
                    if section["char_start"] in seen or len(seen) >= self._policy["max_sections_per_source"]:
                        continue
                    ref = section_reference(doc, section, intent=intent, scope=scope, preview=previews,
                                            max_chars=self._policy["max_preview_characters"])
                    ref["supporting_chunk_id"] = c["chunk_id"]
                    source["matching_source_sections"].append(ref)
                    seen.add(section["char_start"])
                if seen:
                    source["section_status"] = "explicit_heading_navigation_match"
            groups[scope] = dict(retrieval_status=r["status"], reason=r["reason"],
                scoped_chunks=r["scoped_chunks"], retrieved_chunks=r["returned_count"],
                sources=list(by_doc.values()))
        # Scope statuses do not imply verified answers or sufficient medical evidence.
        if groups["reviewed-specific"]["sources"]:
            status = "reviewed_specific_research_sources_found"
        elif groups["specific-candidates"]["sources"]:
            status = "pending_specific_sources_for_review"
        elif groups["reviewed-context"]["sources"] or groups["context-candidates"]["sources"]:
            status = "broader_context_sources_only"
        else:
            status = "insufficient_research_sources"
        self._assert_current()
        return dict(project="ArogyaMitra AI", phase="18.8", condition=condition, intent=intent,
                    status=status, source_groups=groups, identity=deepcopy(self._identity),
                    research_only=True, approved_for_patient_use=False,
                    clinical_accuracy_measured=False, clinical_use_permitted=False,
                    clinical_care_content_approved=False, treatment_recommendations=[],
                    emergency_screening_performed=False, generated_medical_advice=False,
                    score_type="cosine_similarity_not_clinical_confidence",
                    experimental_threshold_applied=False, limitations=list(LIMITATIONS))
