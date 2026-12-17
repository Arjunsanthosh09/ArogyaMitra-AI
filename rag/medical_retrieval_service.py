"""Research-only semantic retrieval over the verified Phase 18.5 index.

Load once per process. No external inference, patient records, model changes,
generated medical advice, SQL writes or automatic fallback across review scopes.
The runtime expects locally generated, trusted artifacts from earlier phases.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .build_medical_index import BASE, CONFIG, index_files, load_verified_index, vector_row
from .chunk_index_loader import load_verified_chunks, verified_run, verify_inputs
from .document_loader import read_json, require, sha_text, verify_sha
from .embedding_model import BGEEncoder, MODEL_FILES, load_embedding_config, validate_normalized_vectors
from .inspect_medical_datasets import digest
from .retrieval_policy import MODES, POLICY_PATH, canonical_condition, load_policy, matching_links, rank_results

LIMITATIONS = (
    "Academic research only. Not for patient care or real patient input.",
    "Cosine similarity is not a probability, diagnostic confidence or a validated relevance measure.",
    "Condition associations are document-level candidates or baseline research decisions, not clinical evidence.",
    "The minimum score is an uncalibrated engineering filter; it cannot establish sufficient medical information.",
    "No diagnosis, treatment, emergency assessment, or generated answer is performed."
)
MODEL_IDENTITY = ("model_id", "revision", "dimension", "max_tokens", "pooling", "normalization",
                  "device", "document_prefix", "query_instruction", "model_file_hashes")


def _file_stamp(path):
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


def _verify_encoder(encoder, stored, config):
    current = encoder.metadata
    expected = dict(model_id=config["model_id"], revision=config["model_revision"],
                    dimension=config["dimension"], max_tokens=config["max_tokens"],
                    pooling="cls", normalization="l2", device="cpu", document_prefix="",
                    query_instruction=config["query_instruction"])
    require(encoder.dimension == config["dimension"] and encoder.max_tokens == config["max_tokens"]
            and all(stored.get(k) == v and current.get(k) == v for k, v in expected.items()),
            "Query encoder differs from the model used to build the index")
    hashes = stored.get("model_file_hashes")
    require(isinstance(hashes, dict) and set(hashes) == set(MODEL_FILES)
            and all(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)
                    for h in hashes.values())
            and hashes == current.get("model_file_hashes"),
            "Cached model/tokenizer file hashes differ from indexed checkpoint")
    encoder.verify_model_files()


class MedicalRetrievalService:
    """Cache a verified in-memory snapshot, refusing subsequent on-disk changes.

    The caller must explicitly opt in to research use on every search. The
    engine cannot identify all real patient information; never expose it to
    patients or feed personal/clinical records to this prototype.
    """

    def __init__(self, root, *, encoder_factory=BGEEncoder, expected=49):
        root = Path(root).resolve()
        self._lock = threading.RLock()
        self._policy_path = root / POLICY_PATH
        policy_hash = digest(self._policy_path)
        self._policy = load_policy(self._policy_path)
        saved = load_verified_index(root, expected=expected)
        # Replay chunks to attach original source spans. No edits to Phase 18.5.
        upstream = load_verified_chunks(root, expected=expected)
        m = saved["manifest"]
        require(upstream["manifest_hash"] == m["chunk_manifest_sha256"]
                and upstream["manifest"]["chunk_build_id"] == m["chunk_build_id"],
                "Index and chunks changed while loading")
        vm, vh, run, index_inputs = verified_run(root / BASE, "index_manifest.json",
                                                  "index_build_id", index_files(m["backend"]))
        require(vm == m and vh == saved["manifest_hash"], "Index changed while loading")
        config_path = root / CONFIG
        verify_sha(config_path, m["embedding_config_sha256"])
        config = load_embedding_config(config_path)
        stored_model = read_json(run / "embedding_model_metadata.json")
        require(stored_model.get("backend") == m["backend"], "Stored model backend mismatch")
        encoder = encoder_factory(config, allow_download=False)
        _verify_encoder(encoder, stored_model, config)
        self._encoder = encoder
        self._config = config
        self._model_metadata = deepcopy(stored_model)
        self._index = saved["index"]
        self._rows = deepcopy(saved["rows"])
        self._manifest = deepcopy(m)
        self._manifest_hash = vh
        self._policy_hash = policy_hash
        self._conditions = tuple(sorted(upstream["conditions"]))
        lookup = {c["chunk_id"]: c for c in upstream["chunks"]}
        self._texts = {}
        for i, row in enumerate(self._rows):
            chunk = lookup.get(row["chunk_id"])
            require(chunk is not None and row == vector_row(chunk, i, row["token_count"])
                    and chunk["source"] == "medlineplus"
                    and chunk["eligible_for_research_index"] is True
                    and chunk["research_only"] is True and chunk["approved_for_patient_use"] is False
                    and sha_text(chunk["text"]) == row["text_sha256"]
                    and len(chunk["text"]) == row["char_end"] - row["char_start"],
                    "Source passage mismatch")
            self._texts[row["chunk_id"]] = chunk["text"]
        inputs = index_inputs + upstream["input_hashes"] + [
            (config_path, m["embedding_config_sha256"]), (self._policy_path, policy_hash)]
        self._inputs = {}
        for path, h in inputs:
            require(path not in self._inputs or self._inputs[path] == h, "Inconsistent input digests")
            self._inputs[path] = h
        self._stamps = {path: _file_stamp(path) for path in self._inputs}
        verify_inputs(self._inputs.items())
        require(all(_file_stamp(p) == s for p, s in self._stamps.items()), "Inputs changed while loading")
        self._pointers = {p: h for p, h in self._inputs.items() if p.name.endswith("_manifest.json")}
        self._scopes = defaultdict(dict)
        for mode in MODES[1:]:
            for condition in self._conditions:
                self._scopes[mode][condition] = {
                    i: links for i, row in enumerate(self._rows)
                    if (links := matching_links(row, mode, condition))
                }
        self._index.vectors.flags.writeable = False
        self._assert_current()

    def _assert_current(self):
        # Trusted snapshot; cheap per-query stat checks, plus manifest hashes.
        # A change requires a fresh service instance; never silently refresh.
        try:
            require(all(_file_stamp(p) == s for p, s in self._stamps.items()),
                    "Retrieval inputs changed. Rebuild if needed and restart retrieval.")
            require(all(digest(p) == h for p, h in self._pointers.items()),
                    "Active manifest changed. Restart retrieval.")
        except OSError as exc:
            raise RuntimeError("Retrieval input missing or inaccessible; restart after verification") from exc

    def describe(self):
        with self._lock:
            self._assert_current()
            return dict(phase="18.6", index_build_id=self._manifest["index_build_id"],
                        index_manifest_sha256=self._manifest_hash,
                        retrieval_policy_sha256=self._policy_hash,
                        index_backend=self._manifest["backend"], indexed_chunks=len(self._rows),
                        conditions=list(self._conditions), modes=list(MODES),
                        mode_coverage={m: sum(bool(v) for v in self._scopes[m].values()) for m in MODES[1:]},
                        policy=deepcopy(self._policy),
                        research_only=True, approved_for_patient_use=False,
                        clinical_accuracy_measured=False, limitations=list(LIMITATIONS))

    def condition_coverage(self):
        with self._lock:
            self._assert_current()
            return [dict(condition=c, **{mode.replace("-", "_"): len(self._scopes[mode][c])
                                        for mode in MODES[1:]}) for c in self._conditions]

    def search(self, query, *, research_only=False, mode="general", condition=None, top_k=None):
        require(research_only is True, "Explicit research_only=True is required; no patient use")
        require(isinstance(mode, str) and mode in MODES, "Invalid research retrieval mode")
        require(isinstance(query, str) and bool(query.strip()) and "\x00" not in query
                and len(query) <= self._policy["max_query_characters"],
                "Invalid or oversized research query")
        query = query.strip()
        if top_k is None:
            top_k = self._policy["default_top_k"]
        require(type(top_k) is int and 1 <= top_k <= self._policy["max_top_k"], "Invalid top-k")
        if mode == "general":
            require(condition is None, "General search does not accept a condition filter")
        else:
            condition = canonical_condition(condition, self._conditions)
        with self._lock:
            self._assert_current()
            # Counts include BGE query instruction and special tokens.
            counts = self._encoder.token_counts([query], query=True)
            require(len(counts) == 1 and type(counts[0]) is int
                    and 1 <= counts[0] <= self._encoder.max_tokens,
                    "Research query exceeds tokenizer limit or is invalid; no truncation")
            scope = None if mode == "general" else self._scopes[mode][condition]
            scoped_count = len(self._rows) if scope is None else len(scope)
            output = dict(phase="18.6", status="insufficient_information", reason=None,
                mode=mode, condition=condition, top_k=top_k, query_tokens=counts[0],
                index_build_id=self._manifest["index_build_id"], index_manifest_sha256=self._manifest_hash,
                retrieval_policy_sha256=self._policy_hash, backend=self._manifest["backend"],
                score_type="cosine_similarity", min_cosine_similarity=self._policy["min_cosine_similarity"],
                threshold_calibrated=False, indexed_chunks=len(self._rows), scoped_chunks=scoped_count,
                returned_count=0, results=[], filter_counts={}, research_only=True,
                approved_for_patient_use=False, clinical_accuracy_measured=False,
                emergency_screening_performed=False, limitations=list(LIMITATIONS))
            if scoped_count == 0:
                output["reason"] = ("no_accepted_research_mapping" if mode.startswith("reviewed-")
                                    else "no_pending_candidate_mapping")
                self._assert_current()
                return output
            vec = self._encoder.encode([query], query=True)
            validate_normalized_vectors(vec, rows=1, dimension=self._config["dimension"])
            # The index has 2,688 vectors: search all, then scope before top-k.
            # This prevents mapped passages being hidden by unrelated global top-k hits.
            scores, ids = self._index.search(vec, k=len(self._rows))
            scored = [(self._rows[int(i)], float(s), [] if scope is None else scope[int(i)])
                      for s, i in zip(scores[0], ids[0]) if scope is None or int(i) in scope]
            require(len(scored) == scoped_count, "Scope coverage mismatch")
            kept, counts = rank_results(scored, self._policy, top_k)
            output["filter_counts"] = counts
            label = ("general_information_only" if mode == "general" else
                     "pending_document_mapping_candidate" if mode.endswith("-candidates") else
                     "accepted_baseline_research_mapping")
            for rank, (row, score, links) in enumerate(kept, 1):
                text = self._texts[row["chunk_id"]]
                require(sha_text(text) == row["text_sha256"], "Cached passage hash mismatch")
                output["results"].append(dict(
                    rank=rank, score=score, association_scope=label,
                    matching_mapping_links=deepcopy(links), passage=text,
                    citation={k: row[k] for k in (
                        "chunk_id", "document_id", "title", "url", "source", "source_attribution",
                        "terms_url", "text_sha256", "document_text_sha256", "char_start", "char_end",
                        "section_heading_at_start")}, approved_for_patient_use=False,
                    clinical_equivalence_verified=False, research_only=True))
            output["returned_count"] = len(kept)
            if kept:
                output["status"] = "results_found_research_only"
            else:
                output["reason"] = "no_passages_above_research_score_filter"
            self._assert_current()
            return output
