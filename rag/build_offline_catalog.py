"""Build the Phase 19.1 source-navigation catalog in env_rag, not Flask."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.medical_information_engine import MedicalInformationEngine
from rag.offline_catalog import (CATALOG_DIR, POINTER, PAYLOAD, PREDICTION, INTENTS,
    IDENTITY_FIELDS, IDENTITY_INPUTS, REQUIRED_INPUTS, OfflineMedicalCatalog, compact_packet,
    input_path, prediction_labels, require, safe_path, sha256, validate_identity, validate_catalog)
from rag.evidence_selector import POLICY

REPORT = "reports/offline_medical_catalog/catalog_build_summary.json"


def write_json(path, data):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (".tmp_" + uuid.uuid4().hex + ".json")
    try:
        write_json(tmp, data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def build_catalog(root, *, research_only=False, engine_factory=MedicalInformationEngine, expected=49):
    require(research_only is True, "Explicit research_only=True required")
    root = Path(root).resolve()
    model_path = input_path(root, PREDICTION)
    model_sha = sha256(model_path)
    labels = prediction_labels(root, expected)
    engine = engine_factory(root, expected=expected)
    info = engine.describe()
    require(info["research_only"] is True and info["approved_for_patient_use"] is False
            and info["clinical_accuracy_measured"] is False and info["experimental_threshold_applied"] is False
            and sorted(info["conditions"]) == sorted(labels) and info["intents"] == list(INTENTS),
            "Medical engine and locked model labels differ")
    identity = validate_identity({k: info[k] for k in IDENTITY_FIELDS})
    # Phase 18.6 already recorded and verified the complete input set, including
    # source snapshots, mapping decisions, index files and report provenance.
    # Reuse that verified set, adding the Phase 18.8 and prediction manifests.
    paths = dict(engine._retrieval._inputs)
    paths[root / POLICY] = identity["care_information_policy_sha256"]
    paths[model_path] = model_sha
    deps = {}
    for p, h in paths.items():
        rel = Path(p).relative_to(root).as_posix()
        path = input_path(root, rel)
        require(sha256(path) == h, "Upstream input changed: " + rel)
        deps[rel] = h
    require(REQUIRED_INPUTS <= set(deps) and all(deps[p] == identity[k]
            for k, p in IDENTITY_INPUTS.items()), "Verified input set incomplete")
    engine._retrieval._encoder.verify_model_files()
    packets = []
    requests = [(c, i) for c in sorted(labels) for i in INTENTS]
    for n, (condition, intent) in enumerate(requests, 1):
        raw = engine.build_packet(condition, intent=intent, research_only=True, previews=False)
        packets.append(compact_packet(raw, condition, intent, identity))
        if n % 25 == 0 or n == len(requests):
            print(f"Catalog packets verified: {n}/{len(requests)}", flush=True)
    payload = dict(schema_version=1, phase="19.1", identity=identity,
                   model_classes=labels, intents=list(INTENTS), packets=packets)
    validate_catalog(payload, labels, identity)
    # Build immutable run directory; switch pointer only after all packets and
    # upstream artifacts have passed verification. Keep prior runs for audit.
    base = safe_path(root, CATALOG_DIR)
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:10]
    stage = Path(tempfile.mkdtemp(prefix=".stage_", dir=runs))
    final = runs / rid
    try:
        write_json(stage / PAYLOAD, payload)
        record = dict(path=CATALOG_DIR + "/runs/" + rid + "/" + PAYLOAD,
                      sha256=sha256(stage / PAYLOAD), size_bytes=(stage / PAYLOAD).stat().st_size)
        status_counts = dict(Counter(p["status"] for p in packets))
        manifest = dict(schema_version=1, phase="19.1", status="offline_research_catalog_ready",
                        catalog_build_id=rid, identity=identity, model_classes=labels,
                        intents=list(INTENTS), packet_count=len(packets), input_files=deps,
                        payload=record, packet_status_counts=status_counts,
                        retrieval_threshold=info["retrieval_threshold"], research_only=True,
                        approved_for_patient_use=False, clinical_accuracy_measured=False,
                        clinical_care_content_approved=False)
        write_json(stage / POINTER, manifest)
        # Roundtrip every payload before selecting the new run.
        from rag.offline_catalog import read_json
        require(read_json(stage / PAYLOAD) == payload and read_json(stage / POINTER) == manifest,
                "Catalog serialization failed")
        engine.describe()
        engine._retrieval._encoder.verify_model_files()
        require(prediction_labels(root, expected) == labels, "Prediction manifest label change")
        for rel, h in deps.items():
            require(sha256(input_path(root, rel)) == h, "Upstream changed during build: " + rel)
        os.replace(stage, final)
        atomic_json(base / POINTER, manifest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    reader = OfflineMedicalCatalog(root, expected=expected, research_only=True)
    verify = reader.describe()
    require(verify["catalog_build_id"] == rid, "Catalog changed during publication")
    available = [p for p in packets if p["status"] != "insufficient_research_sources"]
    by_intent = {intent: sum(p["intent"] == intent for p in available) for intent in INTENTS}
    report = dict(verify, condition_count=len(labels), intent_count=len(INTENTS),
                  verified_packets=len(packets), source_available_packets=len(available),
                  insufficient_packets=len(packets) - len(available), available_by_intent=by_intent,
                  catalog_payload_bytes=record["size_bytes"], verified_dependency_files=len(deps),
                  model_label_order_verified=True, standard_library_reader_verified=True,
                  runtime_policy_modified=False, preview_text_included=False,
                  treatment_recommendations_generated=0, model_retraining_performed=False,
                  limitation="Technical verification only; no human relevance review, clinical validation or approval.")
    atomic_json(root / REPORT, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-only", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if not args.research_only:
        parser.error("--research-only is required")
    try:
        print(json.dumps(build_catalog(args.root, research_only=True), indent=2, ensure_ascii=True))
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
