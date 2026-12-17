"""Offline Phase 19.1 contract tests with Phase 18.8 synthetic corpus and real search."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import test_medical_information as previous
from test_medical_retrieval import ControlledEncoder
from rag.medical_information_engine import MedicalInformationEngine
from rag.medical_retrieval_service import MedicalRetrievalService
from rag.build_offline_catalog import build_catalog
from rag.offline_catalog import (BASE, CATALOG_DIR, PREDICTION, POINTER, INTENTS, CatalogError,
    OfflineMedicalCatalog, compact_packet, read_json, sha256, safe_path, validate_catalog)


def load_file(module_name, relative):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / relative)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


adapter = load_file("phase191_adapter_test", "app/services/care_recommendation.py")
flask_hook = load_file("phase191_hook_test", "app/services/offline_medical_catalog.py")


class AppFixture:
    def __init__(self):
        self.config = {}
        self.extensions = {}


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous.EngineTests.setUpClass()
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "fixture"
        shutil.copytree(previous.EngineTests.root, cls.root)
        # Phase 13 production flags are explicit. Older synthetic setup omitted them.
        p = cls.root / PREDICTION
        obj = json.loads(p.read_text())
        obj.update(research_only=True, clinical_use_permitted=False)
        p.write_text(json.dumps(obj), encoding="utf-8")
        cls.report = build_catalog(cls.root, research_only=True, engine_factory=lambda root, **kw:
            MedicalInformationEngine(root, retrieval_factory=lambda path, **opts:
                MedicalRetrievalService(path, encoder_factory=ControlledEncoder, **opts), **kw))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        previous.EngineTests.tearDownClass()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "copy"
        shutil.copytree(self.root, self.work)

    def reader(self):
        return OfflineMedicalCatalog(self.work, research_only=True)

    def manifest(self):
        return read_json(self.work / CATALOG_DIR / POINTER)

    def mutate_payload(self, modify):
        # Exercise contract checks even when a changed JSON and manifest carry
        # matching checksums. This is not cryptographic authentication.
        m = self.manifest()
        path = self.work / m["payload"]["path"]
        data = read_json(path)
        modify(data)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        m["payload"]["sha256"] = sha256(path)
        m["payload"]["size_bytes"] = path.stat().st_size
        for p in (self.work / CATALOG_DIR / POINTER, path.parent / POINTER):
            p.write_text(json.dumps(m), encoding="utf-8")

    def test_full_matrix_and_safe_packets(self):
        reader = self.reader()
        d = reader.describe()
        self.assertEqual(d["packet_count"], 245)
        self.assertFalse(d["runtime_embedding_required"])
        self.assertFalse(d["approved_for_patient_use"])
        self.assertEqual(self.report["verified_packets"],245)
        for name in d["conditions"]:
            for intent in INTENTS:
                packet = reader.build_packet(name,intent=intent,research_only=True)
                self.assertEqual(packet["condition"],name)
                self.assertEqual(packet["intent"],intent)
                self.assertEqual(packet["treatment_recommendations"],[])
                self.assertTrue(all(s["preview"] is None for g in packet["source_groups"].values()
                    for src in g["sources"] for s in src["matching_source_sections"]))

    def test_pending_reviewed_context_missing(self):
        reader = self.reader()
        p = reader.build_packet("Anemia", research_only=True)
        self.assertEqual(p["status"],"pending_specific_sources_for_review")
        self.assertFalse(p["source_groups"]["reviewed-specific"]["sources"])
        p = reader.build_packet("Pneumonia", research_only=True)
        self.assertEqual(p["status"],"reviewed_specific_research_sources_found")
        p = reader.build_packet("Acute pulmonary edema", research_only=True)
        self.assertEqual(p["status"],"broader_context_sources_only")
        p = reader.build_packet("Myocarditis", research_only=True)
        self.assertEqual(p["status"],"insufficient_research_sources")

    def test_no_general_query_or_preview(self):
        reader = self.reader()
        for args in (dict(condition="Anemia"), dict(condition="anemia",research_only=True),
                     dict(condition="my symptoms",research_only=True),
                     dict(condition="Anemia",intent="prescribe",research_only=True),
                     dict(condition="Anemia",previews=True,research_only=True)):
            with self.assertRaises(CatalogError):
                reader.build_packet(**args)
        with self.assertRaises(CatalogError):
            OfflineMedicalCatalog(self.work)

    def test_mutation_of_return_value_does_not_change_cache(self):
        reader = self.reader()
        p = reader.build_packet("Anemia", research_only=True)
        p["source_groups"].clear()
        self.assertTrue(reader.build_packet("Anemia", research_only=True)["source_groups"])

    def test_missing_or_stale_model_manifest(self):
        p = self.work / PREDICTION
        p.write_bytes(p.read_bytes() + b" ")
        with self.assertRaises(CatalogError):
            self.reader()

    def test_stale_input_after_reader_load(self):
        reader = self.reader()
        p = self.work / "datasets/custom/retrieval_config.json"
        p.write_bytes(p.read_bytes()+b" ")
        with self.assertRaises(CatalogError):
            reader.build_packet("Anemia", research_only=True)

    def test_payload_hash_mismatch(self):
        p = self.work / self.manifest()["payload"]["path"]
        p.write_bytes(p.read_bytes()+b" ")
        with self.assertRaises(CatalogError):
            self.reader()

    def test_manifest_pointer_mismatch(self):
        p = self.work / CATALOG_DIR / POINTER
        p.write_bytes(p.read_bytes()+b" ")
        with self.assertRaises(CatalogError):
            self.reader()

    def test_missing_packet_even_with_updated_hash(self):
        self.mutate_payload(lambda d:d["packets"].pop())
        with self.assertRaises(CatalogError):
            self.reader()

    def test_unapproved_packet_rejected(self):
        self.mutate_payload(lambda d:d["packets"][0].update(approved_for_patient_use=True))
        with self.assertRaises(CatalogError):
            self.reader()

    def test_unexpected_medical_content_field_rejected(self):
        self.mutate_payload(lambda d:d["packets"][0].update(unsafe_extra_field="Artificial test content"))
        with self.assertRaises(CatalogError):
            self.reader()

    def test_relabel_pending_as_reviewed_rejected(self):
        def modify(d):
            p = next(p for p in d["packets"] if p["condition"]=="Anemia" and p["intent"]=="overview")
            source = p["source_groups"]["specific-candidates"]["sources"][0]
            source["mapping_scope"]="reviewed-specific"
        self.mutate_payload(modify)
        with self.assertRaises(CatalogError):
            self.reader()

    def test_unsafe_url_rejected(self):
        def modify(d):
            p = next(p for p in d["packets"] if p["condition"]=="Anemia" and p["intent"]=="overview")
            p["source_groups"]["specific-candidates"]["sources"][0]["url"]="https://evil.test/"
        self.mutate_payload(modify)
        with self.assertRaises(CatalogError):
            self.reader()

    def test_stdlib_cli_with_site_packages_disabled(self):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        cmd = [sys.executable,"-S",str(ROOT/"rag/verify_offline_catalog.py"),"--root",str(self.work),"--research-only"]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(res.returncode,0,res.stderr)
        self.assertEqual(json.loads(res.stdout)["packet_count"],245)

    def test_existing_phase18_adapter_works(self):
        reader = self.reader()
        record=dict(stage="result",state=dict(stage="result",result=dict(
            status="research_assessment_ready",warning_labels=[],
            prediction=dict(candidates=[dict(condition="Anemia",score=.8)]))))
        output=adapter.build_care_information(record,reader,confirmed_simulated_input=True)
        self.assertEqual(output["status"],"research_information_packet_ready")
        self.assertFalse(output["approved_for_patient_use"])
        self.assertEqual(len(output["condition_information"][0]["information"]),2)
        record["state"]["result"]["warning_labels"]=["fixture warning"]
        self.assertEqual(adapter.build_care_information(record,reader,confirmed_simulated_input=True)
                         ["status"],"blocked_no_accepted_research_result")

    def test_optional_flask_hook(self):
        app=AppFixture()
        self.assertIsNone(flask_hook.init_offline_medical_catalog(app,project_root=self.work))
        app.config["RESEARCH_MEDICAL_CATALOG_ENABLED"]=True
        reader=flask_hook.init_offline_medical_catalog(app,project_root=self.work)
        self.assertIs(app.extensions[flask_hook.EXTENSION_KEY],reader)
        with self.assertRaises(RuntimeError):
            flask_hook.init_offline_medical_catalog(app,project_root=self.work)

    def test_unsafe_path(self):
        for value in ("../outside", "/outside", "datasets/../outside", "C:/outside", "datasets\\file"):
            with self.assertRaises(CatalogError):
                safe_path(self.work,value)


if __name__ == "__main__":
    unittest.main()
