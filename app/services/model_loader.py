"""Lazy, once-per-process runtime loader for the locked research artifacts.

Never reads training/validation/test records during Flask service startup.
Only local trusted project files may be loaded (joblib is not safe for untrusted files).
"""
from __future__ import annotations
import hashlib
import importlib
import json
import threading
from pathlib import Path

import numpy as np

from .evidence_encoder import build_catalog, EvidenceEncoder
from .uncertainty_detection import BUCKET_KEYS, MIN_EVIDENCE

ROOT=Path(__file__).resolve().parents[2]
BASE_IDS=("rf_weighted","rf_unweighted","xgb_weighted","xgb_unweighted","lr_weighted","lr_unweighted")
HYBRID_ID="hybrid_evidence_routed"
MANIFEST_PATH=ROOT/"trained_models"/"runtime"/"prediction_manifest.json"
METADATA_PATH=ROOT/"datasets"/"ddxplus"/"release_evidences.json"
LOCKED_PATH=ROOT/"reports"/"uncertainty"/"full"/"locked_research_policy.json"
CANDIDATE_PATH=ROOT/"trained_models"/"uncertainty"/"provisional_research_candidate.json"
FINAL_PATH=ROOT/"reports"/"final_evaluation"/"final_evaluation_summary.json"
XAI_PATH=ROOT/"reports"/"explainable_ai"/"full"/"explanation_summary.json"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ModelUnavailable(RuntimeError):
    pass


class ModelLoader:
    def __init__(self):
        self._lock=threading.RLock()
        self._ready=False
        self._models={}
        self._params={}
        self._configs={}
        self._core=None

    def ensure_loaded(self):
        with self._lock:
            if self._ready:
                return self
            try:
                self._load_verified()
            except Exception as exc:
                # Keep filesystem paths and internal exceptions off user-facing responses.
                self._ready=False
                self._models.clear()
                raise ModelUnavailable("Research model artifacts failed integrity or compatibility verification.") from exc
            self._ready=True
            return self

    def _load_verified(self):
        core=importlib.import_module("ml.calibrate_model")
        manifest=read_json(MANIFEST_PATH)
        if (manifest.get("schema_version")!=1 or manifest.get("research_only") is not True
                or manifest.get("clinical_use_permitted") is not False):
            raise ValueError("Invalid runtime manifest.")
        for path,key in ((METADATA_PATH,"evidence_metadata_sha256"),
                         (LOCKED_PATH,"locked_policy_sha256"),(CANDIDATE_PATH,"provisional_candidate_sha256"),
                         (FINAL_PATH,"final_summary_sha256"),(XAI_PATH,"xai_summary_sha256")):
            if digest(path)!=manifest[key]:
                raise ValueError("Changed research artifact: "+path.name)
        policy=read_json(LOCKED_PATH)
        final=read_json(FINAL_PATH)
        xai=read_json(XAI_PATH)
        candidate=read_json(CANDIDATE_PATH)
        provenance=manifest["provenance"]
        if (provenance!=final["provenance"] or provenance!=xai["provenance"]
                or provenance["locked_policy_sha256"]!=manifest["locked_policy_sha256"]
                or provenance["provisional_candidate_sha256"]!=manifest["provisional_candidate_sha256"]
                or final.get("status")!="completed" or final.get("test_dataset_used") is not True
                or final.get("training_performed") is not False
                or final.get("thresholds_modified") is not False
                or final.get("model_reselected") is not False
                or final.get("flagged_test_buckets")!=[]
                or xai.get("status")!="completed" or xai.get("quick_mode") is not False
                or xai.get("baseline_consistency_passed") is not True
                or candidate.get("clinical_use_permitted") is not False
                or candidate.get("status")!="provisional_requires_reserved_test"
                or policy.get("research_only") is not True
                or policy.get("selected_candidate")!=manifest["selected_candidate"]
                or policy.get("minimum_evidence_groups")!=MIN_EVIDENCE
                or set(policy["rules"])!=set(BUCKET_KEYS)
                or policy["rules"]["1_2"].get("enabled") is not False
                or policy["rules"]["3_4"].get("enabled") is not False
                or policy["rules"]!=candidate["rules"]
                or policy["fixed_hybrid_routing"]!=candidate["fixed_hybrid_routing"]):
            raise ValueError("Locked research evaluation/policy mismatch.")
        if policy["selected_candidate"] not in (*BASE_IDS,HYBRID_ID):
            raise ValueError("Unexpected candidate.")
        if (set(policy["fixed_hybrid_routing"])!=set(BUCKET_KEYS)
                or not set(policy["fixed_hybrid_routing"].values())<=set(BASE_IDS)):
            raise ValueError("Invalid fixed hybrid routes.")
        features=manifest["feature_names"];diseases=manifest["disease_names"]
        if (len(features)!=990 or len(set(features))!=990 or len(diseases)!=49
                or len(set(diseases))!=49
                or core.mapping_hash(features)!=provenance["feature_order_sha256"]
                or core.mapping_hash(diseases)!=provenance["disease_order_sha256"]):
            raise ValueError("Frozen class or feature order changed.")
        ftg,etg,_=core.build_evidence_groups(features)
        if list(map(int,ftg))!=manifest["feature_to_group"] or {k:int(v) for k,v in etg.items()}!=manifest["evidence_to_group"]:
            raise ValueError("Group mapping mismatch.")
        catalog=build_catalog(features,ftg,etg,read_json(METADATA_PATH))
        if catalog!=manifest["evidence_catalog"]:
            raise ValueError("Evidence token catalog mismatch.")
        configs={c["id"]:c for c in core.MODEL_CONFIGS}
        if set(configs)!=set(BASE_IDS):
            raise ValueError("Expected six source models.")
        params={}
        # Check *every* artifact before deserialization; source files must be trusted.
        for key in BASE_IDS:
            entry=provenance["source_artifacts"][key]
            path=core.model_path(configs[key])
            cp=ROOT/"trained_models"/"calibration"/"full"/f"{key}.json"
            if (path.name!=entry["model_file"] or digest(path)!=entry["model_sha256"]
                    or digest(cp)!=entry["calibration_sha256"]):
                raise ValueError("Changed model or calibration: "+key)
            p=read_json(cp)
            if (p["model_id"]!=key or p["quick_mode"] is not False
                    or p["model_sha256"]!=entry["model_sha256"]
                    or p["feature_order_sha256"]!=provenance["feature_order_sha256"]
                    or p["disease_order_sha256"]!=provenance["disease_order_sha256"]
                    or p["method"]!="probability_power_temperature_preserving_exact_zero"
                    or p["bucket_upper_bounds"]!=[2,4,9,14]
                    or set(p["buckets"])!=set(BUCKET_KEYS)):
                raise ValueError("Invalid calibration manifest: "+key)
            for name in BUCKET_KEYS:
                t=float(p["buckets"][name]["temperature"])
                if not np.isfinite(t) or not .05<=t<=20:
                    raise ValueError("Invalid temperature: "+key)
            params[key]=p
        models={}
        for key in BASE_IDS:
            model,bundle=core.load_model(configs[key],features,diseases)
            if not np.array_equal(np.asarray(model.classes_),np.arange(49)) or int(model.n_features_in_)!=990:
                raise ValueError("Unexpected model class or feature order.")
            models[key]=(model,bundle)
        # Detect concurrent artifact changes after loading.
        for key in BASE_IDS:
            entry=provenance["source_artifacts"][key]
            if (digest(core.model_path(configs[key]))!=entry["model_sha256"]
                    or digest(ROOT/"trained_models"/"calibration"/"full"/f"{key}.json")!=entry["calibration_sha256"]):
                raise ValueError("Model files changed during loading.")
        self._core=core
        self._models,self._params,self._configs=models,params,configs
        self.feature_names=features
        self.disease_names=diseases
        self.feature_to_group=np.asarray(ftg,dtype=int)
        self.policy=policy
        self.encoder=EvidenceEncoder(features,catalog)

    def source_model(self,bucket):
        self.ensure_loaded()
        selected=self.policy["selected_candidate"]
        return self.policy["fixed_hybrid_routing"][bucket] if selected==HYBRID_ID else selected

    def probabilities(self,model_id,matrix,bucket):
        self.ensure_loaded()
        # Serialize calls to cached models; especially useful for shared XGB objects.
        with self._lock:
            model,bundle=self._models[model_id]
            x=self._core.prepare_model_input(matrix,self._configs[model_id],bundle)
            p=self._core.probability_matrix(model,x)
            t=self._params[model_id]["buckets"][bucket]["temperature"]
            return self._core.apply_temperature(p,float(t))


_default_loader=ModelLoader()


def get_model_loader():
    return _default_loader
