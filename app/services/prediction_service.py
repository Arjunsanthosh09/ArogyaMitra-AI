"""Flask-compatible synchronous research prediction service, no routes or DB.

Never accept real patient inputs. A rule pass is not diagnosis or triage.
Abstentions do not expose candidate names, scores, or explanations.
"""
from __future__ import annotations
import logging
import numpy as np

from ..utils.prediction_validators import PredictionInputError, validate_simulated_input
from .model_loader import BASE_IDS, ModelUnavailable, get_model_loader
from .confidence_service import model_agreement
from .uncertainty_detection import BUCKET_KEYS, MIN_EVIDENCE, evidence_bucket, evaluate_research_case
from .explainable_ai import group_ablation, describe_effects

LOG=logging.getLogger(__name__)
LIMITATION=("Academic simulated-input research only. The model covers 49 fixed conditions; "
            "scores are not clinically calibrated disease probabilities. No diagnosis, medical advice, "
            "emergency screening, or validated unknown-condition detection is provided.")


def response(status,**items):
    return {"status":status,"clinical_use_permitted":False,"research_only":True,
            "emergency_screening_performed":False,"limitation":LIMITATION,**items}


class PredictionService:
    def __init__(self,loader=None):
        self.loader=loader if loader is not None else get_model_loader()

    def predict(self,*,age,sex,evidences,simulated_input=False,explain=False):
        """Accept exact structured tokens, only for explicitly simulated examples."""
        # Reject non-research calls and malformed primitives *before* loading models.
        try:
            age,sex,tokens=validate_simulated_input(age,sex,evidences,
                                                   simulated_input=simulated_input,explain=explain)
        except PredictionInputError as exc:
            return response("unsupported_input",reason=exc.code,message=str(exc))
        try:
            loader=self.loader.ensure_loaded()
            x,count=loader.encoder.encode(age,sex,tokens,simulated_input=simulated_input,explain=explain)
            bucket=BUCKET_KEYS[int(evidence_bucket([count])[0])]
            if count<MIN_EVIDENCE:
                return response("insufficient_evidence",evidence_groups=count,
                                evidence_bucket=bucket,reasons=["insufficient_evidence"],
                                message="No research candidate returned because the locked rule requires more evidence.")
            source=loader.source_model(bucket)
            base={}
            for key in BASE_IDS:
                base[key]=loader.probabilities(key,x,bucket)
            selected=base[source]
            target=selected.argmax(axis=1)
            votes=int(model_agreement(np.vstack([base[k].argmax(axis=1) for k in BASE_IDS]),target)[0])
            gate=evaluate_research_case(selected,count,votes,input_supported=True,rules=loader.policy["rules"])
            if gate["research_status"]!="rule_satisfied":
                return response("abstained",evidence_groups=count,evidence_bucket=bucket,
                                reasons=gate["reasons"],message="The locked research uncertainty rule was not satisfied.")
            p=selected[0]
            ordered=np.argsort(-p,kind="stable")[:3]
            candidates=[{"condition":loader.disease_names[int(c)],"model_score":float(p[c])} for c in ordered]
            output=response("research_rule_satisfied",evidence_groups=count,evidence_bucket=bucket,
                            research_candidates=candidates,source_model=source,
                            model_confidence=gate["confidence"],normalized_entropy=gate["normalized_entropy"],
                            probability_margin=gate["margin"],agreement_votes=votes,
                            message="Model output for a simulated case only; not a confirmed diagnosis.")
            if explain:
                try:
                    fn=lambda matrix:loader.probabilities(source,matrix,bucket)
                    local=group_ablation(x,loader.feature_to_group,fn)
                    if (not np.allclose(local["baseline_probabilities"],p,rtol=1e-5,atol=2e-6)
                            or local["target_class_id"]!=int(target[0])
                            or local["observed_group_count"]!=count):
                        raise ValueError("Explanation baseline mismatch.")
                    labels=loader.encoder.evidence_labels()
                    output["explanation"]={
                        "status":"available_research_only","method":"fixed_route_group_removal",
                        "effects":[{"evidence_group":labels.get(r["group_id"],str(r["group_id"])),
                                    "score_delta":r["score_delta"],"direction":r["direction"]}
                                   for r in local["contributions"][:8]],
                        "text":describe_effects(local,labels),
                        "limitation":local["limitation"],
                    }
                except Exception:
                    LOG.exception("Research explanation unavailable.")
                    output["explanation"]={"status":"unavailable"}
            return output
        except PredictionInputError as exc:
            return response("unsupported_input",reason=exc.code,message=str(exc))
        except ModelUnavailable:
            LOG.exception("Research model artifacts unavailable.")
            return response("model_unavailable",message="Research model service unavailable; verify local artifacts.")
        except Exception:
            LOG.exception("Research prediction failed.")
            return response("model_unavailable",message="Research calculation failed; no candidate returned.")


def init_prediction_service(app):
    """Optional Flask app-factory hook; lazy registration, no patient-facing route."""
    if "arogya_prediction_service" not in app.extensions:
        app.extensions["arogya_prediction_service"]=PredictionService()
    return app.extensions["arogya_prediction_service"]
