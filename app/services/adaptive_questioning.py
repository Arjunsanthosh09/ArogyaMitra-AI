"""Phase 16 orchestration for academic simulated questionnaires.

Stateless service: future Flask routes must keep confirmed answers server-side.
Every step screens emergency answers first; every model call uses Phase 14's
wrapper. No text is automatically converted to a symptom answer. No real
patient diagnosis, medical clearance, treatment advice or stored patient data.
"""
from __future__ import annotations

from .question_ranking import QuestionRanker, STATS, MANIFEST
from .symptom_extractor import LEXICON, MAX_TEXT

MAX_QUESTIONS=25
MIN_EVIDENCE_GROUPS=5  # Existing locked Phase 13 minimum; not a clinical threshold.
RESEARCH_LIMITATION=(
    "Simulated academic questionnaire only. Information gain and model scores "
    "are not clinically validated probabilities, diagnosis or medical clearance. "
    "This adaptive interaction has not been clinically validated."
)


def response(status, **items):
    return {"status":status,"research_only":True,"clinical_use_permitted":False,
            "limitation":RESEARCH_LIMITATION,"prediction":None,"next_question":None,
            "model_invoked":False,**items}


class AdaptiveQuestioningService:
    def __init__(self, extractor, triage, prediction, *, stats_path=STATS,
                 manifest_path=MANIFEST, lexicon_path=LEXICON, expected_rows=1025602):
        self.extractor=extractor
        self.triage=triage
        self.prediction=prediction
        self.ranker=None
        if extractor is not None:
            self.ranker=QuestionRanker(extractor,stats_path,manifest_path,lexicon_path,
                                       expected_rows=expected_rows)

    @property
    def available(self):
        return bool(self.ranker and self.ranker.available
                    and getattr(self.extractor,"available",False)
                    and getattr(self.triage,"available",False))

    def mapping_review(self):
        return self.ranker.mapping_review() if self.ranker else {}

    def next_step(self, *, age, sex, emergency_answers=None, evidence_answers=None,
                  text="", simulated_input=False, confirmed=False, text_reviewed=False,
                  finish=False, explain=False):
        """Answer dictionaries are explicit questionnaire choices, not NLP output.

        For B use yes/no/unknown; C one exact choice or unknown;
        M a list of exact choices or unknown. No default selected automatically.
        """
        # Emergency warning overrides even an unsupported input or unavailable ranker.
        if self.triage is None:
            return response("screening_unavailable")
        screen=self.triage.screen(emergency_answers)
        common={"screening":screen}
        if not screen.get("research_prediction_allowed",False):
            return response(screen["status"],**common,
                            screening_questions=self.triage.questions())
        if simulated_input is not True:
            return response("research_input_required",**common)
        if type(age) is not int or not 18<=age<=109 or not isinstance(sex,str) or sex not in ("M","F"):
            return response("unsupported_input",**common)
        if any(type(v) is not bool for v in (confirmed,text_reviewed,finish,explain)):
            return response("unsupported_input",**common)
        if not self.available:
            return response("questioning_unavailable",**common)
        if not isinstance(text,str) or len(text)>MAX_TEXT:
            return response("unsupported_input",**common)
        answers={} if evidence_answers is None else evidence_answers
        if type(answers) is not dict or len(answers)>MAX_QUESTIONS:
            return response("invalid_answers",**common)
        if answers and confirmed is not True:
            return response("confirmation_required",**common)
        if answers:
            validated=self.extractor.confirm_evidence(answers,simulated_input=True,confirmed=True)
            if validated["status"]!="confirmed_research_evidence":
                return response(validated["status"],**common)
            tokens=validated["evidence_tokens"]
        else:
            tokens=[]
        groups=len({t.partition("_@_")[0] for t in tokens})
        progress={"answered_questions":len(answers),"question_budget":MAX_QUESTIONS,
                  "remaining_questions":MAX_QUESTIONS-len(answers),"recorded_evidence_groups":groups,
                  "minimum_model_evidence_groups":MIN_EVIDENCE_GROUPS}
        findings=[]
        review=[]
        if text.strip():
            extracted=self.extractor.extract(text,simulated_input=True)
            if extracted["status"] not in ("suggestions_available","no_supported_mentions"):
                return response(extracted["status"],**common,progress=progress)
            findings=extracted["findings"]
            mappings=self.mapping_review()
            # Preserve original context and show better matches without confirming them.
            for f in findings:
                matches=mappings.get(f["concept_id"],[])
                review.append({"concept_id":f["concept_id"],"label":f["label"],
                               "context":f["context"],"confirmed":False,
                               "candidate_count":len({m["id"] for m in matches}),
                               "candidates":matches[:8]})
            common["text_review"]={"findings":review,
                                   "duration_mentions":extracted["duration_mentions"],
                                   "spelling_suggestions":extracted["spelling_suggestions"],
                                   "acknowledgement_required":not text_reviewed,
                                   "unmatched_concepts":[f["concept_id"] for f in review if not f["candidate_count"]],
                                   "note":"Review suggestions manually. Unsupported mentions are not model evidence."}
        ranked=self.ranker.rank(answers,findings,limit=5)
        remaining=MAX_QUESTIONS-len(answers)
        nextq=ranked[0] if ranked and remaining else None
        invoked=False
        last_gate=None
        # The 25-question budget is a demo constraint, not a medical stop rule.
        # Prioritize an unresolved direct text review before an automatic prediction.
        if text.strip() and not text_reviewed and (finish or not nextq):
            return response("text_review_required",**common,progress=progress)
        if (groups>=MIN_EVIDENCE_GROUPS and (not text.strip() or text_reviewed)
                and (finish or not nextq or nextq["text_review_priority"]==0)):
            assessed=self.triage.assess_simulated_case(
                self.prediction,age=age,sex=sex,evidences=tokens,answers=emergency_answers,
                simulated_input=True,explain=explain)
            invoked=assessed.get("prediction_invoked",False)
            last_gate=assessed["status"]
            # The wrapper can fail closed on a fresh emergency-screen evaluation.
            if not assessed.get("screening",{}).get("research_prediction_allowed",False):
                return response(last_gate,screening=assessed["screening"],progress=progress,model_invoked=invoked)
            if last_gate=="research_rule_satisfied":
                p=assessed.get("prediction")
                if not isinstance(p,dict) or p.get("research_only") is not True or p.get("clinical_use_permitted") is not False:
                    return response("prediction_unavailable",**common,progress=progress,model_invoked=invoked)
                return response("research_assessment_ready",**common,progress=progress,
                                model_invoked=invoked,prediction=p)
            if last_gate not in ("abstained","insufficient_evidence"):
                return response(last_gate,**common,progress=progress,model_invoked=invoked)
        if finish or not nextq:
            reason="question_budget_exhausted" if remaining<=0 else "manual_finish" if finish else "no_eligible_questions"
            return response("research_abstained",**common,progress=progress,model_invoked=invoked,
                            reason=reason,model_gate_status=last_gate)
        return response("question_available",**common,progress=progress,model_invoked=invoked,
                        next_question=nextq,model_gate_status=last_gate)


def init_adaptive_questioning(app):
    """Register after Phase 13, 14 and 15. Does not load trained models."""
    name="arogya_adaptive_questioning"
    if name not in app.extensions:
        app.extensions[name]=AdaptiveQuestioningService(
            app.extensions.get("arogya_symptom_extractor"),
            app.extensions.get("arogya_triage_service"),
            app.extensions.get("arogya_prediction_service"),
            stats_path=app.config.get("EVIDENCE_STATISTICS_PATH",STATS),
            manifest_path=app.config.get("PREDICTION_MANIFEST_PATH",MANIFEST),
            lexicon_path=app.config.get("SYMPTOM_SYNONYMS_PATH",LEXICON))
    return app.extensions[name]
