"""Presentation/state helpers for the simulated research assessment web flow."""
from __future__ import annotations

import math
from copy import deepcopy

TERMINAL={"result","abstained","blocked","unavailable"}
DISCLAIMER=("Academic simulated case only — not a medical diagnosis, clinical triage "
            "tool, or treatment recommendation. Model scores are not clinical disease probabilities.")
STAGE_LABELS={"screening":"Warning checklist","review":"Review symptoms","question":"In progress",
              "result":"Research result","abstained":"No result","blocked":"Warning blocked",
              "unavailable":"Service unavailable"}
ACTIONS={
    "research_assessment_ready":"The locked research acceptance rule was satisfied for this simulated case.",
    "research_abstained":"The research rule was not satisfied or the questionnaire ended without a supported result.",
    "screening_incomplete":"Answer every configured warning question explicitly. Unknown or missing answers block the model.",
    "emergency_warning_reported":"A configured emergency warning was reported. No disease prediction was generated.",
    "model_unavailable":"The research model service could not produce a result. Verify the model artifacts and restart the demo.",
    "questioning_unavailable":"The adaptive-questioning service is unavailable. Check the Phase 13–16 files.",
}
CONTEXT_LABELS={"reported":"Reported","denied":"Denied","uncertain":"Uncertain",
                "historical_or_uncertain":"Historical / uncertain","other_person":"Other person",
                "conflicting_or_uncertain":"Conflicting / uncertain"}


def refine_location_review(service):
    """Narrow Phase 16's search suggestions, without changing model artifacts."""
    ranker=getattr(service,"ranker",None)
    if not ranker or not getattr(ranker,"available",False):return
    review=ranker.mapping_review()
    for concept,hits in review.items():
        filtered=[]
        for hit in hits:
            h=deepcopy(hit)
            if h["match"]=="pain_location_option":
                question=ranker.catalog.get(h["id"],{}).get("question","").casefold()
                if any(word in question for word in ("radiat","spread")):continue
                if concept=="back_pain":
                    # Back of head/neck is not a back-pain location.
                    h["option_suggestions"]=[o for o in h["option_suggestions"]
                        if o["label"].casefold().strip() in {"back","lower back","upper back","middle back",
                            "mid back","lumbar","thoracic","lumbar region","thoracic region"}]
                    if not h["option_suggestions"]:continue
            filtered.append(h)
        review[concept]=filtered
    ranker.review=review


def start_state(age,sex,text):
    return {"stage":"screening","age":age,"sex":sex,"text":text,"text_reviewed":False,
            "emergency_answers":{},"evidence_answers":{},"screening":None,"next_question":None,
            "review":None,"progress":None,"result":None,"notice":""}


def number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        return None
    return float(value)


def probability(value):
    n=number(value)
    return n if n is not None and 0<=n<=1 else None


def short(value,limit=500):
    return value[:limit] if isinstance(value,str) else ""


def clean_prediction(p):
    """Allowlist only research-rule-satisfied output. Reject malformed scores."""
    if (not isinstance(p,dict) or p.get("status")!="research_rule_satisfied"
            or p.get("research_only") is not True or p.get("clinical_use_permitted") is not False):
        return None
    vals=p.get("research_candidates")
    if not isinstance(vals,list) or not 1<=len(vals)<=3:return None
    candidates=[]
    for c in vals:
        if not isinstance(c,dict):return None
        name=short(c.get("condition"),180);score=probability(c.get("model_score"))
        if not name or score is None:return None
        candidates.append({"condition":name,"score":score})
    if any(a["score"]<b["score"] for a,b in zip(candidates,candidates[1:])):
        return None
    votes=p.get("agreement_votes")
    explanation=p.get("explanation") or {}
    effects=[]
    if isinstance(explanation,dict) and explanation.get("status")=="available_research_only":
        for item in (explanation.get("effects") or [])[:8]:
            if not isinstance(item,dict):continue
            delta=number(item.get("score_delta"))
            name=short(item.get("evidence_group"),300)
            if delta is not None and -1<=delta<=1 and name:
                effects.append({"label":name,"delta":delta,"direction":short(item.get("direction"),80)})
    return {"candidates":candidates,"confidence":probability(p.get("model_confidence")),
            "agreement_votes":votes if type(votes) is int and 0<=votes<=6 else None,
            "margin":probability(p.get("probability_margin")),
            "entropy":probability(p.get("normalized_entropy")),
            "source_model":short(p.get("source_model"),80),
            "effects":effects,"explanation_available":bool(effects)}


def terminal(state,stage,status,prediction=None,screening=None):
    """Remove draft text, review and answers; keep limited result/aggregate metadata."""
    return {"stage":stage,"age":state["age"],"sex":state["sex"],
            "progress":state.get("progress") or {"answered_questions":len(state.get("evidence_answers",{})),
                       "recorded_evidence_groups":0,"question_budget":25},
            "result":{"status":status,"prediction":prediction,
                      "message":ACTIONS.get(status,"No research prediction is available."),
                      "warning_labels":[short(x.get("label"),120) for x in
                                        (screening or {}).get("triggered_rules",[]) if isinstance(x,dict)],
                      "action":short((screening or {}).get("action"),600)},
            "notice":""}


def apply_output(state,out,*,initial_review=False):
    """Never expose candidates unless the screened, locked service allowed them."""
    if not isinstance(out,dict) or out.get("research_only") is not True or out.get("clinical_use_permitted") is not False:
        return terminal(state,"unavailable","model_unavailable")
    status=out.get("status")
    screen=out.get("screening") or {}
    if status=="emergency_warning_reported":
        return terminal(state,"blocked",status,screening=screen)
    if status=="screening_incomplete":
        state.update(stage="screening",screening=screen,notice=ACTIONS[status],next_question=None)
        return state
    if screen.get("research_prediction_allowed") is not True:
        return terminal(state,"unavailable","questioning_unavailable",screening=screen)
    state["screening"]=screen
    if isinstance(out.get("progress"),dict):state["progress"]=out["progress"]
    state["review"]=out.get("text_review")
    state["notice"]=""
    if status=="research_assessment_ready":
        p=clean_prediction(out.get("prediction")) if out.get("model_invoked") is True else None
        if p is None:
            return terminal(state,"unavailable","model_unavailable",screening=screen)
        return terminal(state,"result",status,p,screen)
    if status=="research_abstained":
        return terminal(state,"abstained",status,screening=screen)
    if status=="question_available" and isinstance(out.get("next_question"),dict):
        state["next_question"]=out["next_question"]
        state["stage"]="review" if initial_review and state["text"].strip() and not state["text_reviewed"] else "question"
        return state
    if status=="text_review_required":
        state["stage"]="review";state["next_question"]=None
        state["notice"]="Review the extracted suggestions before continuing."
        return state
    return terminal(state,"unavailable",status if status in ACTIONS else "model_unavailable",screening=screen)


def advance(state,service,*,finish=False,initial_review=False):
    out=service.next_step(age=state["age"],sex=state["sex"],emergency_answers=state["emergency_answers"],
        evidence_answers=state["evidence_answers"],text=state["text"],simulated_input=True,
        confirmed=True,text_reviewed=state["text_reviewed"],finish=finish,explain=True)
    return apply_output(state,out,initial_review=initial_review)


def validate_answer(q,values):
    """Parse explicit choices from the server-selected current question."""
    if not isinstance(q,dict) or not isinstance(values,list) or not values:
        raise ValueError("Choose an answer or select Unknown.")
    allowed={o["value"] for o in q.get("options",[])}
    kind=q["type"]
    if kind=="B":
        if len(values)==1 and values[0] in ("yes","no","unknown"):return values[0]
    elif kind=="C":
        if len(values)==1 and (values[0]=="unknown" or values[0] in allowed):return values[0]
    elif kind=="M":
        if values==["unknown"]:return "unknown"
        if (len(set(values))==len(values) and set(values)<=allowed
                and not (len(values)>1 and q.get("default_value") in values)):
            return values
    raise ValueError("Select valid options. Unknown or the explicit default cannot be combined with other choices.")
