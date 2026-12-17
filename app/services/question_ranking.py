"""Phase 16: training-only question ranking, not a diagnostic model.

Approximate information gain is computed from simulated training-record
frequencies, not from clinical outcomes. Unrecorded evidence is not proven
absent. Explicit negative/unknown answers skip questions but do not alter
the surrogate class weights or become disease-model tokens.
"""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from .symptom_extractor import key, contains, load_lexicon, LEXICON, read_json

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "trained_models/runtime/evidence_statistics.json"
MANIFEST = ROOT / "trained_models/runtime/prediction_manifest.json"
METHOD = "training_recorded_event_information_gain_v1"
LOCATION_TERMS = {
    "headache": ("head", "forehead", "temple", "temples", "scalp"),
    "abdominal_pain": ("abdomen", "abdominal", "belly", "stomach"),
    "back_pain": ("back", "lower back", "upper back"),
    "ear_pain": ("ear", "ears"),
    "joint_pain": ("joint", "joints"),
}
EXTRA_TERMS = {"sneezing": ("sneezes", "sneezed", "sneeze", "sneezing")}
ALPHA = 1.0


class RankingError(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(path=MANIFEST):
    raw = Path(path).read_bytes()
    m = read_json(raw)
    names = m.get("disease_names")
    if (m.get("schema_version") != 1 or m.get("research_only") is not True
            or m.get("clinical_use_permitted") is not False or not isinstance(names, list)
            or len(names) != 49 or any(not isinstance(n,str) or not n for n in names)
            or len(set(names)) != 49):
        raise RankingError("Missing or invalid Phase 13 disease manifest.")
    return m, hashlib.sha256(raw).hexdigest()


def validate_statistics(data, catalog, manifest_hash, names, expected_rows=1025602):
    """Fail closed for inconsistent class/group/value counts or provenance."""
    if (not isinstance(data,dict) or data.get("schema_version") != 1
            or data.get("method") != METHOD or data.get("manifest_sha256") != manifest_hash
            or data.get("disease_names") != names or data.get("source_split") != "train"
            or data.get("source_file") != "release_train_patients.csv"
            or data.get("research_only") is not True or data.get("clinical_use_permitted") is not False
            or data.get("reserved_test_data_read") is not False
            or data.get("training_rows") != expected_rows):
        raise RankingError("Invalid or incompatible training statistics header.")
    train_hash = data.get("train_sha256")
    if not isinstance(train_hash,str) or len(train_hash)!=64 or any(c not in "0123456789abcdef" for c in train_hash):
        raise RankingError("Missing training file fingerprint.")
    n = len(names)
    counts = data.get("class_counts")
    if (not isinstance(counts,list) or len(counts)!=n
            or any(type(x) is not int or x<=0 for x in counts) or sum(counts)!=expected_rows):
        raise RankingError("Invalid training class counts.")
    groups = data.get("groups")
    if not isinstance(groups,dict) or set(groups)!=set(catalog):
        raise RankingError("Training statistics do not cover the evidence catalog.")
    def vector(v,cap):
        if not isinstance(v,list) or len(v)!=n or any(type(x) is not int or not 0<=x<=c for x,c in zip(v,cap)):
            raise RankingError("Invalid frequency vector.")
    for eid,q in catalog.items():
        g=groups[eid]
        if g["type"]!=q["type"]:
            raise RankingError("Evidence type changed.")
        vector(g["recorded"],counts)
        options={o["value"] for o in q["options"]}
        if not isinstance(g["values"],dict) or set(g["values"])!=options:
            raise RankingError("Evidence value set changed.")
        for v in g["values"].values():
            vector(v,g["recorded"])
        if q["type"] in ("C","M"):
            sums=[sum(vec[i] for vec in g["values"].values()) for i in range(n)]
            if q["type"]=="C" and sums!=g["recorded"]:
                raise RankingError("Categorical outcomes do not partition recorded rows.")
            if q["type"]=="M" and any(s<c for s,c in zip(sums,g["recorded"])):
                raise RankingError("Multi-choice group count is inconsistent.")
    return data


def entropy(p):
    return -sum(x*math.log2(x) for x in p if x>0)


def information_gain(weights, outcomes):
    """Mutual information I(class; recorded outcome) in bits."""
    before=entropy(weights)
    after=0.0
    for row in zip(*outcomes):
        joint=[p*q for p,q in zip(weights,row)]
        mass=sum(joint)
        if mass>0:
            after+=mass*entropy([x/mass for x in joint])
    return max(0.0,before-after)


def active_answers(catalog, answers):
    active=set()
    for eid,answer in answers.items():
        q=catalog[eid]
        if q["type"]=="B":
            if answer=="yes":active.add(eid)
        elif answer!="unknown":
            values=[answer] if q["type"]=="C" else answer
            if any(v!=q["default_value"] for v in values):active.add(eid)
    return active


def direct_match(question, terms):
    t=key(question)
    templates=("do you have","do you have a","do you have an","are you",
               "are you experiencing","have you had","do you experience")
    return any(t==key(prefix)+term for prefix in templates for term in terms)


def question_review(catalog, lexicon_path=LEXICON):
    """Suggest questions/options for human review; never assert equivalence."""
    concepts,_=load_lexicon(lexicon_path)
    index={eid:key(q["question"]) for eid,q in catalog.items()}
    result={}
    for cid,c in concepts.items():
        terms=[key(t) for t in [*c["search_terms"],*EXTRA_TERMS.get(cid,())]]
        location=[key(t) for t in LOCATION_TERMS.get(cid,())]
        hits=[]
        for eid,q in catalog.items():
            if q["is_antecedent"]:continue
            t=index[eid]
            if direct_match(q["question"],terms):
                hits.append({"id":eid,"match":"direct_question","option_suggestions":[]})
            elif any(contains(t,term) for term in terms):
                hits.append({"id":eid,"match":"related_question","option_suggestions":[]})
            if location and q["type"] in ("C","M"):
                # Location words alone are not enough: require pain context in
                # this question or its known parent, not another symptom's location.
                parent=index.get(q["parent"],())
                if not any(contains(seq,key(p)) for seq in (t,parent) for p in ("pain","ache","hurts","aching")):
                    continue
                opts=[o for o in q["options"] if not o["is_default"]
                      and any(contains(key(o["label"]),term) for term in location)]
                if opts:
                    hits.append({"id":eid,"match":"pain_location_option","option_suggestions":deepcopy(opts)})
        priority={"direct_question":0,"pain_location_option":1,"related_question":2}
        hits.sort(key=lambda h:(priority[h["match"]],h["id"]))
        result[cid]=hits
    return result


class QuestionRanker:
    def __init__(self, extractor, stats_path=STATS, manifest_path=MANIFEST, lexicon_path=LEXICON,
                 *, expected_rows=1025602):
        self.available=False
        self.catalog={}
        self.error="Evidence statistics unavailable or invalid."
        try:
            if not extractor.available:raise RankingError("Extractor unavailable.")
            self.catalog={q["id"]:q for q in extractor.catalog()}
            manifest,mhash=load_manifest(manifest_path)
            # Phase 15's catalog was already validated with the same metadata.
            if set(self.catalog)!=set(manifest["evidence_catalog"]):
                raise RankingError("Question catalog mismatch.")
            for eid,q in self.catalog.items():
                spec=manifest["evidence_catalog"][eid]
                if (q["type"]!=spec["type"] or q["question"]!=spec["label"]
                        or {o["value"] for o in q["options"]}!=set(spec["values"])):
                    raise RankingError("Question catalog differs from locked manifest.")
            self.review=question_review(self.catalog,lexicon_path)
            self.data=validate_statistics(read_json(Path(stats_path).read_bytes()),self.catalog,
                                          mhash,manifest["disease_names"],expected_rows)
            self.counts=self.data["class_counts"]
            self.outcomes={}
            self.value_rows={}
            for eid,q in self.catalog.items():
                g=self.data["groups"][eid]
                missing=[n-c for n,c in zip(self.counts,g["recorded"])]
                if q["type"]=="C":
                    labels=list(g["values"])
                    rows=[g["values"][v] for v in labels]+[missing]
                    denom=[c+ALPHA*len(rows) for c in self.counts]
                    probs=[[ (k+ALPHA)/d for k,d in zip(row,denom)] for row in rows]
                    self.value_rows[eid]=dict(zip(labels,probs[:-1]))
                else:
                    # Multi-choice uses a recorded vs unrecorded group proxy,
                    # not a joint distribution over potentially huge combinations.
                    rows=[g["recorded"],missing]
                    probs=[[(k+ALPHA)/(c+2*ALPHA) for k,c in zip(row,self.counts)] for row in rows]
                self.outcomes[eid]=list(zip(*probs))
            self.available=True
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            return

    def mapping_review(self):
        return deepcopy(self.review) if hasattr(self,"review") else {}

    def _weights(self,answers):
        logs=[math.log(c+ALPHA) for c in self.counts]
        for eid,answer in answers.items():
            q=self.catalog[eid]
            if answer=="unknown":continue
            if q["type"]=="B":
                if answer!="yes":continue
                likelihood=[row[0] for row in self.outcomes[eid]]
            elif q["type"]=="C":
                likelihood=self.value_rows[eid][answer]
            else:
                # Use one likelihood per group, not independent correlated choices.
                likelihood=[row[0] for row in self.outcomes[eid]]
            logs=[a+math.log(b) for a,b in zip(logs,likelihood)]
        maximum=max(logs)
        w=[math.exp(x-maximum) for x in logs]
        return [x/sum(w) for x in w]

    def _hints(self, findings, answers, active):
        hints={}
        for finding in findings:
            if finding.get("context") not in ("reported","denied"):
                continue
            matches=self.review.get(finding["concept_id"],[])
            direct=[h for h in matches if h["match"]=="direct_question"]
            # If a direct question exists, do not boost all the related questions.
            if direct:matches=direct
            for h in matches:
                eid=h["id"]
                if eid in answers:continue
                strength={"direct_question":3,"pain_location_option":2,"related_question":1}[h["match"]]
                parent=self.catalog[eid]["parent"]
                if parent and parent not in active:
                    if parent in answers:continue
                    eid=parent;strength=min(2,strength)
                    # Follow an unconfirmed ancestor chain without inventing a value.
                    visited=set()
                    while self.catalog[eid]["parent"] and self.catalog[eid]["parent"] not in active:
                        if eid in visited:break
                        visited.add(eid);eid=self.catalog[eid]["parent"]
                    if eid in answers:continue
                hints[eid]=max(strength,hints.get(eid,0))
        return hints

    def rank(self, answers, findings=(), limit=5):
        """Internal helper: only call with Phase 15 validated explicit answers."""
        if not self.available:return []
        active=active_answers(self.catalog,answers)
        w=self._weights(answers)
        hints=self._hints(findings,answers,active)
        rows=[]
        for eid,q in self.catalog.items():
            if eid in answers or (q["parent"] and q["parent"] not in active):
                continue
            score=information_gain(w,self.outcomes[eid])
            rows.append({**deepcopy(q),"information_gain_bits":round(score,10),
                         "text_review_priority":hints.get(eid,0),
                         "rank_method":"lexical_review_then_training_information_gain"})
        rows.sort(key=lambda r:(-r["text_review_priority"],-r["information_gain_bits"],r["is_antecedent"],r["id"]))
        return rows[:limit]
