"""Offline synthetic-metadata tests; no Flask, MySQL, model or DDXPlus records."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("arogya_symptom_extractor_test", ROOT/"app/services/symptom_extractor.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(folder):
    """223 synthetic evidence definitions and 990 features; codes NOT real DDXPlus."""
    folder=Path(folder)
    labels={0:"Do you have a headache?",1:"Do you have a fever?",2:"Are you coughing?",
            3:"Do you have a rash?",4:"Do you have chest pain?",5:"Do you have difficulty breathing?",
            6:"Do you have a history of headache?",7:"Do you have nausea?",
            8:"Do you have nasal congestion?",208:"What color is the rash?",
            218:"Where is the rash located?"}
    meta,catalog={},{}
    features=["AGE","SEX_M","SEX_F"]
    for n in range(223):
        code=f"E_{n}"
        label=labels.get(n,f"Toy evidence question number {n}?")
        kind="B" if n<208 else ("C" if n<218 else "M")
        parent="E_3" if n in (208,218) else code
        d={"name":code,"question_en":label,"data_type":kind,"code_question":parent,"is_antecedent":n==6}
        s={"type":kind,"label":label,"values":{},"default_value":None}
        if kind=="B":
            features.append(code+"__PRESENT")
        else:
            vals=[f"V_{v}" for v in range(51 if n<222 else 50)]
            d.update({"possible-values":vals,"default_value":"V_0",
                      "value_meaning":{v:{"en":f"Toy value {v}"} for v in vals}})
            features.append(code+"__OBSERVED")
            for v in vals:
                s["values"][v]=len(features)
                features.append(code+"__VALUE__"+v)
            s["default_value"]="V_0"
        meta[code]=d;catalog[code]=s
    assert len(features)==990
    metadata=folder/"release_evidences.json"
    manifest=folder/"prediction_manifest.json"
    raw=json.dumps(meta).encode()
    metadata.write_bytes(raw)
    manifest.write_text(json.dumps({
        "schema_version":1,"research_only":True,"clinical_use_permitted":False,
        "evidence_metadata_sha256":hashlib.sha256(raw).hexdigest(),
        "evidence_catalog":catalog,"feature_names":features
    }),encoding="utf-8")
    return metadata,manifest


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.metadata,self.manifest=fixture(self.tmp.name)
        self.s=module.SymptomExtractor(self.metadata,self.manifest)
        self.assertTrue(self.s.available)

    def extract(self,text):
        r=self.s.extract(text,simulated_input=True)
        self.assertFalse(r["prediction_permitted"])
        self.assertFalse(r["clinical_use_permitted"])
        for f in r.get("findings",[]):self.assertFalse(f["confirmed"])
        self.assertEqual(r.get("confirmed_evidence_tokens",[]),[])
        return r

    def contexts(self,text):
        return {f["concept_id"]:f["context"] for f in self.extract(text)["findings"]}

    def confirm(self,answers,**kwargs):
        params=dict(simulated_input=True,confirmed=True)
        params.update(kwargs)
        return self.s.confirm_evidence(answers,**params)

    def test_catalog(self):
        self.assertEqual(len(self.s.catalog()),223)
        self.assertEqual(self.s.coverage()["lexical_concepts"],26)

    def test_simple(self):
        self.assertEqual(self.contexts("I have a headache and fever"),{"headache":"reported","fever":"reported"})

    def test_negation_and_duration(self):
        r=self.extract("I have a headache and fever for two days, but no cough.")
        self.assertEqual({f["concept_id"]:f["context"] for f in r["findings"]},
                         {"headache":"reported","fever":"reported","cough":"denied"})
        self.assertEqual(r["duration_mentions"],["for two days"])

    def test_synonyms(self):
        self.assertEqual(self.contexts("head pain and high temperature"),{"headache":"reported","fever":"reported"})

    def test_negated_list(self):
        self.assertEqual(self.contexts("I don't have fever or cough"),{"fever":"denied","cough":"denied"})

    def test_new_assertion(self):
        self.assertEqual(self.contexts("No cough and I have fever"),{"cough":"denied","fever":"reported"})

    def test_contrast(self):
        self.assertEqual(self.contexts("No fever but headache"),{"fever":"denied","headache":"reported"})

    def test_post_negation(self):
        self.assertEqual(self.contexts("Cough is absent"),{"cough":"denied"})

    def test_uncertain(self):
        self.assertEqual(self.contexts("Not sure if I have a fever")["fever"],"uncertain")

    def test_question(self):
        self.assertEqual(self.contexts("Could this be a headache?")["headache"],"uncertain")

    def test_other_person(self):
        self.assertEqual(self.contexts("My mother has a cough")["cough"],"other_person")

    def test_history(self):
        self.assertEqual(self.contexts("I had a headache last year")["headache"],"historical_or_uncertain")

    def test_conflict(self):
        self.assertEqual(self.contexts("I have fever. No fever.")["fever"],"conflicting_or_uncertain")

    def test_repeated(self):
        r=self.extract("Fever and fever")
        self.assertEqual(len(r["findings"]),1)
        self.assertEqual(len(r["findings"][0]["mentions"]),2)

    def test_word_boundaries(self):
        self.assertEqual(self.contexts("coughingness and headacheless"),{})

    def test_case(self):
        self.assertEqual(self.contexts("HEADACHE"),{"headache":"reported"})

    def test_malayalam(self):
        self.assertEqual(self.contexts("തലവേദന പനി"),{"headache":"uncertain","fever":"uncertain"})

    def test_mixed(self):
        self.assertEqual(self.contexts("പനി and cough"),{"fever":"uncertain","cough":"uncertain"})

    def test_typo_suggestion(self):
        r=self.extract("hedache")
        self.assertFalse(r["findings"])
        self.assertTrue(any(item["concept_id"]=="headache" for item in r["spelling_suggestions"]))

    def test_no_direct_mapping(self):
        r=self.extract("headache")
        f=r["findings"][0]
        self.assertEqual([q["id"] for q in f["candidate_questions"]],["E_0"])
        self.assertFalse(f["confirmed"])
        self.assertEqual(r["confirmed_evidence_tokens"],[])

    def test_multiple_candidates_and_categories(self):
        r=self.extract("rash")
        self.assertEqual({q["id"] for q in r["findings"][0]["candidate_questions"]},{"E_3","E_208","E_218"})
        self.assertEqual({q["type"] for q in self.s.search_catalog("rash",simulated_input=True)},{"B","C","M"})

    def test_search_history_only_explicit(self):
        self.assertEqual({q["id"] for q in self.s.search_catalog("headache",simulated_input=True)},{"E_0","E_6"})
        self.assertEqual(self.s.search_catalog("headache"),[])

    def test_missing_matches_not_invented(self):
        r=self.extract("joint pain")
        self.assertEqual(r["findings"][0]["candidate_count"],0)

    def test_guards(self):
        self.assertEqual(self.s.extract("fever")["status"],"research_input_required")
        for value in (None,1,[], "", " "*10,"x"*2001):
            self.assertEqual(self.extract(value)["status"],"unsupported_input")

    def test_integrity_failure(self):
        self.metadata.write_bytes(self.metadata.read_bytes()+b" ")
        s=module.SymptomExtractor(self.metadata,self.manifest)
        self.assertFalse(s.available)
        self.assertEqual(s.extract("fever",simulated_input=True)["status"],"extractor_unavailable")

    def test_confirm_no_inference(self):
        r=self.confirm({"E_0":"yes","E_1":"no","E_2":"unknown"})
        self.assertEqual(r["evidence_tokens"],["E_0"])
        self.assertEqual(r["denied_ids"],["E_1"])
        self.assertEqual(r["unknown_ids"],["E_2"])
        self.assertFalse(r["prediction_permitted"])
        self.assertTrue(r["requires_emergency_screening"])

    def test_confirm_explicit_guard(self):
        self.assertEqual(self.confirm({"E_0":"yes"},confirmed=False)["status"],"confirmation_required")
        self.assertEqual(self.confirm({"E_0":"yes"},simulated_input=False)["status"],"research_input_required")

    def test_category_parent(self):
        self.assertEqual(self.confirm({"E_208":"V_1"})["status"],"parent_confirmation_required")
        self.assertEqual(self.confirm({"E_3":"yes","E_208":"V_1"})["evidence_tokens"],["E_208_@_V_1","E_3"])

    def test_multiselect(self):
        r=self.confirm({"E_3":"yes","E_218":["V_1","V_2"]})
        self.assertEqual(r["evidence_tokens"],["E_218_@_V_1","E_218_@_V_2","E_3"])

    def test_invalid_values(self):
        for a in ({"E_999":"yes"},{"E_0":True},{"E_0":"Yes"},{"E_208":["V_1"]},
                  {"E_3":"yes","E_218":["V_1","V_1"]},{"E_3":"yes","E_218":["V_0","V_1"]},
                  {"E_3":"yes","E_208":"V_999"}):
            with self.subTest(a=a):
                self.assertEqual(self.confirm(a)["status"],"invalid_answers")
                self.assertEqual(self.confirm(a)["evidence_tokens"],[])

    def test_explicit_default_not_automatic(self):
        self.assertEqual(self.confirm({"E_3":"yes"})["evidence_tokens"],["E_3"])
        self.assertEqual(self.confirm({"E_3":"yes","E_208":"V_0"})["evidence_tokens"],["E_208_@_V_0","E_3"])

    def test_registration(self):
        app=types.SimpleNamespace(config={"DDXPLUS_METADATA_PATH":self.metadata,"PREDICTION_MANIFEST_PATH":self.manifest},extensions={})
        self.assertTrue(module.init_symptom_extractor(app).available)
        self.assertIs(module.init_symptom_extractor(app),app.extensions["arogya_symptom_extractor"])


if __name__=="__main__":
    unittest.main()
