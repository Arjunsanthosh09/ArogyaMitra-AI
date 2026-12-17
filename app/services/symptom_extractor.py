"""Phase 15: limited lexical symptom suggestions for simulated research input.

No NLP output is confirmed evidence, emergency screening, diagnosis or medical
advice. The only token conversion API requires separate, explicit answers.
No patient records, ML model loading, database, network or logging of text.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "datasets/ddxplus/release_evidences.json"
MANIFEST = ROOT / "trained_models/runtime/prediction_manifest.json"
LEXICON = ROOT / "datasets/custom/symptom_synonyms.json"
LIMITATION = (
    "Research-only lexical suggestions for simulated examples. Unmatched, "
    "denied, ambiguous and inferred findings are not confirmed evidence. "
    "No emergency screening or clinical interpretation is performed."
)
MAX_TEXT = 2000
MAX_CANDIDATES = 8
MALAYALAM = re.compile(r"[\u0d00-\u0d7f]")
DURATION = re.compile(
    r"\b(?:for|since|over the past|during the past)\s+(?:about\s+)?"
    r"(?:\d{1,3}(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
    r"\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\b|\bsince\s+(?:yesterday|this morning|last night)\b"
)
UNCERTAIN = re.compile(r"\b(?:not sure|unsure|maybe|might|could|possibly|possible|suspect|if|whether|what if|not only|cannot rule out|can't rule out)\b")
OTHER = re.compile(r"\b(?:my|our|his|her|their)\s+(?:mother|father|mom|mum|dad|sister|brother|child|son|daughter|friend|wife|husband|partner|grandmother|grandfather)\b|\b(?:he|she|they)\s+(?:has|have|had|is|are)\b")
HISTORY = re.compile(r"\b(?:used to|previously|history of|last year|years ago|resolved|went away|no longer|had)\b")
NEGATIVE = re.compile(r"\b(?:no|not|never|without|deny|denies|denied|don't have|do not have|doesn't have|didn't have|haven't had|negative for|free of)\b")
POSITIVE = re.compile(r"\b(?:i have|i am|i feel|i've got|i've had|i developed|i also have|am experiencing|also have|have|has|feel|with)\b")
POST_NEG = re.compile(r"^\s*(?:is|are|was|were)?\s*(?:absent|not present|negative|denied|not there)\b")
CODE = re.compile(r"E_\d+\Z")


class ExtractionConfigurationError(ValueError):
    pass


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'")


def words(text):
    # Unicode marks must stay with Malayalam letters; regex \w alone drops them.
    out, start = [], None
    for i, c in enumerate(text):
        if unicodedata.category(c)[0] in "LMN" or c in ("'", "\u200c", "\u200d"):
            if start is None:
                start = i
        elif start is not None:
            out.append((text[start:i], start, i))
            start = None
    if start is not None:
        out.append((text[start:], start, len(text)))
    return out


def key(text):
    return tuple(w[0] for w in words(norm(text)))


def contains(sequence, phrase):
    n = len(phrase)
    return bool(n) and any(sequence[i:i+n] == phrase for i in range(len(sequence)-n+1))


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ExtractionConfigurationError("Duplicate JSON key.")
        result[k] = v
    return result


def read_json(raw):
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)


def load_catalog(metadata_path=METADATA, manifest_path=MANIFEST):
    """Read the actual metadata and verify it against the Phase 13 manifest."""
    meta_bytes = Path(metadata_path).read_bytes()
    meta = read_json(meta_bytes)
    manifest = read_json(Path(manifest_path).read_bytes())
    if (manifest.get("schema_version") != 1 or manifest.get("research_only") is not True
            or manifest.get("clinical_use_permitted") is not False
            or manifest.get("evidence_metadata_sha256") != hashlib.sha256(meta_bytes).hexdigest()):
        raise ExtractionConfigurationError("Phase 13 metadata integrity mismatch.")
    specs = manifest["evidence_catalog"]
    if not isinstance(meta, dict) or not isinstance(specs, dict) or len(meta) != 223 or set(meta) != set(specs):
        raise ExtractionConfigurationError("Expected the locked 223 evidence definitions.")
    names = manifest["feature_names"]
    if not isinstance(names, list) or len(names) != 990 or len(set(names)) != 990:
        raise ExtractionConfigurationError("Unexpected feature manifest.")
    features = set(names)
    catalog, used = {}, {"AGE", "SEX_M", "SEX_F"}
    for code, definition in sorted(meta.items()):
        if not CODE.fullmatch(code) or not isinstance(definition, dict):
            raise ExtractionConfigurationError("Invalid evidence metadata.")
        spec = specs[code]
        kind = definition.get("data_type")
        question = definition.get("question_en")
        antecedent = definition.get("is_antecedent")
        if (kind not in ("B", "C", "M") or kind != spec["type"]
                or not isinstance(question, str) or not question.strip()
                or question.strip() != spec["label"] or type(antecedent) is not bool):
            raise ExtractionConfigurationError("Evidence type, label or history flag mismatch.")
        options = []
        if kind == "B":
            if spec.get("values") != {}:
                raise ExtractionConfigurationError("Binary evidence has unexpected categories.")
            expected = {code + "__PRESENT"}
            default = None
        else:
            values = spec["values"]
            if not isinstance(values, dict) or not values:
                raise ExtractionConfigurationError("Missing locked values.")
            declared = definition.get("possible-values", definition.get("possible_values"))
            if not isinstance(declared, list) or set(map(str, declared)) != set(values):
                raise ExtractionConfigurationError("Category metadata differs from manifest.")
            default = spec.get("default_value")
            if default is not None and default not in values:
                raise ExtractionConfigurationError("Unsupported default category.")
            meanings = definition.get("value_meaning") or {}
            for val in values:
                meaning = meanings.get(val, {})
                label = meaning.get("en", val) if isinstance(meaning, dict) else val
                options.append({"value": val, "label": str(label), "is_default": val == default})
            expected = {code + "__OBSERVED", *(code+"__VALUE__"+v for v in values)}
        if not expected <= features or used & expected:
            raise ExtractionConfigurationError("Frozen token features do not match.")
        used.update(expected)
        parent = definition.get("code_question")
        catalog[code] = {"id": code, "question": question.strip(), "type": kind,
                         "is_antecedent": antecedent, "parent": parent if isinstance(parent,str) and parent != code and parent in meta else None,
                         "default_value": default, "options": options}
    if used != features:
        raise ExtractionConfigurationError("Not all frozen features were accounted for.")
    return catalog


def load_lexicon(path=LEXICON):
    payload = read_json(Path(path).read_bytes())
    if payload.get("schema_version") != 1 or not isinstance(payload.get("concepts"), list):
        raise ExtractionConfigurationError("Unsupported synonym file.")
    concepts, aliases = {}, {}
    for concept in payload["concepts"]:
        cid = concept["id"]
        if not isinstance(cid,str) or not cid or cid in concepts or not isinstance(concept["label"], str):
            raise ExtractionConfigurationError("Invalid concept ID.")
        for field in ("en", "ml", "search_terms"):
            if not isinstance(concept[field],list) or any(not isinstance(p,str) or not key(p) for p in concept[field]):
                raise ExtractionConfigurationError("Invalid concept phrases.")
        if not concept["en"] or not concept["search_terms"]:
            raise ExtractionConfigurationError("Missing English mapping phrases.")
        concepts[cid] = deepcopy(concept)
        for language in ("en", "ml"):
            for phrase in concept[language]:
                k = key(phrase)
                existing = aliases.get(k)
                if existing and existing != (cid, language):
                    raise ExtractionConfigurationError("Conflicting synonym phrases.")
                aliases[k] = (cid, language)
    if not aliases:
        raise ExtractionConfigurationError("Empty synonym vocabulary.")
    return concepts, aliases


def contextual_status(clause, start, end, lang):
    # Heuristics deliberately abstain for complex context; all results unconfirmed.
    if lang == "ml" or MALAYALAM.search(clause):
        return "uncertain"
    if OTHER.search(clause):
        return "other_person"
    if UNCERTAIN.search(clause) or "?" in clause:
        return "uncertain"
    if HISTORY.search(clause):
        return "historical_or_uncertain"
    before, after = clause[:start], clause[end:]
    # Keep negation across lists. Only a clear new first-person assertion resets it.
    negative = list(NEGATIVE.finditer(before))
    positive = [m for m in POSITIVE.finditer(before) if m.group().startswith("i ") or m.group().startswith("i'") or m.group() == "also have"]
    if POST_NEG.match(after):
        return "denied"
    if negative and (not positive or negative[-1].start() > positive[-1].start()):
        return "denied"
    return "reported"


def near_one(a,b):
    """Single insertion/deletion/substitution/transposition; no auto correction."""
    if a == b or abs(len(a)-len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i,(x,y) in enumerate(zip(a,b)) if x != y]
        return len(diffs) == 1 or (len(diffs)==2 and diffs[1]==diffs[0]+1 and a[diffs[0]]==b[diffs[1]] and a[diffs[1]]==b[diffs[0]])
    short,long = sorted((a,b),key=len)
    i = next((i for i,(x,y) in enumerate(zip(short,long)) if x!=y),len(short))
    return short == long[:i]+long[i+1:]


def base(status, **extra):
    return {"status":status,"research_only":True,"clinical_use_permitted":False,
            "emergency_screening_performed":False,"prediction_permitted":False,
            "limitation":LIMITATION, **extra}


class SymptomExtractor:
    def __init__(self, metadata_path=METADATA, manifest_path=MANIFEST, lexicon_path=LEXICON):
        self.available = False
        self._catalog, self._concepts, self._aliases = {}, {}, {}
        try:
            self._catalog = load_catalog(metadata_path, manifest_path)
            self._concepts, self._aliases = load_lexicon(lexicon_path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return
        self._questions = {cid:key(q["question"]) for cid,q in self._catalog.items()}
        self._max_alias = max(map(len,self._aliases))
        self._candidate_ids = {}
        for cid, concept in self._concepts.items():
            terms = [key(t) for t in concept["search_terms"]]
            hits = []
            for code, q in self._catalog.items():
                if q["is_antecedent"]:
                    continue
                if any(contains(self._questions[code], t) for t in terms):
                    hits.append(code)
            # Binary questions first; all hits are search suggestions, not equivalences.
            self._candidate_ids[cid] = sorted(hits,key=lambda c:(self._catalog[c]["type"]!="B", c))
        self.available = True

    def catalog(self):
        return deepcopy(list(self._catalog.values())) if self.available else []

    def coverage(self):
        return {"evidence_definitions":len(self._catalog) if self.available else 0,
                "lexical_concepts":len(self._concepts) if self.available else 0,
                "concepts_with_question_matches":sum(bool(v) for v in self._candidate_ids.values()) if self.available else 0,
                "concepts_without_question_matches":[k for k,v in self._candidate_ids.items() if not v] if self.available else []}

    def search_catalog(self, query, *, simulated_input=False):
        """Lexical search over all 223 questions including history; no inference."""
        if simulated_input is not True or not self.available or not isinstance(query,str) or len(query)>200:
            return []
        phrase = key(query)
        if not phrase:
            return []
        hits = [code for code,tokens in self._questions.items() if contains(tokens,phrase)]
        return [deepcopy(self._catalog[c]) for c in hits[:MAX_CANDIDATES]]

    def extract(self, text, *, simulated_input=False):
        if simulated_input is not True:
            return base("research_input_required",findings=[],duration_mentions=[],spelling_suggestions=[])
        if not self.available:
            return base("extractor_unavailable",findings=[],duration_mentions=[],spelling_suggestions=[])
        if not isinstance(text,str) or not text.strip() or len(text)>MAX_TEXT:
            return base("unsupported_input",findings=[],duration_mentions=[],spelling_suggestions=[])
        normalized = norm(text)
        findings, seen, durations, known_positions = {}, [], [], set()
        # Preserve question marks for uncertainty, avoid decimal splitting.
        parts = re.split(r"!(?!\d)|(?<!\d)\.|\.(?!\d)|[;\n]+|\b(?:but|however|yet)\b|(?<=\?)",normalized)
        for clause in parts:
            if not clause.strip():
                continue
            durations.extend(m.group() for m in DURATION.finditer(clause))
            tokens = words(clause)
            t = [x[0] for x in tokens]
            i = 0
            while i < len(t):
                match=None
                for n in range(min(self._max_alias,len(t)-i),0,-1):
                    alias = tuple(t[i:i+n])
                    if alias in self._aliases:
                        match=(n,self._aliases[alias]);break
                if not match:
                    i+=1;continue
                n,(cid,lang)=match
                start,end=tokens[i][1],tokens[i+n-1][2]
                # Avoid joining aliases across punctuation (e.g. chest, pain).
                if any(ch not in " \t\r\n" for ch in re.sub(r"[\w\u0d00-\u0d7f'\u200c\u200d]+","",clause[start:end])):
                    i+=1;continue
                status = contextual_status(clause,start,end,lang)
                if cid not in findings:
                    seen.append(cid);findings[cid]=[]
                findings[cid].append({"phrase":clause[start:end],"language":lang,"context":status})
                known_positions.update(t[i:i+n])
                i+=n
        output=[]
        for cid in seen:
            mentions=findings[cid]
            contexts={m["context"] for m in mentions}
            state=next(iter(contexts)) if len(contexts)==1 else "conflicting_or_uncertain"
            ids=self._candidate_ids[cid]
            output.append({"concept_id":cid,"label":self._concepts[cid]["label"],
                           "context":state,"mentions":mentions,"confirmed":False,
                           "candidate_count":len(ids),
                           "candidate_questions":[deepcopy(self._catalog[c]) for c in ids[:MAX_CANDIDATES]]})
        suggestions=[]
        singles={k[0]:cid for k,(cid,lang) in self._aliases.items() if lang=="en" and len(k)==1 and len(k[0])>=4}
        # Deduplicate, cap work and keep corrections entirely separate from findings.
        for w in dict.fromkeys(t[0] for t in words(normalized)):
            if len(suggestions)>=8:break
            if w in known_positions or w in singles or not re.fullmatch(r"[a-z]{4,30}",w):
                continue
            matches=[(alias,cid) for alias,cid in singles.items() if near_one(w,alias)]
            if matches and len({cid for _,cid in matches})==1:
                alias,cid=sorted(matches)[0]
                suggestions.append({"typed":w,"suggested_phrase":alias,"concept_id":cid,"confirmed":False})
        return base("suggestions_available" if output or suggestions else "no_supported_mentions",
                    findings=output,duration_mentions=list(dict.fromkeys(durations)),
                    spelling_suggestions=suggestions,confirmed_evidence_tokens=[],
                    requires_explicit_confirmation=True)

    def confirm_evidence(self, answers, *, simulated_input=False, confirmed=False):
        """Convert separately confirmed exact questionnaire answers, never free text.

        B: yes/no/unknown; C: one exact value or unknown; M: list of distinct
        exact values or unknown. No defaults inferred; binary no is not encoded.
        Related child evidence requires an explicitly activated parent.
        """
        def error(reason):
            return base(reason,evidence_tokens=[],requires_emergency_screening=True)
        if simulated_input is not True:return error("research_input_required")
        if not self.available:return error("extractor_unavailable")
        if confirmed is not True:return error("confirmation_required")
        if type(answers) is not dict or not answers or len(answers)>223:
            return error("invalid_answers")
        tokens, active, denied, unknown = [], set(), [], []
        for code, answer in answers.items():
            if not isinstance(code,str) or code not in self._catalog:return error("invalid_answers")
            q=self._catalog[code]
            if isinstance(answer,str) and answer=="unknown":
                unknown.append(code);continue
            if q["type"]=="B":
                if answer=="yes":tokens.append(code);active.add(code)
                elif answer=="no":denied.append(code)
                else:return error("invalid_answers")
            else:
                vals=[answer] if q["type"]=="C" and isinstance(answer,str) else answer if q["type"]=="M" and type(answer) is list else None
                if not vals or any(not isinstance(v,str) for v in vals) or len(set(vals))!=len(vals):
                    return error("invalid_answers")
                allowed={o["value"] for o in q["options"]}
                if not set(vals)<=allowed or (len(vals)>1 and q["default_value"] in vals):
                    return error("invalid_answers")
                tokens.extend(code+"_@_"+v for v in vals)
                if any(v!=q["default_value"] for v in vals):active.add(code)
        for token in tokens:
            code=token.partition("_@_")[0]
            parent=self._catalog[code]["parent"]
            if parent and parent not in active:
                return error("parent_confirmation_required")
        return base("confirmed_research_evidence",evidence_tokens=sorted(tokens),
                    denied_ids=sorted(denied),unknown_ids=sorted(unknown),
                    requires_emergency_screening=True)


def init_symptom_extractor(app):
    """Register without loading ML artifacts or opening MySQL connections."""
    k="arogya_symptom_extractor"
    if k not in app.extensions:
        app.extensions[k]=SymptomExtractor(
            app.config.get("DDXPLUS_METADATA_PATH",METADATA),
            app.config.get("PREDICTION_MANIFEST_PATH",MANIFEST),
            app.config.get("SYMPTOM_SYNONYMS_PATH",LEXICON))
    return app.extensions[k]
