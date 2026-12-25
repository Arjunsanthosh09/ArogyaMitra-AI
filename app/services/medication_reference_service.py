"""Medication transcription validation and bounded, read-only public reference lookup.

No model-generated medical advice, no fuzzy identity resolution, and no dosing engine.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import time
import unicodedata
from urllib.parse import urlencode

FIELDS = {"name":120,"strength":100,"dosage":100,"frequency":100,
          "duration":100,"food":160,"instructions":500}
TYPES = {"IN":"Ingredient", "PIN":"Precise ingredient", "MIN":"Multiple ingredients",
         "BN":"Brand name", "SCD":"Clinical drug product", "SBD":"Branded drug product",
         "GPCK":"Generic pack", "BPCK":"Branded pack"}
MAX_ENTRIES = 30
MAX_CONCEPTS = 4
MAX_LABELS = 5
RXNAV = "https://rxnav.nlm.nih.gov/REST"
FDA = "https://api.fda.gov/drug/label.json"
RXCUI = re.compile(r"[0-9]{1,12}")
SET_ID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .,+/%()\[\]&'\-]{0,119}")
SECTION_NAMES = [
    ("boxed_warning","Boxed warning"), ("warnings_and_cautions","Warnings and precautions"),
    ("warnings","Warnings"), ("contraindications","Contraindications"),
    ("indications_and_usage","Labelled indications"), ("purpose","Labelled purpose"),
    ("mechanism_of_action","How it works — mechanism of action"),
    ("clinical_pharmacology","Clinical pharmacology"), ("pharmacodynamics","Pharmacodynamics"),
    ("description","Description"), ("dosage_forms_and_strengths","Formulations and strengths"),
    ("active_ingredient","Active ingredient"), ("adverse_reactions","Adverse reactions"),
    ("drug_interactions","Drug interactions"), ("pregnancy","Pregnancy"),
    ("ask_doctor_or_pharmacist","Ask a doctor or pharmacist"),
]
MAX_SECTION_CHARS = 12000


class ReferenceError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def text_field(value, maximum, *, required=False):
    if not isinstance(value, str):
        raise ValueError("Invalid text")
    value = value.strip()
    if (len(value) > maximum or (required and not value)
            or any(unicodedata.category(c).startswith("C") for c in value)):
        raise ValueError("Invalid text")
    return value


def validate_entry(data, count):
    if not isinstance(data, dict) or set(data) != set(FIELDS) | {"page"}:
        raise ValueError("Invalid medication fields")
    page = data["page"]
    if isinstance(page,str) and re.fullmatch(r"[1-9][0-9]?",page):
        page = int(page)
    if type(page) is not int or type(count) is not int or not 1 <= page <= count <= 10:
        raise ValueError("Invalid source page")
    output = {"page":page}
    for key, maximum in FIELDS.items():
        output[key] = text_field(data[key],maximum,required=key=="name")
    return output


def query_name(value):
    value = text_field(value,120,required=True)
    if not TERM.fullmatch(value) or not any(c.isalpha() for c in value):
        raise ValueError("Use a single medicine name, optionally including product strength and form.")
    return value


def _safe_ref_text(value, cap=300):
    if not isinstance(value,str):
        raise ReferenceError("invalid_response")
    # Preserve readable source content; reject invisible control/bidi characters.
    value = re.sub(r"[\r\n\t]+", " ", value).strip()
    try:
        return text_field(value,cap,required=True)
    except ValueError:
        raise ReferenceError("invalid_response") from None


def _string_array(value, *, cap=300, limit=30):
    if value is None:
        return []
    if not isinstance(value,list) or len(value)>500 or any(not isinstance(x,str) for x in value):
        raise ReferenceError("invalid_response")
    return [_safe_ref_text(x,cap) for x in value[:limit] if x.strip()]


def _cui(value):
    if not isinstance(value,str) or not RXCUI.fullmatch(value):
        raise ReferenceError("invalid_response")
    return value


def _setid(value):
    if not isinstance(value,str) or not SET_ID.fullmatch(value):
        raise ReferenceError("invalid_response")
    return value.lower()


def _obj(value):
    if not isinstance(value,dict):
        raise ReferenceError("invalid_response")
    return value


def _matches(record, concept):
    meta = _obj(record.get("openfda",{}))
    kinds = _string_array(meta.get("product_type"))
    if not any(x.upper() in {"HUMAN PRESCRIPTION DRUG","HUMAN OTC DRUG"} for x in kinds):
        return False
    if concept["rxcui"] in _string_array(meta.get("rxcui"),cap=12,limit=500):
        return True
    field = {"BN":"brand_name","IN":"generic_name","PIN":"generic_name","MIN":"generic_name"}.get(concept["tty"])
    return bool(field and any(x.casefold()==concept["name"].casefold()
                              for x in _string_array(meta.get(field),limit=500)))


def _label_query(concept):
    exact = 'openfda.rxcui:"'+_cui(concept["rxcui"])+'"'
    field = {"BN":"brand_name","IN":"generic_name","PIN":"generic_name","MIN":"generic_name"}.get(concept["tty"])
    # The strict name grammar disallows quote and search-operator injection.
    if field and TERM.fullmatch(concept["name"]):
        exact = '('+exact+' OR openfda.'+field+'.exact:"'+concept["name"].upper()+'")'
    return exact


def label_summary(record):
    meta = _obj(record.get("openfda",{}))
    setid = _setid(record.get("set_id"))
    date = record.get("effective_time","")
    if not isinstance(date,str) or (date and not re.fullmatch(r"[0-9]{8}",date)):
        raise ReferenceError("invalid_response")
    version = record.get("version","")
    if not isinstance(version,str) or (version and not re.fullmatch(r"[0-9]{1,10}",version)):
        raise ReferenceError("invalid_response")
    return {"set_id":setid,"version":version,"date":date,
            "brand":_string_array(meta.get("brand_name")),
            "generic":_string_array(meta.get("generic_name")),
            "manufacturer":_string_array(meta.get("manufacturer_name")),
            "route":_string_array(meta.get("route")),
            "product_type":_string_array(meta.get("product_type")),
            "rxcuis":_string_array(meta.get("rxcui"),cap=12),
            "source_url":"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="+setid,
            "api_url":FDA+"?"+urlencode({"search":'set_id:"'+setid+'"'})}


def label_detail(record):
    detail = label_summary(record)
    sections = []
    for key,title in SECTION_NAMES:
        raw = record.get(key)
        if raw is None:
            continue
        if not isinstance(raw,list) or any(not isinstance(x,str) for x in raw):
            raise ReferenceError("invalid_response")
        safe = "\n\n".join(raw).strip()
        if any(unicodedata.category(c).startswith("C") and c not in "\n\r\t" for c in safe):
            raise ReferenceError("invalid_response")
        if safe:
            sections.append({"key":key,"title":title,"text":safe[:MAX_SECTION_CHARS],
                             "truncated":len(safe)>MAX_SECTION_CHARS})
    detail["sections"]=sections
    detail["retrieved_at"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
    return detail


class PublicReferenceClient:
    """Fixed HTTPS endpoints, no redirects/proxies, bounded responses and timeouts."""
    def __init__(self, fetch=None):
        # Injection point for synthetic tests, not user-controlled URLs.
        self._fetch = fetch or self._http_json

    @staticmethod
    def _http_json(url, params):
        try:
            import httpx
        except ImportError:
            raise ReferenceError("unavailable") from None
        try:
            with httpx.Client(timeout=httpx.Timeout(8.0,connect=4.0),
                              follow_redirects=False,trust_env=False) as client:
                start=time.monotonic()
                with client.stream("GET",url,params=params,headers={"Accept":"application/json"}) as response:
                    no_result_candidate=response.status_code==404 and url==FDA
                    if response.status_code==429:
                        raise ReferenceError("rate_limited")
                    if (response.status_code!=200 and not no_result_candidate) or "application/json" not in response.headers.get("Content-Type","").lower():
                        raise ReferenceError("unavailable")
                    buffer=bytearray()
                    limit=5_000_000 if url==FDA else 256_000
                    for chunk in response.iter_bytes():
                        if len(buffer)+len(chunk)>limit or time.monotonic()-start>15:
                            raise ReferenceError("response_limit")
                        buffer.extend(chunk)
                    payload=_obj(json.loads(buffer))
                    if no_result_candidate:
                        error=payload.get("error")
                        if isinstance(error,dict) and error.get("code")=="NOT_FOUND":
                            return {"results":[]}
                        raise ReferenceError("unavailable")
                    return payload
        except ReferenceError:
            raise
        except (ValueError,TypeError,RecursionError):
            raise ReferenceError("invalid_response") from None
        except httpx.TimeoutException:
            raise ReferenceError("timeout") from None
        except httpx.HTTPError:
            raise ReferenceError("unavailable") from None

    def search(self, query):
        name=query_name(query)
        payload=_obj(self._fetch(RXNAV+"/rxcui.json",{"name":name,"search":0,"allsrc":0}))
        group=_obj(payload.get("idGroup",{}))
        ids=group.get("rxnormId") or []
        if not isinstance(ids,list) or len(ids)>1000:
            raise ReferenceError("invalid_response")
        ids=list(dict.fromkeys(_cui(x) for x in ids))
        # Do not arbitrarily choose one among excessive possibilities.
        if len(ids)>MAX_CONCEPTS:
            raise ReferenceError("too_many")
        concepts=[]
        for cui in ids:
            p=_obj(self._fetch(RXNAV+"/rxcui/"+cui+"/properties.json",{}))
            prop=p.get("properties")
            if prop is None:
                continue
            prop=_obj(prop)
            if _cui(prop.get("rxcui"))!=cui:
                raise ReferenceError("invalid_response")
            if prop.get("tty") not in TYPES or prop.get("suppress")!="N":
                continue
            concepts.append({"rxcui":cui,"name":_safe_ref_text(prop.get("name")),
                             "tty":prop["tty"],"type_label":TYPES[prop["tty"]],
                             "synonym":_safe_ref_text(prop["synonym"]) if prop.get("synonym") else ""})
        return concepts

    def labels(self, concept):
        criterion=_label_query(concept)
        data=_obj(self._fetch(FDA,{"search":criterion,"limit":MAX_LABELS}))
        records=data.get("results")
        if not isinstance(records,list) or len(records)>MAX_LABELS:
            raise ReferenceError("invalid_response")
        result=[]
        seen=set()
        for record in records:
            record=_obj(record)
            if not _matches(record,concept):
                continue
            item=label_summary(record)
            if item["set_id"] not in seen:
                result.append(item)
                seen.add(item["set_id"])
        return result

    def detail(self, concept, setid, version):
        setid=_setid(setid)
        data=_obj(self._fetch(FDA,{"search":'set_id:"'+setid+'"',"limit":1}))
        records=data.get("results")
        if not isinstance(records,list) or len(records)!=1:
            raise ReferenceError("label_changed")
        row=_obj(records[0])
        if (_setid(row.get("set_id"))!=setid or row.get("version","")!=version
                or not _matches(row,concept)):
            raise ReferenceError("label_changed")
        return label_detail(row)
