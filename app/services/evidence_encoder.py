"""Encode explicit DDXPlus tokens using the exact frozen 990-feature order.

No text extraction, inferred evidence, negative-symptom representation, or
clinical interpretation. Unreported groups stay unobserved/zero as in
training; this is an encoding convention, not proof that symptoms are absent.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from ..utils.prediction_validators import PredictionInputError, validate_simulated_input

N_FEATURES=990
N_GROUPS=223


def build_catalog(feature_names, feature_to_group, evidence_to_group, metadata):
    """Rebuild the token catalog independently from verified ordered features."""
    names=list(feature_names)
    ftg=np.asarray(feature_to_group,dtype=int)
    if len(names)!=N_FEATURES or len(set(names))!=N_FEATURES or ftg.shape!=(N_FEATURES,):
        raise ValueError("Unexpected feature order or group mapping.")
    if not isinstance(metadata,dict) or set(metadata)!=set(evidence_to_group):
        raise ValueError("Evidence definitions differ from the locked evidence mapping.")
    if len(evidence_to_group)!=N_GROUPS or len(set(evidence_to_group.values()))!=N_GROUPS:
        raise ValueError("Expected 223 distinct evidence groups.")
    index={name:i for i,name in enumerate(names)}
    demographics={index[k] for k in ("AGE","SEX_M","SEX_F")}
    if set(np.flatnonzero(ftg<0).tolist())!=demographics:
        raise ValueError("Unexpected demographic mapping.")
    catalog={}
    consumed=set(demographics)
    for code,g in sorted(evidence_to_group.items()):
        g=int(g)
        definition=metadata[code]
        kind=definition.get("data_type")
        label=next((definition[k].strip() for k in ("question_en","name","question")
                    if isinstance(definition.get(k),str) and definition[k].strip()),code)
        cols=set(np.flatnonzero(ftg==g).tolist())
        if kind=="B":
            name=code+"__PRESENT"
            if name not in index or cols!={index[name]}:
                raise ValueError("Unexpected binary feature encoding: "+code)
            spec={"group_id":g,"type":"B","label":label,
                  "present_column":index[name],"values":{},"default_value":None}
        elif kind in ("C","M"):
            observed=code+"__OBSERVED"
            prefix=code+"__VALUE__"
            if observed not in index:
                raise ValueError("Missing observed feature: "+code)
            values={names[i][len(prefix):]:i for i in cols if names[i].startswith(prefix)}
            if not values or cols!={index[observed],*values.values()}:
                raise ValueError("Unexpected categorical feature encoding: "+code)
            declared=definition.get("possible_values")
            if isinstance(declared,list) and set(map(str,declared))!=set(values):
                raise ValueError("Metadata category values differ from feature mapping: "+code)
            default=definition.get("default_value")
            default=None if default is None else str(default)
            if default is not None and default not in values:
                # A metadata default not encoded as a category must not be inferred.
                default=None
            spec={"group_id":g,"type":kind,"label":label,
                  "observed_column":index[observed],"values":values,"default_value":default}
        else:
            raise ValueError("Unsupported evidence definition type: "+code)
        if consumed & cols:
            raise ValueError("Feature group overlap.")
        consumed.update(cols);catalog[code]=spec
    if consumed!=set(range(N_FEATURES)):
        raise ValueError("Catalog does not cover every frozen feature.")
    return catalog


class EvidenceEncoder:
    """Strict structured token encoder for the research service."""
    def __init__(self,feature_names,catalog):
        self.feature_names=list(feature_names)
        self.catalog=catalog
        self.index={name:i for i,name in enumerate(self.feature_names)}

    def encode(self,age,sex,evidences,*,simulated_input,explain=False):
        age,sex,tokens=validate_simulated_input(age,sex,evidences,
                                               simulated_input=simulated_input,explain=explain)
        grouped=defaultdict(list)
        for token in tokens:
            code,sep,value=token.partition("_@_")
            spec=self.catalog.get(code)
            if spec is None:
                raise PredictionInputError("unknown_evidence", "An evidence ID is outside the supported dataset.")
            if spec["type"]=="B":
                if sep:
                    raise PredictionInputError("invalid_binary_token","Binary presence requires the bare evidence ID.")
                grouped[code].append(None)
            else:
                if not sep or value not in spec["values"]:
                    raise PredictionInputError("unsupported_category","A categorical evidence value does not exist in the frozen mapping.")
                grouped[code].append(value)
        data={self.index["AGE"]:float(age),self.index["SEX_"+sex]:1.0}
        for code,values in grouped.items():
            spec=self.catalog[code]
            if spec["type"]=="B":
                data[spec["present_column"]]=1.0
            else:
                if spec["type"]=="C" and len(values)!=1:
                    raise PredictionInputError("conflicting_category","Single-choice evidence must have exactly one value.")
                # Conservatively refuse a default category mixed with other M choices.
                if (spec["type"]=="M" and len(values)>1 and spec["default_value"] is not None
                        and spec["default_value"] in values):
                    raise PredictionInputError("conflicting_default","Default and other values cannot be combined in this research encoder.")
                data[spec["observed_column"]]=1.0
                for value in values:
                    data[spec["values"][value]]=1.0
        cols=np.asarray(sorted(k for k,v in data.items() if v!=0),dtype=np.int32)
        vals=np.asarray([data[k] for k in cols],dtype=np.float32)
        x=csr_matrix((vals,cols,np.asarray([0,len(cols)],dtype=np.int32)),shape=(1,N_FEATURES))
        return x,len(grouped)

    def evidence_labels(self):
        return {int(v["group_id"]):v["label"] for v in self.catalog.values()}
