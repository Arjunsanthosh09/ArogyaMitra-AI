"""Document retrieval metrics for known/pooled judgments, not clinical accuracy."""
from __future__ import annotations

import math
from statistics import mean
from .document_loader import require


def unique_documents(ranked_rows):
    """Collapse passages by document in first-occurrence order."""
    seen, results = set(), []
    for row in ranked_rows:
        doc = row["document_id"]
        if doc not in seen:
            seen.add(doc)
            results.append(row)
    return results


def metrics_at_k(ranked_ids, judgments, k):
    """Evaluate a unique document ranking against known graded judgments.

    Unknown documents receive zero *known* gain, not an actual negative label.
    P@k uses a fixed k denominator even when fewer documents are returned.
    AP@k divides by min(k, positive judgments); nDCG uses 2**grade-1.
    R@k is recall of known positives only; true exhaustive recall is unknown.
    """
    require(type(k) is int and k > 0 and isinstance(judgments, dict)
            and all(type(g) is int and g in (0, 1, 2) for g in judgments.values()),
            "Invalid metric inputs")
    require(len(ranked_ids) == len(set(ranked_ids)), "Duplicate document ID in ranking")
    relevant = {doc for doc, grade in judgments.items() if grade > 0}
    require(bool(relevant), "No positive judgment; ranking metrics undefined")
    ids = ranked_ids[:k]
    grades = [judgments.get(d, 0) for d in ids]
    hits = sum(g > 0 for g in grades)
    p = hits / k
    recall = hits / len(relevant)
    p_returned = hits / len(ids) if ids else 0.0
    f1 = 2 * p_returned * recall / (p_returned + recall) if p_returned + recall else 0.0
    cumulative = 0
    ap_sum, rr = 0.0, 0.0
    for rank, g in enumerate(grades, 1):
        if g > 0:
            cumulative += 1
            ap_sum += cumulative / rank
            if rr == 0:
                rr = 1 / rank
    def dcg(values):
        return sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(values, 1))
    ideal = dcg(sorted(judgments.values(), reverse=True)[:k])
    return dict(precision=p, recall=recall, precision_returned=p_returned,
                f1_returned=f1, reciprocal_rank=rr,
                average_precision=ap_sum / min(k, len(relevant)),
                ndcg=dcg(grades) / ideal, hit_rate=float(hits > 0),
                returned=len(ids), known_relevant_retrieved=hits,
                unjudged_returned=sum(d not in judgments for d in ids),
                abstained=float(not ids))


def aggregate_metrics(rows, ks):
    """Macro-average queries with at least one known positive."""
    evaluated = [row for row in rows if any(v > 0 for v in row["judgments"].values())]
    result = dict(total_queries=len(rows), evaluated_queries=len(evaluated),
                  no_known_positive_queries=len(rows)-len(evaluated), at_k={})
    for k in ks:
        values = [metrics_at_k(row["ranked_ids"], row["judgments"], k) for row in evaluated]
        if not values:
            result["at_k"][str(k)] = None
            continue
        avg = {key: mean(v[key] for v in values) for key in values[0]}
        avg["mrr"] = avg.pop("reciprocal_rank")
        avg["map"] = avg.pop("average_precision")
        result["at_k"][str(k)] = avg
    return result
