"""Exact cosine similarity on normalized float32 embeddings; no pickle."""
from __future__ import annotations

import numpy as np

from .document_loader import require
from .embedding_model import validate_normalized_vectors


def resolve_backend(requested):
    require(requested in {"auto", "faiss", "numpy"}, "Invalid backend")
    if requested == "numpy":
        return "numpy"
    try:
        import faiss
        require(hasattr(faiss, "IndexFlatIP"), "FAISS IndexFlatIP not available")
    except (ImportError, OSError, RuntimeError) as exc:
        if requested == "faiss":
            raise RuntimeError("FAISS unavailable. Install faiss-cpu or explicitly use --backend numpy") from exc
        print("FAISS unavailable; using exact NumPy cosine search.")
        return "numpy"
    return "faiss"


class ExactVectorIndex:
    def __init__(self, vectors, backend):
        validate_normalized_vectors(vectors)
        require(backend in {"faiss", "numpy"}, "Backend must be resolved")
        self.vectors = vectors
        self.backend = backend
        self.index = None
        if backend == "faiss":
            import faiss
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def search(self, queries, k=10):
        validate_normalized_vectors(queries, dimension=self.vectors.shape[1])
        require(type(k) is int and k > 0, "Invalid top-k")
        k = min(k, len(self.vectors))
        if self.backend == "faiss":
            scores, ids = self.index.search(queries, k)
        else:
            similarity = queries @ self.vectors.T
            ids = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
            scores = np.take_along_axis(similarity, ids, axis=1)
        require(scores.shape == ids.shape == (len(queries), k)
                and bool(np.isfinite(scores).all())
                and bool((np.abs(scores) <= 1.0001).all())
                and bool(((ids >= 0) & (ids < len(self.vectors))).all())
                and all(len(set(row.tolist())) == k for row in ids), "Invalid search result")
        return scores, ids

    def verify_search(self, queries, k=10):
        scores, ids = self.search(queries, k)
        exact = queries @ self.vectors.T
        k = ids.shape[1]
        actual = np.take_along_axis(exact, ids, axis=1)
        reference = -np.sort(-exact, axis=1)[:, :k]
        require(bool(np.allclose(scores, actual, atol=2e-5, rtol=0))
                and bool(np.allclose(scores, reference, atol=2e-5, rtol=0)),
                "Exact cosine parity failed")
        return scores, ids

    def save(self, directory):
        np.save(directory / "embeddings.npy", self.vectors, allow_pickle=False)
        if self.backend == "faiss":
            import faiss
            faiss.write_index(self.index, str(directory / "medical_index.faiss"))

    @classmethod
    def read_verified(cls, directory, backend, *, dimension, count):
        """Only call after verifying file hashes against a trusted local manifest.

        FAISS native deserialization must never accept uploaded or untrusted files.
        """
        vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
        validate_normalized_vectors(vectors, rows=count, dimension=dimension)
        obj = cls.__new__(cls)
        obj.vectors, obj.backend, obj.index = vectors, backend, None
        require(backend in {"faiss", "numpy"}, "Unexpected stored backend")
        if backend == "faiss":
            import faiss
            idx = faiss.read_index(str(directory / "medical_index.faiss"))
            require(isinstance(idx, faiss.IndexFlatIP) and idx.metric_type == faiss.METRIC_INNER_PRODUCT
                    and idx.d == dimension and idx.ntotal == count and idx.is_trained,
                    "Unexpected FAISS index type, metric or shape")
            require(bool(np.array_equal(idx.reconstruct_n(0, count), vectors)), "FAISS vector roundtrip mismatch")
            obj.index = idx
        return obj
