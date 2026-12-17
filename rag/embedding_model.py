"""Pinned offline BGE embedding encoder with explicit token limits.
Only model artifacts may be downloaded, and solely on explicit opt-in.
"""
from __future__ import annotations

import importlib.metadata as package_metadata
from pathlib import Path
import platform

import numpy as np

from .document_loader import read_json, require, verify_sha
from .inspect_medical_datasets import digest

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt")
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
KEYS = {"schema_version", "version", "model_id", "model_revision", "dimension", "max_tokens",
        "batch_size", "cpu_threads", "backend", "metric", "oversize_policy", "query_instruction"}


def load_embedding_config(path):
    c = read_json(path)
    require(isinstance(c, dict) and set(c) == KEYS and type(c["schema_version"]) is int
            and c["schema_version"] == 1 and c["version"] == "18.5.1",
            "Invalid embedding configuration")
    require(c["model_id"] == MODEL_ID and c["model_revision"] == MODEL_REVISION
            and type(c["dimension"]) is int and c["dimension"] == 384
            and type(c["max_tokens"]) is int and c["max_tokens"] == 512
            and c["metric"] == "cosine" and c["oversize_policy"] == "exclude_and_report"
            and c["query_instruction"] == QUERY_INSTRUCTION, "Unsupported model or embedding policy")
    require(c["backend"] in {"auto", "faiss", "numpy"}
            and type(c["batch_size"]) is int and 1 <= c["batch_size"] <= 128
            and type(c["cpu_threads"]) is int and 1 <= c["cpu_threads"] <= 64, "Invalid embedding settings")
    return c


def package_version(name):
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return None


def normalize_vectors(vectors, *, rows=None, dimension=None):
    """Require real finite nonzero rows; use normalized float32 throughout."""
    raw = np.asarray(vectors)
    require(raw.ndim == 2 and raw.dtype.kind == "f" and raw.shape[0] > 0 and raw.shape[1] > 0,
            "Expected a nonempty floating-point matrix")
    require((rows is None or raw.shape[0] == rows) and
            (dimension is None or raw.shape[1] == dimension), "Unexpected embedding dimensions")
    require(bool(np.isfinite(raw).all()), "Nonfinite embedding values")
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    require(bool(np.isfinite(raw).all()), "Embedding overflow converting to float32")
    norms = np.linalg.norm(raw.astype(np.float64), axis=1)
    require(bool(np.isfinite(norms).all()) and bool((norms > 1e-12).all()), "Zero or invalid embedding norm")
    normalized = np.ascontiguousarray(raw / norms[:, None], dtype=np.float32)
    validate_normalized_vectors(normalized, rows=rows, dimension=dimension)
    return normalized


def validate_normalized_vectors(vectors, *, rows=None, dimension=None):
    require(isinstance(vectors, np.ndarray) and vectors.ndim == 2 and vectors.dtype == np.float32
            and vectors.shape[0] > 0 and vectors.shape[1] > 0 and vectors.flags.c_contiguous,
            "Invalid float32 vector matrix")
    require((rows is None or vectors.shape[0] == rows) and
            (dimension is None or vectors.shape[1] == dimension), "Vector shape mismatch")
    require(bool(np.isfinite(vectors).all()) and bool(np.allclose(
        np.linalg.norm(vectors.astype(np.float64), axis=1), 1.0, atol=2e-5, rtol=0)),
        "Nonfinite or non-unit vector")
    return True


class BGEEncoder:
    """Transformers backend for the published BGE sentence-embedding checkpoint."""

    def __init__(self, config, *, allow_download=False):
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install requirements-rag.txt in a compatible Python environment") from exc
        self.config = config
        self.torch = torch
        self.dimension = config["dimension"]
        self.max_tokens = config["max_tokens"]
        torch.set_num_threads(config["cpu_threads"])
        print("Loading pinned BGE model (download enabled)" if allow_download else "Loading pinned BGE model from local cache")
        # Use the standard Hugging Face cache. No medical records or queries are supplied to the Hub.
        snapshot = Path(snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
            allow_patterns=list(MODEL_FILES), local_files_only=not allow_download, token=False))
        require(snapshot.name == MODEL_REVISION, "Cached model revision mismatch")
        paths = {name: snapshot / name for name in MODEL_FILES}
        require(all(path.is_file() for path in paths.values()), "Pinned model snapshot is incomplete")
        self._hashes = {name: digest(path) for name, path in paths.items()}
        self._paths = paths
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True,
                                                        trust_remote_code=False, use_fast=True)
        self.model = AutoModel.from_pretrained(str(snapshot), local_files_only=True,
            trust_remote_code=False, use_safetensors=True).to("cpu").eval()
        require(self.model.config.model_type == "bert"
                and self.model.config.hidden_size == self.dimension
                and self.model.config.max_position_embeddings >= self.max_tokens
                and self.tokenizer.model_max_length >= self.max_tokens,
                "Model architecture or tokenizer limit mismatch")
        self.metadata = dict(model_id=MODEL_ID, revision=MODEL_REVISION, dimension=self.dimension,
            max_tokens=self.max_tokens, pooling="cls", normalization="l2", device="cpu",
            document_prefix="", query_instruction=QUERY_INSTRUCTION,
            model_file_hashes=self._hashes.copy(),
            python_version=platform.python_version(), packages={
                name: package_version(name) for name in ("torch", "transformers", "huggingface-hub", "safetensors", "numpy")})
        self.verify_model_files()

    def verify_model_files(self):
        for name, path in self._paths.items():
            verify_sha(path, self._hashes[name])

    def _texts(self, texts, *, query=False):
        require(isinstance(texts, list) and bool(texts) and all(isinstance(t, str) and t.strip() for t in texts),
                "Encoder inputs must be nonempty strings")
        return [self.config["query_instruction"] + t if query else t for t in texts]

    def token_counts(self, texts, *, query=False):
        inputs = self._texts(texts, query=query)
        encoded = self.tokenizer(inputs, add_special_tokens=True, padding=False,
                                 truncation=False, return_attention_mask=False,
                                 return_token_type_ids=False, verbose=False)
        counts = [len(ids) for ids in encoded["input_ids"]]
        require(len(counts) == len(inputs) and all(n > 0 for n in counts), "Invalid tokenizer output")
        return counts

    def encode(self, texts, *, query=False):
        inputs = self._texts(texts, query=query)
        counts = self.token_counts(texts, query=query)
        require(max(counts) <= self.max_tokens, "Oversized model input; refusing silent truncation")
        encoded = self.tokenizer(inputs, add_special_tokens=True, padding=True, truncation=False,
                                 return_tensors="pt", verbose=False)
        actual = encoded["attention_mask"].sum(dim=1).tolist()
        require(actual == counts and encoded["input_ids"].shape[1] <= self.max_tokens,
                "Tokenizer changed length or exceeded model limit")
        with self.torch.inference_mode():
            output = self.model(**encoded).last_hidden_state[:, 0, :]
        return normalize_vectors(output.detach().cpu().float().numpy(),
                                 rows=len(inputs), dimension=self.dimension)
