"""Optional local RAG factory for a future research-only Flask integration.

This module does not load Torch, FAISS or the app factory on import. Do not
initialize it in env1 unless its dependencies and checkpoint are compatible.
The Phase 18.8 CLI runs in the existing env_rag (Python 3.12).
"""
from pathlib import Path


def create_medical_rag(project_root=None, *, research_only=False):
    if research_only is not True:
        raise ValueError("Explicit research_only=True is required")
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    try:
        from rag.medical_information_engine import MedicalInformationEngine
    except ImportError as exc:
        raise RuntimeError("Medical RAG dependencies unavailable; use your env_rag environment.") from exc
    return MedicalInformationEngine(root)
