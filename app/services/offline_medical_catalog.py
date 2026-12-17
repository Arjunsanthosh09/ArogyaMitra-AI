"""Flask integration hook for the Phase 19.1 local research catalog.

No heavy inference dependencies are imported; this module does not register
routes, inspect patient records, start a process or create database tables.
The Phase 18.8 build_care_information adapter accepts this reader directly.
"""
from pathlib import Path

from rag.offline_catalog import OfflineMedicalCatalog

EXTENSION_KEY = "arogya_offline_medical_catalog"


def create_offline_medical_catalog(project_root=None, *, research_only=False):
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    return OfflineMedicalCatalog(root, research_only=research_only)


def init_offline_medical_catalog(app, *, project_root=None):
    """Call once from create_app after app config is set, if explicitly enabled.

    A missing/stale catalog fails initialization rather than silently using
    unverified data. Leave disabled until the env_rag build/verification passes.
    """
    if app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED", False) is not True:
        return None
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Offline catalog already initialized")
    catalog = create_offline_medical_catalog(project_root, research_only=True)
    app.extensions[EXTENSION_KEY] = catalog
    return catalog
