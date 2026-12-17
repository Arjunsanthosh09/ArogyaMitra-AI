"""Verify or inspect the local catalog using only the Python standard library."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.offline_catalog import INTENTS, OfflineMedicalCatalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--research-only", action="store_true")
    parser.add_argument("--condition", help="Exact locked model label. No symptom or patient input.")
    parser.add_argument("--intent", choices=INTENTS, default="overview")
    args = parser.parse_args()
    if not args.research_only:
        parser.error("--research-only is required")
    try:
        catalog = OfflineMedicalCatalog(args.root, research_only=True)
        result = (catalog.build_packet(args.condition, intent=args.intent, research_only=True)
                  if args.condition else catalog.describe())
        print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
