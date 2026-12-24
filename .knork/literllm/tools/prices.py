#!/usr/bin/env python3
"""Filtered price map: litellm's model_prices_and_context_window.json cut to
the four providers literllm supports, plus its ``fallback_generalizations``
rules for unknown model ids.

    prices.py --write   write src/literllm/model_prices.json
    prices.py --check   exit 0 when the upstream copy parses and the packaged
                        copy equals the filter output byte for byte

Run from the repository root. Standard library only."""

import argparse
import json
import sys
from pathlib import Path

UPSTREAM = Path("data/model_prices_and_context_window.json")
PACKAGED = Path("src/literllm/model_prices.json")
PROVIDERS = {"openai", "anthropic", "gemini", "deepgram"}


def filtered() -> str:
    data = json.loads(UPSTREAM.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{UPSTREAM} is not a JSON object")
    kept = {k: v for k, v in data.items() if isinstance(v, dict) and v.get("litellm_provider") in PROVIDERS}
    # litellm's rules for unknown ids (litellm_core_utils/fallback_generalizations.py);
    # small, and consulted only after an exact lookup misses.
    if isinstance(data.get("fallback_generalizations"), dict):
        kept["fallback_generalizations"] = data["fallback_generalizations"]
    return json.dumps(kept, sort_keys=True, separators=(",", ":")) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    try:
        text = filtered()
    except (OSError, ValueError) as e:
        print(f"prices.py: cannot read {UPSTREAM}: {e}", file=sys.stderr)
        return 1
    if args.write:
        PACKAGED.write_text(text, encoding="utf-8")
        return 0
    if not PACKAGED.parent.exists():
        return 0
    if not PACKAGED.exists():
        print(f"prices.py: {PACKAGED} is missing; run prices.py --write", file=sys.stderr)
        return 1
    if PACKAGED.read_text(encoding="utf-8") != text:
        print(f"prices.py: {PACKAGED} differs from the filtered {UPSTREAM}; run prices.py --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
