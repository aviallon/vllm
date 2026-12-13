#!/usr/bin/env python3
"""Compare the tool-call/reasoning reports of the two frontends.

`probe_service.py` writes one report per frontend; this reads both and prints,
per case and per serving path, whether the two frontends produced the same tool
calls. Tool calls are the part a client acts on: two frontends that disagree
about the arguments of `get_weather` are two different services. `content` and
`reasoning_content` are printed too, but only the tool calls decide the verdict:
the reasoning split is a parser difference that may legitimately exist while the
call itself does not.

Usage: compare_toolcalls.py a.json b.json
"""

from __future__ import annotations

import json
import sys


def calls(reply: dict) -> list[tuple[str, str]]:
    return [(c["name"], c["arguments"]) for c in reply.get("tool_calls") or []]


def main() -> int:
    with open(sys.argv[1]) as fa, open(sys.argv[2]) as fb:
        a, b = json.load(fa), json.load(fb)
    bad = 0
    for ca, cb in zip(a, b, strict=False):
        for path in ("nonstream", "stream"):
            ra, rb = ca[path], cb[path]
            same_calls = calls(ra) == calls(rb)
            bad += 0 if same_calls else 1
            print(
                f"  {ca['name']}/{path}: tool_calls={same_calls} "
                f"content={ra['content'] == rb['content']} "
                f"reasoning={ra['reasoning'] == rb['reasoning']} "
                f"n_calls={len(calls(ra))}"
            )
            if not same_calls:
                print(f"    py={calls(ra)}")
                print(f"    rs={calls(rb)}")
        va, vb = ca.get("violations") or [], cb.get("violations") or []
        print(f"  {ca['name']} violations: py={va or 'none'} rs={vb or 'none'}")
    print(f"SAME_TOOLCALLS={'YES' if bad == 0 else f'NO ({bad} mismatched paths)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
