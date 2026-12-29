#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate a vLLM hidden-state capture directory.

Exit code 0 when every manifest, tensor file, digest, token range, P/D join,
budget/drop policy, tag/layer set and TP rank proof is complete and consistent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vllm.capture.validate import validate_capture_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", help="VLLM_CAPTURE_DIR to validate")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="report incomplete requests as warnings instead of errors",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    args = parser.parse_args(argv)

    report = validate_capture_dir(
        args.capture_dir, require_complete=not args.allow_incomplete
    )
    if args.json:
        print(
            json.dumps(
                {
                    "ok": report.ok,
                    "errors": report.errors,
                    "warnings": report.warnings,
                    "manifests": report.manifests,
                    "requests": report.requests,
                    "bytes": report.bytes,
                    "tokens": report.tokens,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(
            f"capture: {report.manifests} manifests, {report.requests} requests, "
            f"{report.tokens} tokens, {report.bytes} bytes"
        )
        for warning in report.warnings:
            print(f"WARN: {warning}")
        for error in report.errors:
            print(f"ERROR: {error}")
        print("VALID" if report.ok else f"INVALID ({len(report.errors)} errors)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
