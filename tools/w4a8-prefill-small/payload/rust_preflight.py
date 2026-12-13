#!/usr/bin/env python3
"""Print the exact `--args-json` the Python supervisor would hand the Rust
frontend for a given `vllm serve` command line.

`vllm/v1/utils.py::RustFrontendProcessManager` builds that JSON with
`jsonify_non_default_args(args, exclude=...)` and passes it to
`vllm-rs frontend --args-json`. Reproducing it here is what lets the dry-run
below test the REAL contract instead of a guess: a value the Rust frontend does
not accept is a startup error, and we want to know before a 30-minute session.

Usage: rust_preflight.py <model> [serve flags...]     -> prints ARGS_JSON <json>
"""

from __future__ import annotations

import json
import sys

from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.common.startup import jsonify_non_default_args
from vllm.utils.argparse_utils import FlexibleArgumentParser

# The exclusions the manager applies (vllm/v1/utils.py).
EXCLUDE = {
    "api_server_count",
    "data_parallel_rank",
    "data_parallel_external_lb",
    "data_parallel_hybrid_lb",
}


def main() -> int:
    model, flags = sys.argv[1], sys.argv[2:]
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args([model, *flags])
    payload = jsonify_non_default_args(args, exclude=EXCLUDE)
    payload["model_tag"] = getattr(args, "model_tag", None) or model
    print("ARGS_JSON " + json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
