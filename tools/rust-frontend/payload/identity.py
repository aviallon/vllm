#!/usr/bin/env python3
"""Print what the image actually ships, before anything is measured.

Not a test: the two facts a run has to be read against — which `vllm` this pod
has, and whether its `EngineCoreOutput` is the appended one the frontend's
decoder expects (the field names are read with `ast`, so this costs no GPU and
no import of the platform code).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import importlib.util
import os
import sys


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else ""
    if model:
        print("model", model)
        cfg = os.path.join(model, "config.json")
        if os.path.exists(cfg):
            with open(cfg, "rb") as fh:
                print("config_sha256", hashlib.sha256(fh.read()).hexdigest())
    print("vllm", importlib.metadata.version("vllm"))
    pkg = os.path.dirname(importlib.util.find_spec("vllm").origin)
    print("pkg", pkg)

    engine = os.path.join(pkg, "v1/engine/__init__.py")
    with open(engine, "rb") as fh:
        raw = fh.read()
    print("engine_init_sha256", hashlib.sha256(raw).hexdigest())
    tree = ast.parse(raw)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "EngineCoreOutput"
    )
    names = [n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)]
    print("EngineCoreOutput_fields", len(names), "last:", names[-3:])

    binary = os.path.join(pkg, "vllm-rs")
    if os.path.isfile(binary):
        with open(binary, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        print("rust_binary", binary, digest)
    else:
        print("rust_binary ABSENT", binary)
    print("VLLM_USE_RUST_FRONTEND", os.environ.get("VLLM_USE_RUST_FRONTEND", "<unset>"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
