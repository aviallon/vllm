# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reachability proof for Qwen4-35B-A3B (model_type qwen4_moe) on the
rebase-prep branch, CPU-only, no weights, no torch.

Three checks:
1. registry.py maps "Qwen4MoeForConditionalGeneration" to the existing
   Qwen4ExpForConditionalGeneration class (static source check).
2. models/config.py MODELS_CONFIG_MAP maps the same arch to
   Qwen4ExpForConditionalGenerationConfig (static source check).
3. The REAL adapter branch from vllm/transformers_utils/config.py (extracted
   by name from the source, not re-typed) converts the real
   Qwen/Qwen4-35B-A3B config.json into a transformers Qwen4ExpConfig.

Usage: python qwen4_moe_reachability.py <repo_root> <config.json>
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path


def check_registry(repo: Path) -> None:
    src = (repo / "vllm/model_executor/models/registry.py").read_text()
    m = re.search(
        r'"Qwen4MoeForConditionalGeneration": \(\s*"vllm\.models\.qwen4_exp",\s*'
        r'"Qwen4ExpForConditionalGeneration",\s*\)',
        src,
    )
    assert m, "registry.py: Qwen4MoeForConditionalGeneration entry missing"
    print("[1] registry.py: Qwen4MoeForConditionalGeneration -> "
          "vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration  OK")


def check_models_config_map(repo: Path) -> None:
    src = (repo / "vllm/model_executor/models/config.py").read_text()
    m = re.search(
        r'"Qwen4MoeForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig',
        src,
    )
    assert m, "models/config.py: MODELS_CONFIG_MAP entry missing"
    print("[2] models/config.py: MODELS_CONFIG_MAP["
          "Qwen4MoeForConditionalGeneration] = "
          "Qwen4ExpForConditionalGenerationConfig  OK")


def extract_adapter(repo: Path) -> ast.If:
    """Pull the `elif model_type == "qwen4_moe":` branch verbatim out of
    vllm/transformers_utils/config.py via AST, so the test exercises the
    shipped code, not a copy. Returns the branch as a standalone If node."""
    src = (repo / "vllm/transformers_utils/config.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "model_type"
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "qwen4_moe"
        ):
            # Re-anchor the branch as a top-level `if True:` so it can be
            # unparsed/exec'd standalone, keeping the body verbatim.
            return ast.If(
                test=ast.Constant(value=True),
                body=node.body,
                orelse=[],
                lineno=getattr(node, "lineno", 0),
                col_offset=0,
                end_lineno=getattr(node, "end_lineno", 0),
                end_col_offset=0,
            )
    raise AssertionError(
        "transformers_utils/config.py: qwen4_moe adapter branch missing"
    )


def check_adapter_runs(adapter: ast.If, config_path: Path) -> None:
    from transformers import Qwen4ExpConfig  # noqa: F401  (must be importable)

    config_dict = json.loads(config_path.read_text())
    model_type = config_dict["model_type"]
    assert model_type == "qwen4_moe", f"unexpected model_type {model_type}"

    # Execute ONLY the adapter branch body against the real config.
    ns = {
        "config_dict": config_dict,
        "model_type": model_type,
        "model": str(config_path),
        "kwargs": {},
    }
    # Re-anchor via unparse of a synthetic module so the executed code has no
    # stale line references back into the shipped file.
    wrapper = ast.Module(
        body=[ast.If(test=ast.Constant(value=True), body=adapter.body, orelse=[])],
        type_ignores=[],
    )
    code = compile(ast.fix_missing_locations(wrapper), "<adapter>", "exec")
    exec(code, ns)  # noqa: S102

    config = ns["config"]
    assert isinstance(config, Qwen4ExpConfig), type(config)
    assert config.model_type == "qwen4_exp"
    assert config.text_config.model_type == "qwen4_exp_text"
    assert config.vision_config.model_type == "qwen4_exp_vision"
    # Fields the Qwen4ExpForConditionalGenerationConfig validator (and the
    # AMD model code) consume must survive the conversion.
    tc = config.text_config
    for attr in ("hidden_size", "num_hidden_layers", "hc_count", "vocab_size"):
        assert getattr(tc, attr) is not None, f"text_config lost {attr}"
    print(f"[3] adapter: real Qwen4-35B-A3B config.json -> Qwen4ExpConfig "
          f"(model_type={config.model_type}, "
          f"text.model_type={tc.model_type}, "
          f"vision.model_type={config.vision_config.model_type}, "
          f"hidden_size={tc.hidden_size}, num_hidden_layers={tc.num_hidden_layers}, "
          f"hc_count={tc.hc_count})  OK")


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    config_path = Path(sys.argv[2]).resolve()
    check_registry(repo)
    check_models_config_map(repo)
    adapter = extract_adapter(repo)
    check_adapter_runs(adapter, config_path)
    print("REACHABILITY: PASS — Qwen4MoeForConditionalGeneration resolves to a "
          "registered class and its config parses into Qwen4ExpConfig.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())