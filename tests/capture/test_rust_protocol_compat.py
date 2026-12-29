# SPDX-License-Identifier: Apache-2.0
"""Python <-> Rust EngineCoreRequest wire-field compatibility gate.

Fails if Rust's tuple struct, the python_compat mirror, or the Python
EngineCoreRequest fields drift in count or order (the class of bug that made
the Rust frontend send abort_immediately into Python's capture field).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import msgspec

from vllm.v1.engine import EngineCoreRequest

ROOT = Path(__file__).resolve().parents[2]


def _python_fields() -> list[str]:
    return list(EngineCoreRequest.__struct_fields__)


def _rust_fields() -> list[str]:
    text = (ROOT / "rust/src/engine-core-client/src/protocol/request.rs").read_text(
        encoding="utf-8"
    )
    match = re.search(
        r"pub struct EngineCoreRequest \{(?P<body>.*?)\n\}", text, re.S
    )
    assert match is not None, "Rust EngineCoreRequest struct not found"
    fields: list[str] = []
    for line in match.group("body").splitlines():
        field = re.match(r"\s*pub\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", line)
        if field:
            fields.append(field.group(1))
    return fields


def _mirror_fields() -> list[str]:
    path = (
        ROOT
        / "rust/src/engine-core-client/src/tests/python_compat.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EngineCoreRequest":
            return [
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
            ]
    raise AssertionError("EngineCoreRequest mirror not found in python_compat.py")


def test_engine_core_request_field_order_matches_rust_and_mirror() -> None:
    py_fields = _python_fields()
    rust_fields = _rust_fields()
    mirror_fields = _mirror_fields()
    assert rust_fields == py_fields, (
        "Rust EngineCoreRequest fields drifted from Python "
        f"__struct_fields__:\nrust={rust_fields}\npython={py_fields}"
    )
    assert mirror_fields == py_fields, (
        "python_compat.py EngineCoreRequest mirror drifted from Python "
        f"__struct_fields__:\nmirror={mirror_fields}\npython={py_fields}"
    )
    assert len(py_fields) == 24
    assert py_fields[18:24] == [
        "reasoning_parser_kwargs",
        "capture_chat_template_kwargs",
        "abort_immediately",
        "session_id",
        "kv_hints",
        "block_hashes",
    ]


def test_engine_core_request_python_tuple_roundtrip_has_capture_at_19() -> None:
    req = EngineCoreRequest(
        request_id="req-rt",
        prompt_token_ids=None,
        mm_features=None,
        sampling_params=None,
        pooling_params=None,
        arrival_time=42.5,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        reasoning_parser_kwargs=None,
        capture_chat_template_kwargs={"enable_thinking": False},
        abort_immediately=False,
        session_id="session-1",
    )
    raw = msgspec.msgpack.encode(req)
    wire = msgspec.msgpack.decode(raw)
    assert isinstance(wire, list) and len(wire) == 24
    assert wire[18] is None
    assert wire[19] == {"enable_thinking": False}
    assert wire[20] is False
    assert wire[21] == "session-1"
    assert wire[22] is None
    assert wire[23] is None
    decoded = msgspec.msgpack.decode(raw, type=EngineCoreRequest)
    assert decoded.capture_chat_template_kwargs == {"enable_thinking": False}
    assert decoded.abort_immediately is False
    assert decoded.session_id == "session-1"


def test_no_other_modified_wire_struct_in_rust() -> None:
    # Request/NewRequestData/SchedulerOutput are Python-internal: the Rust
    # frontend only speaks EngineCoreRequest to the engine core.
    matches = []
    for path in (ROOT / "rust/src").rglob("*.rs"):
        text = path.read_text(encoding="utf-8")
        if "struct NewRequestData" in text or "struct SchedulerOutput" in text:
            matches.append(str(path.relative_to(ROOT)))
    assert matches == []
