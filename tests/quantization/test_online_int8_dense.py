# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The INT8 dense requant of DeepSeek-V4.1, on real shapes, without a GPU.

Two things are checked here, and they are different:

* the **numerics of the scheme** -- per-output-channel INT8 weights times a
  dynamic per-token INT8 activation, against a bf16 reference, on the five
  dense GEMMs the decode profile measures. This is what decides whether the
  requant is usable, and it needs no kernel;
* the **weight layout** `wo_a` is consumed in. The int8 scaled_mm kernels keep
  the weight transposed as `[K, N]` over a row-major `[N, K]` storage, and
  `wo_a` is a grouped projection, so reading it back has an axis trap: a `.view`
  on the parameter raises on the strides, and a `.reshape` *succeeds* with the
  group and rank axes swapped. `test_wo_a_axes_are_not_permuted` and
  `test_the_permuting_route_really_permutes` are the pair that pins this.

The module under test is loaded from its file, so this runs on a CPU-only
checkout with no vLLM installation (the ops package resolves the GPU platform on
import). What it does NOT prove: anything about codegen or speed -- the
interpreted kernel test covers the kernel body.
"""

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import regex as re
import torch

_MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "vllm/v1/attention/ops/dsv41_int8_wo_a_bmm.py"
)

# (name, N, K) per TP rank, as the decode profile measures them at TP=4 / DP=2.
_DENSE_SHAPES = [
    ("wo_b", 5120, 2048),
    ("wq_b", 8192, 1280),
    ("shared_up", 1152, 5120),
    ("shared_down", 5120, 576),
]
_WO_A = ("wo_a", 2, 1024, 4096)  # n_groups, o_lora_rank, K
_BATCHES = (1, 8)


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("_int8_wo_a_bmm", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


module = _load_module()


def _int8_ptpc_reference(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-channel INT8 weight + per-token dynamic INT8 activation, dequantized.

    The same arithmetic `Int8PtpcOnlineLinearMethod` sets up and the Triton
    scaled_mm kernel performs, spelled out in fp32 so the kernel is not needed.
    """
    w_scale = weight.abs().amax(dim=1, keepdim=True).float() / 127.0
    w_scale = w_scale.clamp_min(1e-8)
    w_q = (weight.float() / w_scale).round().clamp_(-127.0, 127.0)
    x_scale = x.abs().amax(dim=1, keepdim=True).float() / 127.0
    x_scale = x_scale.clamp_min(1e-8)
    x_q = (x.float() / x_scale).round().clamp_(-127.0, 127.0)
    acc = x_q @ w_q.T
    return (acc * x_scale * w_scale.T).to(torch.bfloat16)


@pytest.mark.parametrize("batch", _BATCHES)
def test_int8_ptpc_scheme_error_on_real_shapes(batch: int) -> None:
    """Max deviation of the INT8 scheme from bf16, per GEMM, at M = 1 and 8.

    The weight is quantized once per output channel, so the error floor is the
    int8 rounding of each weight element (2**-8 relative) spread over the dot
    product; the activation quantization adds a comparable term. A ceiling is
    asserted rather than a value, because the point is whether the scheme is
    usable, not what one seed draws.
    """
    gen = torch.Generator().manual_seed(1234 + batch)
    report: list[str] = []
    for name, n, k in _DENSE_SHAPES:
        weight = (torch.randn(n, k, generator=gen, dtype=torch.float32) * 0.02).to(
            torch.bfloat16
        )
        x = torch.randn(batch, k, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        _check(name, weight, x, report)
    n_groups, rank, k = _WO_A[1], _WO_A[2], _WO_A[3]
    weight = (torch.randn(n_groups * rank, k, generator=gen) * 0.02).to(torch.bfloat16)
    x = torch.randn(batch, n_groups * k, generator=gen).to(torch.bfloat16)
    _check("wo_a", weight, x, report, n_groups=n_groups)
    print("\n".join(report))


def _check(
    name: str,
    weight: torch.Tensor,
    x: torch.Tensor,
    report: list,
    n_groups: int = 1,
) -> None:
    if n_groups == 1:
        reference = (x.float() @ weight.float().T).to(torch.bfloat16)
        quantized = _int8_ptpc_reference(weight, x)
    else:
        # wo_a is block-diagonal: group g's R output rows read group g's K input
        # columns. Built group by group, exactly as the kernel tiles it.
        rank, group_dim = weight.shape[0] // n_groups, weight.shape[1]
        reference = torch.empty(x.shape[0], weight.shape[0], dtype=torch.bfloat16)
        quantized = torch.empty_like(reference)
        for g in range(n_groups):
            rows = slice(g * rank, (g + 1) * rank)
            cols = slice(g * group_dim, (g + 1) * group_dim)
            x_g = x[:, cols].contiguous()
            reference[:, rows] = (x_g.float() @ weight[rows].float().T).to(
                torch.bfloat16
            )
            quantized[:, rows] = _int8_ptpc_reference(weight[rows], x_g)
    ref, got = reference.float(), quantized.float()
    diff = (got - ref).abs()
    # Aggregate relative error over the whole matrix: an output that lands near
    # zero divides by almost nothing and says nothing.
    rel_fro = (diff.norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(
        ref.flatten(), got.flatten(), dim=0
    ).item()
    # Per element, over outputs that are at least 10 % of the largest: below that
    # an output is a near-cancellation (a 0.4 % absolute error of the largest
    # output is already tens of percent relative at 1 % of it).
    significant = ref.abs() >= 0.1 * ref.abs().max()
    rel_elementwise = (diff[significant] / ref[significant].abs()).max().item()
    report.append(
        f"{name:12s} M={x.shape[0]:2d} N={weight.shape[0]:5d} K={weight.shape[1]:5d} "
        f"max_abs={diff.max().item():.3e} rel_fro={rel_fro:.3%} cos={cos:.7f} "
        f"max_rel_top_decile={rel_elementwise:.2%}"
    )
    # Both operands are quantized to 8 bits, so a fraction of a percent of the
    # matrix norm is the scheme's own floor. These are the ceilings that still
    # leave the layer's contribution to the model coherence intact, and they are
    # deliberately loose: the measured values are reported alongside.
    assert rel_fro < 0.02, f"{name}: relative error {rel_fro:.3%} exceeds 2 %"
    assert cos > 0.999, f"{name}: cosine similarity {cos:.6f} below 0.999"


def test_wo_a_axes_are_not_permuted() -> None:
    """The row-major view recovers each group's rows exactly, and copies nothing.

    The weight is built so that a group swap is visible: group 1's rows are a
    hundred times smaller than group 0's.
    """
    n_groups, rank, k = _WO_A[1], _WO_A[2], _WO_A[3]
    gen = torch.Generator().manual_seed(7)
    truth = torch.randint(-120, 121, (n_groups * rank, k), generator=gen).to(torch.int8)
    for g in range(n_groups):
        truth[g * rank : (g + 1) * rank] = truth[g * rank : (g + 1) * rank] // (100**g)
    scale = (truth.abs().amax(dim=1).float() / 127.0).clamp_min(1e-8).view(-1, 1)
    parameter = truth.t()  # what the scaled_mm kernels leave on the layer
    assert parameter.shape == (k, n_groups * rank)
    assert not parameter.is_contiguous()

    row_major, scale1d = module.wo_a_int8_row_major(parameter, scale, n_groups, rank, k)
    assert row_major.shape == (n_groups * rank, k)
    assert row_major.is_contiguous()
    # Zero copy: same storage, same base pointer.
    assert row_major.data_ptr() == truth.data_ptr()
    assert torch.equal(row_major, truth), "the row-major view reordered the data"
    assert torch.equal(scale1d, scale.view(-1))

    grouped = row_major.view(n_groups, rank, k)
    for g in range(n_groups):
        assert torch.equal(grouped[g], truth[g * rank : (g + 1) * rank]), (
            f"group {g} does not match the weight's own rows"
        )
    # Negative control: swapping the groups must break the equality, otherwise
    # the assertion above cannot see an axis swap.
    assert not torch.equal(
        torch.cat([grouped[1], grouped[0]]), torch.cat([truth[:rank], truth[rank:]])
    )


def test_the_permuting_route_really_permutes() -> None:
    """Record why `.view` and `.reshape` on the parameter are both wrong.

    `.view` fails on the strides; `.reshape` succeeds by copying in `[K, N]`
    order, so the group axis ends up spanning K. This is the trap the brief
    warned about, and it is asserted here so that a later "simplification" that
    drops the transpose fails a test instead of producing a quietly wrong wo_a.
    """
    n_groups, rank, k = _WO_A[1], _WO_A[2], _WO_A[3]
    gen = torch.Generator().manual_seed(11)
    truth = torch.randint(-120, 121, (n_groups * rank, k), generator=gen).to(torch.int8)
    parameter = truth.t()

    with pytest.raises(RuntimeError):
        parameter.view(n_groups, rank, k)

    reshaped = parameter.reshape(n_groups, rank, k)
    assert reshaped.shape == (n_groups, rank, k)
    assert not torch.equal(reshaped[0], truth[:rank]), (
        "the reshape route happened to agree with the weight: this test no "
        "longer demonstrates the permutation trap"
    )


def test_the_layout_helper_refuses_a_non_int8_weight() -> None:
    """The int8 discriminator is the dtype, not `element_size() == 1`.

    The FP8 path in `_get_cached_wo_a_bf16` keys on a one-byte element size,
    which int8 also satisfies; routing an int8 weight there would apply a
    per-channel scale as if it were a 32x32 block scale -- wrong, and silent.
    So the helper refuses anything that is not int8.
    """
    n_groups, rank, k = _WO_A[1], _WO_A[2], _WO_A[3]
    fp8 = torch.zeros(n_groups * rank, k, dtype=torch.float8_e4m3fn)
    assert fp8.element_size() == 1
    scale = torch.ones(n_groups * rank, 1)
    with pytest.raises(ValueError, match="int8"):
        module.wo_a_int8_row_major(fp8.t(), scale, n_groups, rank, k)


def test_the_layout_helper_refuses_the_untransposed_parameter() -> None:
    """Shape first: passing the [N, K] parameter double-transposes, loudly."""
    n_groups, rank, k = _WO_A[1], _WO_A[2], _WO_A[3]
    already_row_major = torch.zeros(n_groups * rank, k, dtype=torch.int8)
    with pytest.raises(ValueError, match="scaled_mm layout"):
        module.wo_a_int8_row_major(
            already_row_major, torch.ones(n_groups * rank, 1), n_groups, rank, k
        )


_QUANT_CONFIG = (
    Path(__file__).resolve().parents[2] / "vllm/models/deepseek_v41/quant_config.py"
)

# Every entry of the shipped table, spelled out: a kind silently dropped from it
# would take its layer back to the emulation with nothing to notice.
_ALL_KINDS = {
    "wo_a",
    "wo_b",
    "wq_b",
    "fused_wqa_wkv",
    "indexer_wq_b",
    "shared_up",
    "shared_down",
}


def _dense_int8_patterns() -> dict[str, str]:
    """The selection table, read from the source as a literal.

    Importing the module would pull the whole vLLM package (and its compiled
    extensions), which a CPU-only checkout does not have; the table is a plain
    dict literal, so reading it with `ast` tests exactly what ships.
    """
    tree = ast.parse(_QUANT_CONFIG.read_text())
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_DENSE_INT8_PATTERNS"
        ):
            assert node.value is not None
            patterns = ast.literal_eval(node.value)
            assert isinstance(patterns, dict)
            return patterns
    raise AssertionError("_DENSE_INT8_PATTERNS not found in quant_config.py")


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        # The layer names the model builds: `<prefix>.self_attn.<linear>` from
        # attention.py, `<prefix>.ffn.shared_experts.<linear>` from the MLP.
        ("model.layers.0.self_attn.wo_a", "wo_a"),
        ("model.layers.0.self_attn.wo_b", "wo_b"),
        ("model.layers.0.self_attn.wq_b", "wq_b"),
        # The fused q-lora/KV projection and the indexer's own `wq_b`: the last
        # two MXFP8 compute sites, both 2-D `LinearBase` weights consumed by
        # `LinearBase.apply`, so both are plain table entries.
        ("model.layers.0.self_attn.fused_wqa_wkv", "fused_wqa_wkv"),
        ("model.layers.0.self_attn.indexer.wq_b", "indexer_wq_b"),
        ("model.layers.7.ffn.shared_experts.gate_up_proj", "shared_up"),
        ("model.layers.7.ffn.shared_experts.down_proj", "shared_down"),
        # Out of scope: the Engram keeps the checkpoint path by decision, and its
        # activation is MXFP8 too, so it would need the gather changed rather
        # than a pattern. This case is the guard-rail that keeps it out.
        ("model.layers.1.engram.wkv", None),
        ("model.layers.1.engram.embed", None),
        ("model.layers.0.self_attn.indexer.weights_proj", None),
        ("model.layers.0.self_attn.q_norm", None),
        ("model.layers.0.ffn.experts", None),
        ("model.layers.0.ffn.gate", None),
        ("model.layers.0.self_attn.wo_a_kv_only", None),
    ],
)
def test_the_selection_covers_exactly_the_dense_linears(
    prefix: str, expected: str | None
) -> None:
    """The table must pick the MXFP8 GEMMs and nothing else."""
    patterns = _dense_int8_patterns()
    hits = [kind for kind, pattern in patterns.items() if re.search(pattern, prefix)]
    assert (hits[0] if hits else None) == expected, f"{prefix} -> {hits}"
    assert len(hits) <= 1, f"{prefix} matched several targets: {hits}"


def test_the_selection_table_names_every_profile_gemm() -> None:
    """Seven entries: the five denses, plus the last two MXFP8 compute sites."""
    assert sorted(_dense_int8_patterns()) == sorted(_ALL_KINDS)


def _shipped_selection_functions():
    """The switch's own functions, executed without importing vLLM.

    `requested_dense_int8_kinds` reads `envs.VLLM_DSV41_INT8_DENSE`, and
    `dense_int8_selected` combines it with the pattern table. Both are plain
    functions over module-level constants, so their shipped source is exec'd
    against a stub `envs` and the real literal table: the switch is then tested
    as code, not as a string that happens to be present.
    """
    import functools
    from types import SimpleNamespace

    import regex as re

    source = _QUANT_CONFIG.read_text()
    tree = ast.parse(source)
    wanted = {"dense_int8_kind", "dense_int8_selected", "requested_dense_int8_kinds"}
    bodies: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            segment = ast.get_source_segment(source, node)
            assert segment is not None
            bodies[node.name] = segment
    assert set(bodies) == wanted, (
        f"missing from quant_config.py: {set(wanted) - set(bodies)}"
    )
    # The constants are plain literals (`frozenset((...))` included), so the
    # assignment is exec'd as written rather than re-derived by hand.
    constants: dict[str, object] = {}
    for node in tree.body:
        target: ast.expr | None = None
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        if isinstance(target, ast.Name) and target.id.startswith("_DENSE_INT8"):
            scratch: dict[str, object] = {}
            exec(ast.unparse(node), scratch)  # noqa: S102 - a shipped literal
            constants[target.id] = scratch[target.id]
    assert set(constants) == {
        "_DENSE_INT8_PATTERNS",
        "_DENSE_INT8_OFF",
        "_DENSE_INT8_ALL",
    }, sorted(constants)

    def build(env_value: str):
        namespace = {
            "functools": functools,
            "re": re,
            "envs": SimpleNamespace(VLLM_DSV41_INT8_DENSE=env_value),
            **constants,
        }
        # In definition order: dense_int8_selected calls the other two.
        for name in (
            "dense_int8_kind",
            "requested_dense_int8_kinds",
            "dense_int8_selected",
        ):
            exec(bodies[name], namespace)  # noqa: S102 - the shipped source, on purpose
        return namespace

    return build


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        # Empty is the compiled default: the service runs INT8 with no variable
        # set. `none` is the opt-out, and the only way back to the emulation.
        ("", _ALL_KINDS),
        ("all", _ALL_KINDS),
        ("1", _ALL_KINDS),
        ("0", set()),
        ("off", set()),
        ("none", set()),
        ("false", set()),
        ("wo_a", {"wo_a"}),
        ("wo_a,shared_up", {"wo_a", "shared_up"}),
        ("fused_wqa_wkv,indexer_wq_b", {"fused_wqa_wkv", "indexer_wq_b"}),
        (" WO_B , shared_down ", {"wo_b", "shared_down"}),
    ],
)
def test_the_switch_parses(env_value: str, expected: set[str]) -> None:
    module = _shipped_selection_functions()(env_value)
    assert module["requested_dense_int8_kinds"]() == frozenset(expected)


def test_int8_is_selected_with_no_variable_set_at_all() -> None:
    """The default must be compiled, not injected by the environment reader.

    Two halves, and both are load-bearing. First, the environment layer must
    keep handing over an *empty* string when the variable is unset -- defaulting
    it to `all` there would make the served path depend on a value the chart
    happens to set, and an image that omits it would quietly run the emulation
    again. Second, the empty string must select every pattern.
    """
    envs_source = (Path(__file__).resolve().parents[2] / "vllm/envs.py").read_text()
    assert 'os.getenv("VLLM_DSV41_INT8_DENSE", "")' in envs_source, (
        "the INT8 default moved into the environment reader: the served path is "
        "no longer decided by the code"
    )

    module = _shipped_selection_functions()("")
    assert module["requested_dense_int8_kinds"]() == frozenset(_ALL_KINDS)
    for prefix, kind in [
        ("model.layers.0.self_attn.wo_a", "wo_a"),
        ("model.layers.0.self_attn.wo_b", "wo_b"),
        ("model.layers.0.self_attn.wq_b", "wq_b"),
        ("model.layers.0.self_attn.fused_wqa_wkv", "fused_wqa_wkv"),
        ("model.layers.0.self_attn.indexer.wq_b", "indexer_wq_b"),
        ("model.layers.7.ffn.shared_experts.gate_up_proj", "shared_up"),
        ("model.layers.7.ffn.shared_experts.down_proj", "shared_down"),
    ]:
        assert module["dense_int8_selected"](prefix), (
            f"{kind} is not requantized when no variable is set"
        )
    # The Engram is out of the ray by decision, default or not.
    assert not module["dense_int8_selected"]("model.layers.1.engram.wkv")

    # And `none` still turns every one of them off.
    opted_out = _shipped_selection_functions()("none")
    assert opted_out["requested_dense_int8_kinds"]() == frozenset()
    assert not any(
        opted_out["dense_int8_selected"](prefix)
        for prefix in [
            "model.layers.0.self_attn.wo_a",
            "model.layers.0.self_attn.wo_b",
            "model.layers.0.self_attn.wq_b",
            "model.layers.0.self_attn.fused_wqa_wkv",
            "model.layers.0.self_attn.indexer.wq_b",
            "model.layers.7.ffn.shared_experts.gate_up_proj",
            "model.layers.7.ffn.shared_experts.down_proj",
        ]
    )


@pytest.mark.parametrize("env_value", ["wo_a,bogus", "all,wo_a", "1,wo_b", "wq"])
def test_the_switch_refuses_what_it_does_not_understand(env_value: str) -> None:
    """A typo must fail, not fall back to the checkpoint path in silence."""
    module = _shipped_selection_functions()(env_value)
    with pytest.raises(ValueError):
        module["requested_dense_int8_kinds"]()


def test_the_dispatch_consults_the_switch() -> None:
    """The gate is the KEY, not the pattern alone.

    With the switch off every one of the five must be left on the checkpoint
    path; with it on, exactly the named subset is selected. This is the assertion
    that would have caught a dispatch keyed on the pattern only -- a switch that
    looks wired and does nothing.
    """
    for env_value, selected in [
        ("", _ALL_KINDS),
        ("none", set()),
        ("all", _ALL_KINDS),
        ("wq_b", {"wq_b"}),
    ]:
        module = _shipped_selection_functions()(env_value)
        picked = {
            kind
            for prefix, kind in [
                ("model.layers.0.self_attn.wo_a", "wo_a"),
                ("model.layers.0.self_attn.wo_b", "wo_b"),
                ("model.layers.0.self_attn.wq_b", "wq_b"),
                ("model.layers.0.self_attn.fused_wqa_wkv", "fused_wqa_wkv"),
                ("model.layers.0.self_attn.indexer.wq_b", "indexer_wq_b"),
                ("model.layers.7.ffn.shared_experts.gate_up_proj", "shared_up"),
                ("model.layers.7.ffn.shared_experts.down_proj", "shared_down"),
            ]
            if module["dense_int8_selected"](prefix)
        }
        assert picked == selected, f"VLLM_DSV41_INT8_DENSE={env_value!r} -> {picked}"


def test_the_quant_config_dispatches_through_the_switch() -> None:
    """`get_quant_method` must call the predicate, never the bare pattern match."""
    source = _QUANT_CONFIG.read_text()
    assert "if dense_int8_selected(prefix):" in source, (
        "the INT8 dispatch no longer consults the A/B switch"
    )
    assert "if dense_int8_kind(prefix) is not None:" not in source, (
        "the INT8 dispatch is keyed on the pattern alone: the switch is inert"
    )


def test_the_requant_log_line_passes_a_hashable_argument() -> None:
    """`info_once` is lru_cache'd: a list there kills the engine at construction.

    `_print_info_once` (`vllm/logger.py`) is `@lru_cache`, so every positional
    argument is hashed. Printing the selected kinds with `sorted(...)` hands it a
    list and raises `TypeError: unhashable type: 'list'` -- on the FIRST call,
    which happens while the model is being built, so no weight is ever loaded.
    This shipped once (`justai105`) and cost a window; the `tuple(...)` form is
    the fix.
    """
    unhashable = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
    returns_unhashable = {"sorted", "list", "set", "dict", "map", "filter"}

    def is_unhashable(node: ast.expr) -> bool:
        if isinstance(node, unhashable):
            return True
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in returns_unhashable
        )

    offenders = []
    for node in ast.walk(ast.parse(_QUANT_CONFIG.read_text())):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else None
        if name not in ("info_once", "warning_once", "debug_once"):
            continue
        offenders += [
            f"line {node.lineno}: {name}({ast.unparse(arg)})"
            for arg in node.args
            if is_unhashable(arg)
        ]
    assert not offenders, (
        "an unhashable argument reaches an lru_cache'd *_once logger: "
        + "; ".join(offenders)
    )
