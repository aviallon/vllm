# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE finalize as a single collective: combine, all-reduce, residual, RMSNorm.

TRT-LLM's ``MOE_FINALIZE_ALLREDUCE_RESIDUAL_RMS_NORM``, as a collective op rather
than a post-hoc fusion. The layer hands over two *per-rank partial sums* — the
routed-expert output and the shared-expert output — and gets back the normed
hidden states plus the residual stream for the next layer:

    partial = routed + shared              # local add, so ONE collective
    total   = sum over TP ranks (partial)  # the only cross-rank exchange
    residual_out = residual + total
    normed  = rms_norm(residual_out, weight, eps)

Two ``RowParallelLinear`` layers (``wo_b`` and ``shared_down``) each all-reduce
today; adding their partials locally and reducing once removes 40 launches per
step, measured at 14.4 us each on this build, so ~0.58 ms/step. The transport is
peer XGMI, not NCCL: the payload is 80 KiB/rank and the measured 60 us (c1) to
85 us (c8) per call is 96% handshake latency, not bandwidth.

Two gfx90a facts shape this file, both measured:

* ``HSA_ENABLE_IPC_MODE_LEGACY=0`` is mandatory. The image sets it to 1, and on
  ROCm 10 / gfx90a ``hipIpcGetMemHandle`` then fails with ``invalid argument``,
  so peer access cannot be established at all.
* fp32 atomics on fine-grained memory are a *silent* no-op on MI200. Flags are
  therefore int32 and live in coarse-grained device memory (an ordinary
  allocation, which is coarse-grained on ROCm).

The cross-rank handshake is symmetric buffers plus an int32 epoch flag; there is
no grid barrier and no persistent grid, so nothing here can deadlock on
residency. A rank's flag is set by the last CTA of the partial-store kernel
(release/system), and every CTA of the finalize kernel waits for all peers'
flags before reading their slots.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

__all__ = [
    "PeerAllReduceWorkspace",
    "combine_partials",
    "moe_finalize_ar",
    "peer_transport_env_error",
    "register_moe_finalize_ar",
    "residual_rms_norm",
]

_HSA_IPC_LEGACY_ENV = "HSA_ENABLE_IPC_MODE_LEGACY"

# A spin longer than this means a peer is not going to arrive: raise instead of
# wedging the GPU forever (a persistent kernel that waits never comes back).
_MAX_SPIN_ITERS = 1 << 26


# ---------------------------------------------------------------------------
# Environment guard
# ---------------------------------------------------------------------------


def peer_transport_env_error(env: Mapping[str, str] | None = None) -> str | None:
    """Return why peer IPC cannot work here, or None if it can.

    ``HSA_ENABLE_IPC_MODE_LEGACY=1`` (the value our serving image sets) makes
    ``hipIpcGetMemHandle`` fail with ``invalid argument`` on ROCm 10 / gfx90a.
    An unset variable is fine: the HSA default is the non-legacy mode.
    """
    if env is None:
        env = os.environ
    legacy = env.get(_HSA_IPC_LEGACY_ENV)
    if legacy is None:
        return None
    if legacy.strip() in ("", "0"):
        return None
    return (
        f"{_HSA_IPC_LEGACY_ENV}={legacy!r} disables peer IPC on gfx90a: "
        "hipIpcGetMemHandle fails with 'invalid argument' on ROCm 10. "
        f"Launch with {_HSA_IPC_LEGACY_ENV}=0."
    )


def _assert_peer_transport_env() -> None:
    error = peer_transport_env_error()
    if error is not None:
        raise RuntimeError(error)


# ---------------------------------------------------------------------------
# Arithmetic (the reference the kernels must match)
# ---------------------------------------------------------------------------


def combine_partials(routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """Add the two per-rank partial sums in fp32.

    This is what turns two collective calls into one: both partials are only
    ever summed over ranks, and addition is associative, so reducing their sum
    once gives the same value as reducing each and adding the results.
    """
    if routed.shape != shared.shape:
        raise ValueError(
            f"routed and shared partials differ in shape: "
            f"{tuple(routed.shape)} vs {tuple(shared.shape)}"
        )
    return routed.to(torch.float32) + shared.to(torch.float32)


def residual_rms_norm(
    residual: torch.Tensor,
    total: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual add then RMSNorm, in one pass over ``total``.

    Returns ``(normed, residual_out)``, both in ``residual.dtype``. The variance
    is accumulated in fp32 and the scale applied in fp32, which is what the
    RMSNorm kernel it replaces does; only the stores are narrowed.
    """
    dtype = residual.dtype
    sum_fp32 = residual.to(torch.float32) + total.to(torch.float32)
    var = sum_fp32.pow(2).mean(dim=-1, keepdim=True)
    scale = torch.rsqrt(var + eps)
    normed = (sum_fp32 * scale * weight.to(torch.float32)).to(dtype)
    return normed, sum_fp32.to(dtype)


# ---------------------------------------------------------------------------
# Symmetric peer workspace
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Layout:
    """Byte offsets inside one rank's IPC allocation.

    ``inbox[r]`` is *this* rank's arrival mailbox for rank ``r``: rank ``r``
    writes it, this rank polls it. Polling a line we own is the whole point — a
    GLC=1 load "intentionally misses the GPU L1 and reads from L2" (MI200 ISA
    §9.1.10), and L2 is the home of our own line, so a peer's remote store over
    XGMI is in it. Polling a *peer's* line, which is what the first version did,
    rereads *our* L2 for a line whose home is the peer's — which the ISA
    guarantees nowhere, and which measured as one call in three giving up on a
    flag that already held the right epoch.

    ``partial[2]`` is the double buffer: call ``e`` uses ``e & 1``, so a peer's
    call ``e+1`` cannot be overwriting the slot we are reading.
    """

    inbox: int
    counter: int
    partial: int
    total: int
    size: int

    @classmethod
    def build(cls, max_tokens: int, hidden: int, tp_size: int) -> _Layout:
        slot = max_tokens * hidden * 4  # fp32
        inbox = 0
        counter = tp_size * 4
        partial = 16 * ((counter + 4 + 15) // 16)  # 16 B aligned for the fp32 view
        total = partial + 2 * slot
        return cls(
            inbox=inbox,
            counter=counter,
            partial=partial,
            total=total,
            size=total + slot,
        )


def _ipc_share(storage: torch.UntypedStorage):
    """Share one device allocation and return the IPC handle tuple.

    torch's own CUDA IPC path: on ROCm it lowers to ``hipIpcGetMemHandle``.
    """
    return storage._share_cuda_()


def _ipc_open(handle: tuple, nbytes: int, device: torch.device) -> torch.Tensor:
    """Open a peer's allocation.

    The tensor must be placed on **the storage's** device, not on ``device``:
    torch attributes an opened IPC storage to the peer's device, and a bare
    ``torch.empty(..., device=<local>)`` then fails with ``Attempted to set the
    storage of a tensor on device "cuda:0" to a storage on different device
    "cuda:1"``. Only ``data_ptr()`` is ever used, so the peer device is harmless.
    """
    storage = torch.UntypedStorage._new_shared_cuda(*handle)
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
        storage, 0, (nbytes,)
    )


class PeerAllReduceWorkspace:
    """One symmetric buffer per TP rank, reachable through peer pointers.

    Each rank owns an allocation laid out as ``[_Layout]``; every rank opens the
    others' allocations through IPC handles, so rank ``r``'s slot is readable by
    everyone without any transport op. The exchange is a one-off at startup; the
    hot path is a flag and a load.

    ``epoch`` is the call counter: it is bumped on the host before every launch
    and compared with ``==`` inside the kernel. Starting from 1 and skipping 0
    keeps a freshly zeroed buffer from ever matching.

    The handshake is a **push**, not a poll: when rank ``r`` has finished writing
    its slot it writes ``epoch`` into *every* peer's ``inbox[r]``, so each rank
    waits on a line it owns. The double buffer alternates on the epoch's parity,
    and the wait is on ``==``, which together bound the drift to one call: a
    peer's call ``e+2`` would rewrite the parity ``e`` buffer, but it can only
    get there after passing its own wait at ``e+1``, which needs our publish at
    ``e+1`` — which happens after we have read slot ``e``.
    """

    def __init__(
        self,
        *,
        tp_rank: int,
        tp_size: int,
        max_tokens: int,
        hidden: int,
        device: torch.device,
        process_group=None,
    ) -> None:
        if tp_size < 2:
            raise ValueError("PeerAllReduceWorkspace needs at least 2 ranks")
        _assert_peer_transport_env()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.max_tokens = max_tokens
        self.hidden = hidden
        self.device = device
        self.layout = _Layout.build(max_tokens, hidden, tp_size)
        self._epoch = 0

        storage = torch.zeros(
            self.layout.size, dtype=torch.uint8, device=device
        ).untyped_storage()
        self._storage = storage
        self._own = torch.empty(0, dtype=torch.uint8, device=device).set_(
            storage, 0, (self.layout.size,)
        )

        handles: list[tuple | None] = [None] * tp_size
        torch.distributed.all_gather_object(
            handles,
            _ipc_share(storage),
            group=process_group,
        )
        self._peers: list[torch.Tensor] = []
        for rank in range(tp_size):
            if rank == tp_rank:
                self._peers.append(self._own)
                continue
            handle = handles[rank]
            assert handle is not None
            self._peers.append(_ipc_open(handle, self.layout.size, device))

        # Device-side arrays of raw pointers, so a kernel can index them by rank.
        # `slot_ptrs[r]` is rank r's double buffer (the kernel adds the parity);
        # `inbox_ptrs[r]` is rank r's mailbox, which *this* rank polls.
        self._slot_ptrs = torch.tensor(
            [t.data_ptr() + self.layout.partial for t in self._peers],
            dtype=torch.int64,
            device=device,
        )
        self._inbox_ptrs = torch.tensor(
            [t.data_ptr() + self.layout.inbox for t in self._peers],
            dtype=torch.int64,
            device=device,
        )
        # Set by the finalize kernel when a peer never published: the outputs
        # are zeros in that case, and this is how a smoke test sees it.
        self.poison = torch.zeros(1, dtype=torch.int32, device=device)

    @property
    def counter(self) -> torch.Tensor:
        """The arrive counter, as a tensor so Triton sees a pointer."""
        return self._int32_at(self._own, self.layout.counter)

    @property
    def own_inbox(self) -> torch.Tensor:
        """This rank's mailboxes — one int32 per rank, `inbox[r]` written by r.

        A tensor, and int32, so Triton sees `*i32`: the reader polls **this**
        buffer, never a peer's.
        """
        return self._own[self.layout.inbox : self.layout.inbox + 4 * self.tp_size].view(
            torch.int32
        )

    @property
    def own_partial(self) -> torch.Tensor:
        return self._view(self._own, self.layout.partial, dtype=torch.float32)

    @property
    def own_total(self) -> torch.Tensor:
        return self._view(self._own, self.layout.total, dtype=torch.float32)

    def slot_for(self, epoch: int) -> torch.Tensor:
        """This rank's double buffer for `epoch` — parity, so a peer's next call
        cannot be overwriting the slot we are reading."""
        offset = self.layout.partial + (epoch & 1) * self.max_tokens * self.hidden * 4
        return self._view(self._own, offset, dtype=torch.float32)

    def _int32_at(self, buf: torch.Tensor, offset: int) -> torch.Tensor:
        return buf[offset : offset + 4].view(torch.int32)

    def _view(self, buf: torch.Tensor, offset: int, dtype: torch.dtype) -> torch.Tensor:
        flat = buf[offset : offset + self.max_tokens * self.hidden * 4]
        return flat.view(dtype).view(self.max_tokens, self.hidden)

    @property
    def slot_ptrs(self) -> torch.Tensor:
        return self._slot_ptrs

    @property
    def inbox_ptrs(self) -> torch.Tensor:
        return self._inbox_ptrs

    def bump_epoch(self) -> int:
        self._epoch = self._epoch + 1 if self._epoch < (1 << 30) else 1
        return self._epoch

    @property
    def epoch(self) -> int:
        return self._epoch

    def close(self) -> None:
        peers = getattr(self, "_peers", None)
        if peers is None:
            return
        peers.clear()
        self._storage = None  # type: ignore[assignment]

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# The collective
# ---------------------------------------------------------------------------

_workspace_lock = threading.Lock()
_workspaces: dict[tuple, PeerAllReduceWorkspace] = {}


def get_peer_workspace(
    *,
    tp_rank: int,
    tp_size: int,
    max_tokens: int,
    hidden: int,
    device: torch.device,
    process_group=None,
) -> PeerAllReduceWorkspace:
    key = (tp_rank, tp_size, max_tokens, hidden, str(device))
    with _workspace_lock:
        workspace = _workspaces.get(key)
        if workspace is None:
            workspace = PeerAllReduceWorkspace(
                tp_rank=tp_rank,
                tp_size=tp_size,
                max_tokens=max_tokens,
                hidden=hidden,
                device=device,
                process_group=process_group,
            )
            _workspaces[key] = workspace
        return workspace


def moe_finalize_ar_impl(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    process_group=None,
    collective: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The whole node: one collective, residual add, RMSNorm.

    ``collective`` is the injection point the tests use to stand in for the TP
    group; production leaves it ``None`` and gets peer XGMI (or nothing at all
    when ``tp_size == 1``, where the reduce is a no-op).
    """
    partial = combine_partials(routed, shared)

    if collective is not None:
        # Reference path: the same single collective, with the reduce injected.
        return residual_rms_norm(residual, collective(partial), weight, eps)

    if tp_size > 1:
        return _peer_finalize(
            partial,
            residual,
            weight,
            eps,
            tp_rank=tp_rank,
            tp_size=tp_size,
            process_group=process_group,
        )

    return residual_rms_norm(residual, partial, weight, eps)


def _peer_finalize(
    partial: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tp_rank: int,
    tp_size: int,
    process_group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two kernels: publish the partial, then read peers and normalize.

    Splitting them is what removes the need for a grid barrier: the flag of a
    rank is only ever set by that rank's own kernel, so a CTA spinning in the
    second kernel can never starve a producer, and residency is irrelevant.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = get_peer_workspace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        max_tokens=partial.shape[0],
        hidden=partial.shape[1],
        device=partial.device,
        process_group=process_group,
    )
    epoch = workspace.bump_epoch()
    kernels.store_partial(partial, workspace, epoch)
    return kernels.reduce_and_normalize(workspace, residual, weight, eps, epoch)


def _moe_finalize_ar(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

    return moe_finalize_ar_impl(
        routed,
        shared,
        residual,
        weight,
        eps,
        tp_size=get_tensor_model_parallel_world_size(),
    )


def _moe_finalize_ar_fake(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(residual)


def moe_finalize_ar(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Registered op: returns ``(normed, residual_out)``."""
    return torch.ops.vllm.moe_finalize_ar.default(routed, shared, residual, weight, eps)


_REGISTERED = False


def register_moe_finalize_ar() -> None:
    """Register the op once per process.

    The experts class calls this from ``__init__``, and there is one experts
    instance per MoE layer, so the call happens ~40 times in a worker. PyTorch
    refuses a second ``def()`` of the same schema, and the second layer would
    therefore kill the engine at load:
    ``RuntimeError: Tried to register an operator (vllm::moe_finalize_ar …) with
    the same name and overload name multiple times`` (measured 2026-12-06, 8
    ranks, ``--moe-backend finalize_ar``).
    """
    global _REGISTERED
    if _REGISTERED:
        return

    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="moe_finalize_ar",
        op_func=_moe_finalize_ar,
        mutates_args=(),
        fake_impl=_moe_finalize_ar_fake,
    )
    _REGISTERED = True
