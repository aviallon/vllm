# SPDX-License-Identifier: Apache-2.0
"""Which HIP call fails when the custom all-reduce allocates its buffer?

`CustomAllreduce.create_shared_buffer` -> `ops.allocate_shared_buffer_and_handle`
-> `hipExtMallocWithFlags(size, hipDeviceMallocUncached)` + `hipIpcGetMemHandle`.
The prod engine runs that same call on the same wheel, so a session pod that
refuses it is a pod difference, and knowing WHICH primitive returns
hipErrorInvalidValue is the whole diagnosis.

Each step is attempted separately, in this order, so the first failure names the
primitive instead of hiding behind a torch error message. The flag constants are
read from the image's own HIP header rather than guessed, and the pointers are
passed with the signatures the API declares (an earlier version passed `void**`
where `void*` was expected and "proved" a failure that was its own bug).
"""

import ctypes
import os
import pathlib
import subprocess

import torch

HEADER = "/opt/rocm/include/hip/hip_runtime_api.h"


def libhip():
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("libamdhip64 not loadable by ctypes")


def header_flags():
    """The hipDeviceMalloc* constants, from the header this runtime ships."""
    out = {}
    try:
        text = pathlib.Path(HEADER).read_text()
    except OSError:
        return out
    for line in text.splitlines():
        if "hipDeviceMalloc" not in line or "define" not in line:
            continue
        parts = line.split()
        name = parts[1]
        try:
            out[name] = int(parts[2], 0)
        except (IndexError, ValueError):
            continue
    return out


def report(label, ok, detail=""):
    print(f"  {label:<48} {'OK' if ok else 'FAIL'} {detail}")


def main():
    print("=== environment ===")
    print("  /dev/shm:", os.popen("df -h /dev/shm | tail -1").read().strip() or "?")
    print("  RLIMIT_MEMLOCK:", os.popen("ulimit -l").read().strip())
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("CapEff", "CapBnd")):
            print("  " + line)
    for key in ("HSA_ENABLE_IPC_MODE_LEGACY", "HSA_FORCE_FINE_GRAIN_PCIE"):
        print(f"  {key} = {os.environ.get(key)!r}")

    torch.accelerator.set_device_index(0)
    props = torch.cuda.get_device_properties(0)
    print("  device:", props.name, getattr(props, "gcnArchName", "?"))
    torch.zeros(8, device="cuda")  # a live context, as in the engine
    torch.accelerator.synchronize()

    hip = libhip()
    hip.hipGetErrorString.restype = ctypes.c_char_p
    hip.hipGetErrorString.argtypes = [ctypes.c_int]
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip.hipIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hip.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    hip.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]

    def errstr(code):
        return hip.hipGetErrorString(code).decode()

    def ipc_handle(ptr):
        handle = (ctypes.c_char * 64)()
        rc = hip.hipIpcGetMemHandle(
            ctypes.cast(ctypes.byref(handle), ctypes.c_void_p),
            ctypes.c_void_p(ptr.value),
        )
        return rc, handle

    print("=== primitives ===")
    ptr = ctypes.c_void_p()
    rc = hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(4 << 20))
    report("hipMalloc(4 MiB)", rc == 0, errstr(rc) if rc else hex(ptr.value or 0))
    if rc == 0:
        rc2, _ = ipc_handle(ptr)
        report("hipIpcGetMemHandle(hipMalloc'ed)", rc2 == 0, errstr(rc2) if rc2 else "")

    flags = header_flags()
    print(f"  header constants: {flags or 'header not readable'}")
    for name, value in sorted(flags.items(), key=lambda kv: kv[1]):
        uptr = ctypes.c_void_p()
        rc3 = hip.hipExtMallocWithFlags(ctypes.byref(uptr), 4 << 20, value)
        detail3 = errstr(rc3) if rc3 else ""
        report(f"hipExtMallocWithFlags({name}=0x{value:x})", rc3 == 0, detail3)
        if rc3 == 0:
            rc4, _ = ipc_handle(uptr)
            detail4 = errstr(rc4) if rc4 else ""
            report(f"  + hipIpcGetMemHandle({name})", rc4 == 0, detail4)

    print("=== engine entry point ===")
    from vllm import _custom_ops as ops

    for size in (1 << 20, 8 << 20):
        try:
            p, h = ops.allocate_shared_buffer_and_handle(size)
            label = f"ops.allocate_shared_buffer_and_handle({size >> 20} MiB)"
            report(label, True, str(p))
        except Exception as exc:  # noqa: BLE001
            report(
                f"ops.allocate_shared_buffer_and_handle({size >> 20} MiB)",
                False,
                f"{type(exc).__name__}: {str(exc).splitlines()[0]}",
            )

    print("=== image identity ===")
    print(
        "  vllm:",
        subprocess.run(
            ["python3", "-c", "import vllm;print(vllm.__version__)"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
    )


if __name__ == "__main__":
    main()
