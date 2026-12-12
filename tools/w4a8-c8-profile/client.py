import argparse
import json
import statistics
import threading
import time
import urllib.request

FILLER = (
    "The archive room held three thousand ledgers, each recording a year of "
    "shipping manifests, port duties, and the names of the clerks who signed "
    "them. "
)


def one(url, prompt, osl, res, idx):
    body = json.dumps(
        {
            "model": "qwen4-speed",
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": osl,
            "ignore_eos": True,
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        url + "v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    m0 = time.monotonic_ns()
    ts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except json.JSONDecodeError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            ch = j.get("choices") or [{}]
            if ch[0].get("text"):
                ts.append(time.perf_counter())
                mlast = time.monotonic_ns()
    res[idx] = {"t0": t0, "ts": ts, "usage": usage, "m0": m0, "mlast": mlast}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123/")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--osl", type=int, default=128)
    ap.add_argument("--isl-filler", type=int, default=26)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    prompt = FILLER * a.isl_filler
    res = [None] * a.conc
    ths = [
        threading.Thread(target=one, args=(a.url, prompt, a.osl, res, i))
        for i in range(a.conc)
    ]
    t_start = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    t_end = time.perf_counter()

    itls, ttfts, ntoks, first, last = [], [], [], None, None
    for r in res:
        if not r or not r["ts"]:
            continue
        ttfts.append(r["ts"][0] - r["t0"])
        ntoks.append(len(r["ts"]))
        for x, y in zip(r["ts"], r["ts"][1:]):
            itls.append((y - x) * 1e3)
        first = r["t0"] if first is None else min(first, r["t0"])
        last = r["ts"][-1] if last is None else max(last, r["ts"][-1])
    out = {
        "conc": a.conc,
        "osl": a.osl,
        "wall_s": t_end - t_start,
        "decode_span_s": (last - first) if first else 0.0,
        "n_tokens": sum(ntoks),
        "ttft_ms": {
            "p50": statistics.median(ttfts) * 1e3 if ttfts else None,
            "min": min(ttfts) * 1e3 if ttfts else None,
        },
        "itl_ms": {
            "n": len(itls),
            "mean": statistics.fmean(itls) if itls else None,
            "p50": statistics.median(itls) if itls else None,
            "p99": (
                sorted(itls)[max(0, int(0.99 * len(itls)) - 1)] if itls else None
            ),
            "min": min(itls) if itls else None,
        },
        "prompt_tokens": [r["usage"].get("prompt_tokens") for r in res if r],
        "req_t0_rel": [round(r["t0"] - t_start, 4) for r in res if r],
        "req_end_rel": [round(r["ts"][-1] - t_start, 4) for r in res if r and r["ts"]],
        # The trace's Start_Timestamp is the same monotonic clock, so these two
        # numbers are what lets the analysis slice decode windows out of a
        # whole-lifetime trace.
        "req_mono_ns": [
            {"t0": r["m0"], "t_last": r["mlast"]} for r in res if r and r["ts"]
        ],
    }
    print(json.dumps(out, indent=2))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)


main()
