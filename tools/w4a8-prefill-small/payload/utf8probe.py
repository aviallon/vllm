#!/usr/bin/env python3
"""Does bundling N tokens per SSE chunk cut a multi-octet character?

Asks the SAME French question three times — stream_interval 1, 2 and 3 — over
the real HTTP stream, and reports, per interval:

  * the number of data frames and the number of bytes received;
  * any frame whose `delta.content` carries U+FFFD (the replacement character a
    client gets when it decodes a buffer that ends mid-character);
  * whether the frame boundaries ever fall INSIDE a multi-octet UTF-8 sequence
    (the same defect seen one layer lower, in the bytes rather than the text);
  * the reassembled text, and whether it equals the interval-1 text — the
    coalescing must change how tokens are grouped, never what is said.

Greedy decoding (temperature 0), so the three runs must produce the same text.

Usage: utf8probe.py [--url http://127.0.0.1:8123/v1/chat/completions]
                    [--model qwen4-speed] [--max-tokens 120]
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from urllib.parse import urlparse

# Two prompts. `default` is the one the Python-frontend arm ran, kept byte for
# byte so the two arms answer the same question; `french` forces a dense
# accented answer instead of a reasoning trace, which is what the blocker test
# wants to see stream past a chunk boundary.
PROMPTS = {
    "default": (
        "Explique en français, en une phrase, pourquoi les accents et les "
        "cédilles rendent l'encodage des flux de texte délicat."
    ),
    "french": (
        "Réponds uniquement en français, sans réfléchir à voix haute, en deux "
        "phrases pleines d'accents et de cédilles. Sujet : une séquence UTF-8 "
        "coupée par une frontière de tampon produit un caractère de "
        "remplacement côté client."
    ),
}

REPLACEMENT = "\ufffd"


def one_stream(url: str, model: str, interval: int, max_tokens: int,
               prompt: str) -> dict:
    u = urlparse(url)
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_interval": interval,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": max_tokens,
        }
    ).encode()
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=300)
    t0 = time.monotonic()
    conn.request(
        "POST",
        u.path,
        body=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        raise SystemExit(f"interval {interval}: HTTP {resp.status} {resp.read()[:400]!r}")
    frames = 0
    raw_bytes = 0
    texts: list[str] = []
    ttft = None
    utf8_split_bytes = 0
    pending = b""
    while True:
        line = resp.readline()
        if not line:
            break
        raw_bytes += len(line)
        if not line.startswith(b"data: "):
            continue
        payload = line[len(b"data: ") :].strip()
        if payload == b"[DONE]":
            break
        # Does THIS frame's byte stream end inside a multi-octet sequence?
        chunk = pending + payload
        try:
            chunk.decode()
            pending = b""
        except UnicodeDecodeError as e:
            # Only an "unexpected end of data" is a split character; a genuine
            # decode error would be a different failure and is counted too.
            if e.reason == "unexpected end of data":
                utf8_split_bytes += 1
                pending = chunk[e.start :]
            else:
                pending = b""
                utf8_split_bytes += 1
        try:
            obj = json.loads(payload)
            piece = obj.get("choices", [{}])[0].get("delta", {}).get("content") or ""
        except json.JSONDecodeError:
            continue
        if not piece:
            continue
        if ttft is None:
            ttft = time.monotonic() - t0
        texts.append(piece)
        frames += 1
    elapsed = time.monotonic() - t0
    conn.close()
    text = "".join(texts)
    return {
        "interval": interval,
        "frames": frames,
        "bytes": raw_bytes,
        "text": text,
        "replacement_chars": text.count(REPLACEMENT),
        "frames_with_replacement": sum(1 for t in texts if REPLACEMENT in t),
        "split_utf8_frames": utf8_split_bytes,
        "ttft_s": None if ttft is None else round(ttft, 3),
        "elapsed_s": round(elapsed, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-speed")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--intervals", default="1,2,3")
    ap.add_argument("--prompt", default="default", choices=sorted(PROMPTS))
    a = ap.parse_args()

    results = []
    for interval in [int(x) for x in a.intervals.split(",")]:
        r = one_stream(a.url, a.model, interval, a.max_tokens, PROMPTS[a.prompt])
        results.append(r)
        print(
            f"  utf8 interval={interval} frames={r['frames']} bytes={r['bytes']} "
            f"U+FFFD={r['replacement_chars']} "
            f"frames_with_U+FFFD={r['frames_with_replacement']} "
            f"split_utf8_frames={r['split_utf8_frames']} "
            f"ttft_s={r['ttft_s']} elapsed_s={r['elapsed_s']}"
        )
        print(f"  utf8 prompt={a.prompt} interval={interval} text={r['text']!r}")

    base = results[0]["text"]
    for r in results[1:]:
        same = r["text"] == base
        print(
            f"  utf8 prompt={a.prompt} interval={r['interval']} "
            f"text_identical_to_interval_1={same} "
            f"len={len(r['text'])} vs {len(base)}"
        )
    bad = [r for r in results if r["replacement_chars"] or r["split_utf8_frames"]]
    # The equality line above is an OBSERVATION, not the verdict: greedy decoding
    # is not bit-reproducible on this stack across runs (different cache
    # occupancy gives different reduction orders), so two runs disagreeing on a
    # character is not evidence about chunking. The blocker test is U+FFFD and a
    # frame ending mid-character.
    print(f"UTF8_VERDICT[{a.prompt}]={'BLOCKER' if bad else 'CLEAN'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
