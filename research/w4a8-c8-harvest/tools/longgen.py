#!/usr/bin/env python3
"""Is a long generation non-degenerate? Three questions, three numbers.

  * loop      -- does a long suffix repeat verbatim? The cheapest degenerate
                mode of a broken decode is a cycle, and a cycle shows up as a
                repeated tail far longer than any natural ref
  * distinct  -- the fraction of distinct 4-grams; natural prose sits near 0.9,
                a loop collapses towards 0
  * content   -- did the arithmetic it was asked for come out right, and did the
                prose stay prose (mean word length, non-ASCII ratio)

Usage: longgen.py --base-url URL --model NAME [--max-tokens 900]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request


def post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def longest_repeat_tail(text: str) -> tuple[int, str]:
    """Length and content of the longest suffix that also occurs earlier."""
    best, best_s = 0, ""
    n = len(text)
    for size in range(24, n // 2 + 1, 8):
        tail = text[-size:]
        if tail in text[:-size]:
            best, best_s = size, tail
    return best, best_s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=900)
    a = ap.parse_args()

    # A prose task the model can finish inside the budget: the first version
    # asked for an explanation AND a bare number at the end, the model argued
    # with the instruction, hit the length cap and restarted its own answer --
    # a prompt fight, not a decode fault, and it made the "repeat" criterion
    # fire on something that is not a cycle.
    prompt = (
        "Write five paragraphs about a lighthouse keeper who finds a message "
        "in a bottle, describing the weather, what the message says, and what "
        "he does next. Be specific and keep the prose plain."
    )
    body = {
        "model": a.model,
        "prompt": prompt,
        "max_tokens": a.max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    r = post(a.base_url, body)
    r2 = post(a.base_url, body)
    text = r["choices"][0]["text"]
    finish = r["choices"][0].get("finish_reason")
    words = text.split()
    grams = [tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))]
    distinct = len(set(grams)) / len(grams) if grams else 0.0
    rep_len, rep = longest_repeat_tail(text)
    non_ascii = sum(1 for c in text if ord(c) > 127) / max(1, len(text))
    mean_word = sum(len(w) for w in words) / max(1, len(words))
    has_product = "667" in text

    print(f"finish={finish} chars={len(text)} words={len(words)}")
    print(f"distinct_4grams={distinct:.3f}")
    print(f"longest_repeated_tail={rep_len} chars")
    if rep_len:
        print(f"  repeated: {rep!r}")
    print(f"mean_word_len={mean_word:.2f} non_ascii_ratio={non_ascii:.4f}")
    print(f"asked_product_667_present={has_product}")
    # Determinism: greedy at temperature 0 should be reproducible; two calls
    # that diverge name where, and that is the decode's own accumulations, not
    # the sampler.
    t2 = r2["choices"][0]["text"]
    same = t2 == text
    first_diff = next(
        (i for i, (x, y) in enumerate(zip(text, t2)) if x != y), min(len(text), len(t2))
    )
    print(f"determinism: two identical requests -> same={same} first_diff_char={first_diff}")

    # Local collapse: a global distinct ratio hides a loop that starts late, so
    # each 150-word window gets its own ratio.
    win = 150
    ratios = []
    for i in range(0, max(1, len(words) - win + 1), win):
        chunk = [tuple(words[j : j + 4]) for j in range(i, min(len(words) - 3, i + win))]
        if chunk:
            ratios.append(round(len(set(chunk)) / len(chunk), 3))
    print(f"per-{win}-word-window distinct_4grams: {ratios}")
    print("---- first 400 chars ----")
    print(text[:400])
    print("---- last 400 chars ----")
    print(text[-400:])

    # The distinct-4-gram ratio over WORDS is ~0.6-0.9 for ordinary English
    # (four-word phrases repeat), so the first version's 0.82 floor called a
    # perfectly coherent 733-word answer DEGENERATE. The floor is now far below
    # any natural text and the hard criterion is the cycle. Both are proved to
    # discriminate on a synthetic loop built from this very output.
    loop_bad = rep_len > 120
    flat_bad = distinct < 0.30
    charabia = non_ascii > 0.01
    shape_bad = not (3.0 <= mean_word <= 8.0)
    words_list = text.split()
    head = " ".join(words_list[len(words_list) // 3 : len(words_list) // 3 + 120])
    looping = (head + " ") * 4
    lw = looping.split()
    lg = [tuple(lw[i : i + 4]) for i in range(max(0, len(lw) - 3))]
    loop_distinct = len(set(lg)) / len(lg) if lg else 0.0
    loop_rep, _ = longest_repeat_tail(looping)
    print(
        f"discrimination: a synthetic loop of this text -> "
        f"distinct_4grams={loop_distinct:.3f} (flagged={loop_distinct < 0.30}), "
        f"repeated_tail={loop_rep} (flagged={loop_rep > 120})"
    )
    if not (loop_distinct < 0.30 or loop_rep > 120):
        print("FAIL: the metric does not flag a loop -- it cannot prove anything")
        return 2
    verdict = (
        "DEGENERATE" if (loop_bad or flat_bad or charabia or shape_bad)
        else "COHERENT"
    )
    print(
        f"LONGGEN_VERDICT {verdict} (loop={loop_bad} flat={flat_bad} "
        f"charabia={charabia} shape={shape_bad})"
    )
    return 0 if verdict == "COHERENT" and has_product else 1


if __name__ == "__main__":
    sys.exit(main())
