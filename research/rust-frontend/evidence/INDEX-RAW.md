# Where the bulky per-pass artifacts live

The aiperf per-pass artifact directories (each `profile_export_aiperf.json`'s
inputs, per-chunk arrays and the 5 s GPU sampler) are 23 MB and are not in git.
They are kept on disk here, per session, and the report's numbers are read from
the small `summary-*.json` files that ARE in this tree:

```
/home/aviallon/.local/share/vllm-rustfrontend-evidence/
  small-1/    small-{python,rust}-c{1,16,64}-p{1,2}/  + probe-{python,rust}/ + gpu-sample.txt
  prefill-1/  prefill-{python,rust}-pf-p{1,2}/        + probe-{python,rust}/ + gpu-sample.txt
  prefill-2-badcell/ probe dirs
```

Everything needed to recompute a table is in this tree: `summary-*.json` per
pass, `table.json` (the rendered table), the pass logs, the serve logs,
`session.log` with every verdict line, the clocks, and the probe JSONs.
`tools/rust-frontend/analyze.py <dir>` reads the summaries and prints the table.
