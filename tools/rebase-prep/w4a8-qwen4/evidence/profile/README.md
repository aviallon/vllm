# Evidence — profil W4A8 vs BF16 en serving (2026-12-09)

Ce répertoire contient tout ce dont un chiffre de
[`WHY-W4A8-SLOW-PROFILE.md`](../../../../../WHY-W4A8-SLOW-PROFILE.md) est tiré,
**sauf les traces rocprofv3 brutes** (1.3 Go de CSV) qui vivent hors du dépôt :

```
~/.local/share/w4a8-qwen4-profile-evidence/<session>/<prof-*>/<...>_kernel_trace.csv
```

Un CSV de trace est un artefact dérivé et rejouable (même session, même image,
même harness) : le mettre dans git coûterait 1.3 Go d'historique pour des données
qui se régénèrent en 45 min de GPU.

| répertoire | session | contenu |
|---|---|---|
| `decode-1/` | `gpu-test-qwen4-prof-decode-2` | traces decode c=1 des deux bras ; `analysis.json` (table par noyau/pas) ; `op_microbench.json` (shapes TP=2, 3 protocoles) ; `aiperf-{bf16,w4a8}-f{1-c1,2-c8}/profile_export_aiperf.json` (référence **non profilée** de la même session) ; `client-*.log` (marks CLOCK_MONOTONIC + `usage`) ; `serve-*.log` (dispatch backend, capture, KV) ; `session.log` |
| `mix-2/` | `gpu-test-qwen4-prof-mix-2` | traces c=8 (interactivity) et préfill (throughput) des deux bras ; `op_microbench-tp1.json` + `op_microbench-tp2.json` (géométrie standalone vs serving) ; `client-w4a8-nograph.log` (A/B `-cc.cudagraph_mode=none`) ; `analysis.json` ; `session.log` |

## Refaire l'analyse depuis les traces externes

```bash
EV=~/.local/share/w4a8-qwen4-profile-evidence
# l'analyseur lit un arbre <root>/prof-*/ et <root>/client-*.log : recoller les CSV
for d in decode-1 mix-2; do
  cp -a "$PWD/$d" /tmp/profile-$d
  cp -a "$EV/$d/." /tmp/profile-$d/     # les CSV reviennent dans prof-*/
done
python3 tools/rebase-prep/w4a8-qwen4/analyze_profile.py /tmp/profile-decode-1 \
  --json /tmp/profile-decode-1/analysis.json
python3 tools/rebase-prep/w4a8-qwen4/analyze_profile.py /tmp/profile-mix-2 \
  --json /tmp/profile-mix-2/analysis.json
```

## Pièges (ils ont coûté deux sessions et demi)

- `rocprofv3` : le CSV de trace s'écrit sous `-o`, **`%p` n'est pas supporté ici**
  — les deux rangs TP écrivent dans **le même** fichier, lignes entrelacées avec
  des lignes tronquées. L'analyseur ne garde que les agents `Agent N`.
- `rocprofv3` + SIGTERM : son handler écrit `rocprofv3 caught signal 15` en
  boucle et a produit **4.5 Go** de log de serve (exclus du rsync : `--exclude
  'serve-*-prof.log'`).
- Deux runs de client de charge dans un même serve écrasent le même fichier de
  log : c'est pourquoi le c=8 de `mix-2` est découpé par les **trous de 12 s**
  entre phases, avec les pas comptés par `count(moe_hist_kernel)/40`.
