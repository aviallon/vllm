# Microbench isolé TP=2 : l'op W4A8 contre le chemin BF16 de référence

- **Date** : 2026-12-09/10 (Europe/Paris). 1 GPU MI210 (gfx90a), horloges
  verrouillées (sidecar clock-lock), branche `rebase-prep-qwen4-20261208` @
  `c4a34b2054`. Sessions `gpu-test` : `qwen4-micro-tp2-1`, `qwen4-micro-tp2-2`.
- **Image** (celle des runs serving) :
  `brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121`, wheel
  `vllm 0.31.1rc0+05ebd35c43`.
- **Question** : aux **shapes TP=2 que le serving exécute réellement**, l'op
  W4A8 **isolé** bat-il déjà le chemin BF16 de référence, ou perd-il — et de
  combien, par M ?
- **Réponse courte** : il **perd à tous les M**. Il est **2,5× plus lent à M=1**,
  **1,11× à M=8**, **1,08× à M=32**, **1,22× à M=64 et M=128**. Le « gain 3,5× »
  qu'une boucle Python naïve affiche à M=1 est un **artefact de coût hôte** : le
  chemin Triton BF16 paie **313 µs de CPU par appel** pour **38 µs de GPU**, ce
  qu'un pas serving capturé ne paie pas.

## 0. Verdicts

| # | question | verdict | preuve |
|---|---|---|---|
| **V1** | l'op W4A8 isolé bat-il le BF16 aux shapes TP=2 ? | **NON, à aucun M** : 0.40× à M=1, 0.90× à M=8, 0.93× à M=32, 0.82× à M=64/128 (ratio = bf16/w4a8 ; <1 = W4A8 plus lent) | §2 (protocole `graph`) |
| **V2** | le verdict dépend-il du protocole ? | **OUI, et c'est le piège** : en boucle naïve (`amortized`) M=1 affiche **3,46× en faveur du W4A8** ; le même M=1 en rejeu de graphe (régime serving) donne **0,40×** | §3 |
| **V3** | pourquoi cet écart de protocole ? | le chemin BF16 est **borné par l'hôte** : **313 µs de CPU par appel** à M=1 pour 38 µs de GPU (8,2×) ; l'op W4A8 paie 71 µs de CPU pour 94 µs de GPU | §3.1 |
| **V4** | la mesure isolée est-elle cohérente avec le serving ? | **OUI, à 18-24 %** : par couche à M=1, graph **38,0 µs** / noyaux propres **37,3** / serving **44,8** (BF16) et **94,3** / **100,7** / **116,6** (W4A8). L'écart serving est le plus haut, comme attendu (interception) | §4 |
| **V5** | où le kernel a-t-il du chemin à faire ? | **au plancher M=1** : 100 µs de GPU pour 6,3 Mo (63 Go/s) contre 37 µs pour 25,2 Mo (680 Go/s) ; dès M=8 l'écart tombe à 11 %, à M=32 à 8 % — puis il **remonte à 22 %** à M≥64 | §2.1, §5 |
| **V6** | la géométrie TP=2 est-elle le handicap ? | **NON** : aux mêmes protocoles, les shapes TP=2 sont **13 % plus rapides** que celles du banc de campagne (I=512) — 0.0912 vs 0.1049 ms en amorti (session `qwen4-prof-decode-2`) | `evidence/profile/decode-1/op_microbench.json` |

## 1. Ce qui est comparé, et pourquoi c'est juste

**Unité de comparaison** (identique des deux côtés) : **une couche MoE**, de
`(x, topk_ids, topk_weights)` à la sortie, **en incluant** l'alignement, la
quantification d'entrée, l'activation et la réduction top-k de chaque côté, et
**en excluant le routeur** (même noyau dans les deux bras serving : 0.698 vs
0.689 ms/pas dans la trace c=1). C'est la règle de la campagne, appliquée à la
baseline qui compte — BF16.

| | W4A8 | BF16 |
|---|---|---|
| chemin | `_rocm_C.moe_w4a8_moe_gfx90a` (op unique, `csrc/rocm/moe_w4a8_gfx90a.cu`) | `fused_experts_impl` (`vllm/model_executor/layers/fused_moe/fused_moe.py:1883`), le Triton que le bras BF16 exécute |
| poids | `w13 (256, 512, 1024) uint8` + `w13_scale (256, 512, 16) fp32`, `w2 (256, 2048, 128)` + `w2_scale (256, 2048, 2)` | `w1 (256, 512, 2048) bf16`, `w2 (256, 2048, 256) bf16` |
| poids GPU | 204 Mo | 768 Mo |
| shapes | `E=256, topk=8, K=2048, I_local=256` (shard TP=2) | idem |

**Fairness, trois points vérifiés** :

1. **Pas de GEMM torch nu** : le côté BF16 lance exactement les noyaux du
   serving, prouvé par le run profilé — `fused_moe_kernel` ×2, `act_and_mul`
   ×1, `moe_sum_vec` ×1, plus l'alignement, soit **4 noyaux utiles par couche**,
   les mêmes que la trace c=1 (`evidence/profile/decode-1/analysis.json`).
2. **Config Triton enregistrée** (`BF16_CONFIG` dans
   `evidence/microbench-tp2/sess2/microbench-tp2.log`) : M=1
   `{BM 16, BN 32, BK 128, warps 2, stages 2}`, M=8 `{BN 64, warps 2}`,
   M=32 `{BN 128, warps 8}`. Ce sont les valeurs de `get_default_config` : il
   **n'existe pas de fichier tuné bf16 pour E=256/N=512 sur MI210** (le
   répertoire `configs/` n'a que `dtype=int8_w8a8` pour cette forme). Autrement
   dit, **le BF16 mesuré ici n'est pas son meilleur cas** : l'écart mesuré est
   une **borne basse** de l'avantage BF16.
3. **Planchers** : chaque ligne vérifie que la sortie est finie et non nulle, et
   que la forme de sortie attendue est produite (`FLOORS_OK`, 30 lignes
   contrôlées).

## 2. Les nombres, par M et par protocole (ms par couche, plus bas = mieux)

`ratio = bf16 / w4a8` : **>1 = W4A8 gagne**, **<1 = W4A8 perd**. Colonne
`graph` = la comparaison de référence (voir §3).

| M | graph W4A8 | graph BF16 | ratio | noyaux propres W4A8 | noyaux propres BF16 | ratio |
|---|---|---|---|---|---|---|
| **1** | 0.0943 | **0.0380** | **0.403×** | 100.7 µs | 37.3 µs | 0.371× |
| **8** | 0.1905 | **0.1712** | **0.899×** | 195.8 µs | 161.6 µs | 0.825× |
| **32** | 0.4499 | **0.4165** | **0.926×** | 447.6 µs | 424.5 µs | 0.949× |
| **64** | 0.6954 | **0.5687** | **0.818×** | — | — | — |
| **128** | 0.7784 | **0.6396** | **0.822×** | — | — | — |

Les cinq protocoles côte à côte (mêmes runs, même session) :

| M | protocole | W4A8 | BF16 | ratio |
|---|---|---|---|---|
| 1 | amortized | 0.0915 | 0.3163 | 3.457× |
| 1 | sync_per_rep | 0.1456 | 0.3472 | 2.385× |
| 1 | l2_flush | 0.2843 | 0.3278 | 1.153× |
| 1 | **graph** | **0.0943** | **0.0380** | **0.403×** |
| 1 | cpu (hôte) | 0.0709 | 0.3125 | — |
| 8 | amortized | 0.1875 | 0.3234 | 1.725× |
| 8 | sync_per_rep | 0.2299 | 0.3609 | 1.570× |
| 8 | l2_flush | 0.3820 | 0.3608 | 0.945× |
| 8 | **graph** | **0.1905** | **0.1712** | **0.899×** |
| 8 | cpu (hôte) | 0.0730 | 0.3171 | — |
| 32 | amortized | 0.4461 | 0.4156 | 0.932× |
| 32 | sync_per_rep | 0.4893 | 0.6299 | 1.287× |
| 32 | l2_flush | 0.6386 | 0.6243 | 0.978× |
| 32 | **graph** | **0.4499** | **0.4165** | **0.926×** |
| 32 | cpu (hôte) | 0.0836 | 0.3589 | — |
| 64 | **graph** | **0.6954** | **0.5687** | **0.818×** |
| 128 | **graph** | **0.7784** | **0.6396** | **0.822×** |

(`amortized` / `sync_per_rep` / `l2_flush` : 300 reps ; `graph` : 300 rejeux ;
`cpu` : 300 appels sans synchronisation.)

### 2.1 Verdict par M

- **M=1 (c=1 decode)** : **perdu, 2,5×**. C'est un **plancher de latence** : l'op
  déplace 6,3 Mo en 100 µs (63 Go/s, 4 % du pic MI210 de 1,6 To/s) tandis que le
  Triton BF16 déplace 25,2 Mo en 37 µs (680 Go/s, 42 %). Moins d'octets, 2,7×
  plus de temps : l'op est dominée par ses lancements et par le balayage des 264
  blocs par expert (8 experts réels sur 256), pas par le trafic.
- **M=8 (c=8 decode)** : **perdu, 1,11×** — presque refermé ; l'int4 scale mieux
  que le BF16 (×2,02 contre ×4,51 de M=1 à M=8).
- **M=32 (c=32 decode)** : **perdu, 1,08×**, dans le bruit de mesure (±2 %).
- **M=64, M=128** : **perdu, 1,22×** — l'écart se rouvre, ce qui **contredit**
  l'attente « l'int4 gagne à grande M » quand la baseline est BF16 (la campagne
  ne comparait qu'au W8A8, qui est un autre chemin).

### 2.2 Ce que la mesure isolée dit du « chemin à faire »

Le noyau **n'a pas besoin de battre un chiffre inventé : il doit battre 38 µs
par couche à M=1**. Décomposition mesurée de nos 94 µs (graph) — les durées
profilées ci-dessous sont gonflées d'environ 10 % par l'interception, leur
somme (110 µs) dépasse donc le total de référence (94,3 µs), qui reste le
chiffre à battre :

- GEMM1 `moe_gemm_w4a8_kernel<16,1,4,64,0>` 44 µs, GEMM2 `<16,2,4,64,0>`
  18.6 µs (mesures profilées, `evidence/microbench-tp2/prof-w4a8-M1/`) ;
- `act_quant` 16.2 µs, `schedule` 9.7 µs, `hist` + `scatter` ~8 µs ;
- 2 `hipMemset` + 2 casts de dtype ~13 µs.

Autrement dit : **les deux GEMM int4 seuls (63 µs) coûtent déjà 1,65× le chemin
BF16 complet (38 µs)**. Le BF16 fait ses 37 µs avec 2 lancements de GEMM larges
(BN 32 puis 128, warps 2 puis 8) plus un silu et une réduction ; nous faisons 8
lancements pour un quart des octets.

## 3. Le piège du protocole : une boucle Python mesure l'hôte, pas le GPU

À M=1, la boucle naïve (`amortized`) affiche **0.0915 ms pour notre op** et
**0.3163 ms pour le BF16** — soit un « gain 3,5× » qui **inverse le verdict**.
La colonne `cpu` explique pourquoi :

| M | W4A8 CPU/appel | BF16 CPU/appel | BF16 GPU (graph) | BF16 CPU ÷ GPU |
|---|---|---|---|---|
| 1 | 70.9 µs | **312.5 µs** | 38.0 µs | **8.2×** |
| 8 | 73.0 µs | 317.1 µs | 171.2 µs | 1.9× |
| 32 | 83.6 µs | 358.9 µs | 416.5 µs | 0.9× |
| 128 | 86.9 µs | 377.9 µs | 639.6 µs | 0.6× |

- Le chemin Triton BF16 coûte **~313 µs de CPU par appel** (2 lancements Triton
  pilotés en Python, allocations, alignement, lookup de config) — à M=1 c'est
  **8,2× son temps GPU**. Une boucle non synchronisée ne peut donc pas mesurer
  mieux que l'hôte : elle chronomètre le CPU du bras BF16, pas son kernel.
- Notre op coûte 71 µs de CPU (un seul appel d'op C++), donc la même boucle
  mesure à peu près notre GPU.
- **En serving, ce coût hôte disparaît** : le pas de decode est capturé en
  CUDA graph, et le graphe rejoue 40 couches sans repasser par Python. C'est
  exactement pour cela que le serving montre le BF16 gagnant alors qu'une
  boucle naïve montre l'inverse.
- Le protocole `l2_flush` masque aussi l'effet (il ajoute 187 µs de memset par
  appel et laisse le GPU rattraper son retard) — d'où son ratio 1,15× à M=1,
  entre les deux.

**Conséquence méthodologique, qui vaut pour tout le chantier** : un microbench
comparatif de deux chemins dont l'un a un coût hôte par appel doit être **capturé
en graphe** (ou mesuré par somme de noyaux), sinon il classe les chemins par
leur overhead Python. Les trois protocoles « wall » de la campagne sont
utilisables pour comparer **deux variantes du même chemin**, jamais un op C++
contre une chaîne Triton.

## 4. Recoupement avec le serving (3 méthodes indépendantes)

Par couche, à M=1 :

| | graph (rejeu capturé) | noyaux propres (profilé) | serving (trace c=1) | serving/graph |
|---|---|---|---|---|
| BF16 | **38.0 µs** | 37.3 µs | 44.8 µs | 1.18 |
| W4A8 | **94.3 µs** | 100.7 µs | 116.6 µs | 1.24 |

- Les trois méthodes s'accordent à **18-24 %**, dans l'ordre attendu : la trace
  de serving est la plus haute (l'interception rocprofv3 gonfle les durées), la
  somme de noyaux est au milieu, le rejeu de graphe en dessous.
- Le **Δ par couche** est cohérent : 94.3 − 38.0 = **56.3 µs/layer**, soit
  **+2.25 ms/pas** sur 40 couches — à comparer au **+2.05 ms/pas** mesuré
  hors profiler dans la session serving (SPEED-REPORT + `WHY-W4A8-SLOW-PROFILE.md`
  §2). Le déficit du serving est donc **reproduit par la mesure isolée à 10 %**.
- À M=8 : graph BF16 0.1712 ms/couche contre 176.3 µs/layer dans la trace c=8
  (`fused_moe` 6.471 + `moe_sum_vec` 0.324 + `act_and_mul` 0.259 ms/pas ÷ 40) —
  accord à 3 %.

## 5. Conséquence pour la cible ≥ 1.0× (c=1)

Le chiffre isolé **resserre** la lecture du levier, sans la changer :

- Le chemin BF16 complet coûte **38 µs/layer** ; nos **deux GEMM int4 seuls**
  en coûtent **63**. Donc **aucune fusion de plomberie ne peut suffire seule** :
  même si `act_quant`/`schedule`/`hist`/`scatter` (35 µs) et les taxes de wrapper
  (13 µs) tombaient à zéro, il resterait 63 µs contre 38 → **0.60×**.
  Le levier « plomberie » de l'analyse statique (L1+L2, 1.92 ms/pas) amène à
  **0.99×** au niveau du pas parce qu'il est calculé sur le Δ du pas, pas sur le
  kernel ; mais **le kernel doit aussi descendre** pour que la cible soit tenue
  avec de la marge, et pour ne pas être à la merci du bruit.
- La cible côté kernel, chiffrée : **≤ 38 µs/layer à M=1**, soit **−60 %** sur
  les 94 µs actuelles : **−25 µs de GEMM** (63 → 38) et **−31 µs de plomberie
  et de taxes** (le total non-GEMM d'un rejeu de graphe est de 31,7 µs).
- À M=8 la cible est déjà presque atteinte (0.90×) : le travail kernel à M=1
  (tuilage M=1, suppression du balayage des blocs vides, occupancy) est **le**
  chantier.

## 6. Reproduire

```bash
tools/rebase-prep/w4a8-qwen4/submit_speed_session.sh \
  tools/rebase-prep/w4a8-qwen4/sessions/qwen4-micro-tp2-2.toml   # ~2 min de GPU
rsync -a aragorn:/srv/gpu-test-sessions/gpu-test-qwen4-micro-tp2-2/ \
  tools/rebase-prep/w4a8-qwen4/evidence/microbench-tp2/sess2/
python3 tools/rebase-prep/w4a8-qwen4/analyze_microbench.py \
  tools/rebase-prep/w4a8-qwen4/evidence/microbench-tp2/sess2 \
  --serving tools/rebase-prep/w4a8-qwen4/evidence/profile/decode-1/analysis.json \
  --json tools/rebase-prep/w4a8-qwen4/evidence/microbench-tp2/sess2/analysis.json
```

Pièges rencontrés :

- **`--ms` et `--protocols` dans la spec de session** : la première session
  (`qwen4-micro-tp2-1`) a tourné sans `graph`/`cpu` et sans M=64/128 — le patch
  du générateur avait silencieusement raté (remplacement de chaîne sur un texte
  qui n'existait plus). Vérifier le rendu (`grep -- '--ms'` sur le TOML) avant
  de soumettre.
- **Un contrôle de plancher mal écrit** a fait échouer `qwen4-micro-tp2-1` en
  `FLOORS_FAILED` alors que toutes les lignes étaient saines : il comparait des
  couples `(path, shape)` au lieu des formes par M. Corrigé ; le log de la
  session 1 garde la trace du bug.
- La somme « noyaux propres » doit **exclure** le memset de 256 Mo du protocole
  `l2_flush` et les noyaux du générateur d'entrées, sinon elle compte le harnais
  (mesuré : +187 µs/appel, soit 20 % de la somme).

## Glossaire

- **amortized** — tous les appels enfilés sans synchronisation, un seul sync à la
  fin : mesure le plus lent de l'hôte et du GPU.
- **graph** — un appel capturé dans un `torch.cuda.CUDAGraph`, puis 300 rejeux :
  **le régime du serving** (pas d'hôte, pas d'allocation, pas de Python).
- **cpu** — temps CPU par appel, sans rien bloquer : le coût hôte du chemin.
- **l2_flush** — un memset de 256 Mo entre les appels : caches froids.
- **sync_per_rep** — une paire d'événements GPU + synchronisation par appel :
  le protocole des harnais de campagne.
- **I_local** — dimension intermédiaire MoE par rang TP (`512 / TP`  = 256 à
  TP=2), qui fixe `N1 = 2·I_local = 512`.
- **BF16 (référence)** — `fused_experts_impl`, le Triton que le bras BF16 du
  serving exécute, poids bf16.
- **W4A8** — poids int4 groupe 128, activations int8 dynamiques, l'op unique
  `_rocm_C.moe_w4a8_moe_gfx90a` (kernel vendored, pipeline fused `BM=16`).
- **plancher (floor)** — contrôle qui refuse un chiffre si la sortie n'est pas
  finie et non nulle (un kernel qui n'a rien fait ne peut pas être chronométré).
