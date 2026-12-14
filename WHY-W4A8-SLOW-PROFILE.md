# Pourquoi le W4A8 est plus LENT que BF16 en serving — profil GPU

- **Date** : 2026-12-09 (Europe/Paris). Mesures sur 2× MI210 (gfx90a), **TP=2**,
  branche `rebase-prep-qwen4-20261208` @ `c4a34b2054`.
- **Image** (identique aux deux bras, celle du run speed) :
  `brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121`, wheel `vllm 0.31.1rc0+05ebd35c43`.
- **Sessions** : `qwen4-prof-decode-2` (traces decode c=1 des deux bras, microbench
  de l'op TP=1/TP=2, formes non profilées de contrôle) et `qwen4-prof-mix-2`
  (traces decode c=8 et préfill des deux bras, plus un serve de diagnostic sans
  CUDA graphs côté W4A8). 2 GPU exclusifs par session, `lock_clocks=true`
  (sidecar clock-lock : sans horloges verrouillées, une table de temps kernel
  n'est pas lisible). Cluster nettoyé à la fin.
- **Instrument** : `rocprofv3 1.3.5 --kernel-trace -f csv` (externe — jamais
  `rocprofv2`, jamais le profiler interne de vLLM), sur **un serve par (bras,
  mode)**. Le client de charge (`profile_client.py`) est **streamé** : il imprime
  le timestamp CLOCK_MONOTONIC du premier et du dernier token de chaque requête,
  donc la fenêtre de decode est un intervalle **exact** sur la même horloge que
  les `Start_Timestamp` de la trace (ns de CLOCK_MONOTONIC — vérifié : le premier
  dispatch précède de 817 s le `CLIENT_START`, soit le chargement + la capture).
- **Ce que ce document ne fait pas** : les temps noyau de la trace sont gonflés
  par l'interception (le pas c=1 passe de 10.5 à 20.0 ms). Les chiffres **de
  perf** cités restent les formes **non profilées**, mesurées dans la **même
  session** ; la trace sert à **attribuer et comparer les deux bras**. Un
  chiffre de trace n'est jamais présenté comme un débit.
- **Conventions** : « par pas » = par pas de **decode** (1 token). Δ = W4A8 − BF16.
  « kernel, 2 rangs » = somme des durées noyau des deux cartes (temps GPU total
  consommé par pas) ; « un rang » = chronologie d'un seul agent (le plus chargé),
  seule base honnête pour les trous (les deux cartes tournent en parallèle).

## 0. Verdicts

| # | question | verdict | preuve |
|---|---|---|---|
| **Q1** | le kernel W4A8 est-il chargé **et exécuté** en serving ? | **OUI** : 1 appel/layer, 39.7 appels/pas pour 40 layers, géométrie `BM=16 fused MODE=0` ; le noyau BF16 qu'il remplace **disparaît** (`fused_moe_kernel` 1.351 → **0.000** ms/pas), comme `moe_sum_vec` et `act_and_mul` (fusionnés) | §1 |
| **Q2** | où va le pas, et le MoE en est-il une part ? | c=1 : MoE = **1.79 ms/pas** (BF16) contre **4.41** (W4A8) = **+2.61 ms/pas**, soit l'écart entier (Δ hors profiler **+2.05 ms/pas**). Le MoE est **11 %** du temps noyau BF16 et **24 %** du W4A8 | §2 |
| **Q3** | le kernel est-il plus lent en serving qu'en standalone ? | **NON.** Même op, mêmes horloges : 0.0912 ms/appel en amorti (shapes TP=2) contre 0.1455 (sync-par-rep) et 0.2864 (L2 froid). Le 0.189 ms de PERF-P2B §8.1 est **le protocole**, pas le kernel — et il était mesuré en `BLOCK_M=64`, une autre instanciation | §3.2 |
| **Q4** | trous et lancements | le W4A8 a **moins** de trous que le BF16 (1.67 vs 3.78 ms/pas, 8.5 % vs 19.0 %) malgré **+232 dispatches/pas** : ses noyaux supplémentaires sont du travail, pas des bulles | §4 |
| **Q5** | préfill | MoE = **76.7 → 116.8 ms/chunk (+40.1)** sur un total noyau **+39.1 ms** : le déficit préfill est **100 % MoE**, et il vient de la géométrie `separate BM=64` (0.935 vs 0.684 ms/appel) | §5 |
| **théorie opérateur** (op custom non capturé) | **RÉFUTÉE** en l'état, avec un noyau de vérité conservé : la capture agit (7.8× sur ce bras), la trace ne montre **aucun** régime eager, et le déficit est du **temps GPU par noyau** | §6 |

**Ce qui coûte les 17 % manquants à c=1** : le chemin MoE W4A8 coûte **4.41
ms/pas** là où le Triton BF16 qu'il remplace coûte **1.79**. Décomposition
mesurée des **+2.61 ms** : **+1.40 ms de plomberie autour du GEMM**
(`act_quant` 0.66, `schedule` 0.40, `hist` 0.17, `scatter` 0.17), **+1.14 ms de
GEMM int4 inefficace** (4× moins d'octets, 1.85× plus de temps), **+0.52 ms de
taxes du wrapper** (2 `hipMemset` 0.35 + casts bf16↔fp32 0.18), **−0.44 ms** que
le W4A8 économise en fusionnant silu-mul + reduce dans ses épilogues.

## 1. Ce qui est réellement exécuté (Q1)

Trace c=1, bras W4A8, 384 pas de decode (`evidence/profile/decode-1/`,
`analysis.json`) :

```
moe_gemm_w4a8_kernel<16, 1, 4, 64, 0>   x39.7/pas   43.9 us/appel   gemm1, fused EPI1
moe_gemm_w4a8_kernel<16, 2, 4, 64, 0>   x39.7/pas   18.7 us/appel   gemm2, fused EPI2
moe_act_quant_kernel                    x40.0/pas   16.8 us/appel
moe_schedule_kernel                     x40.0/pas    9.1 us/appel
moe_hist_kernel                         x40.0/pas    4.2 us/appel
moe_scatter_kernel                      x40.0/pas    4.2 us/appel
```

- **39.7 appels/pas ≈ 40 layers** : un appel d'op par couche MoE. Le 39.7 (et
  non 40.0) vient des 3 pas de préfill parmi les 387 de la fenêtre, qui prennent
  le pipeline « separate ».
- Les templates `<16, 1, 4, 64, 0>` / `<16, 2, 4, 64, 0>` **prouvent la
  géométrie résolue** : `BM=16, WAVES=4, BK=64, MODE=0, fused` — la bande où la
  campagne a mesuré le 2.62×. Le chemin exécuté est bien celui du gain annoncé.
- **Le noyau remplacé disparaît** : BF16 `fused_moe_kernel` **1.351 ms/pas**
  (x80 = 2 GEMM/layer) → W4A8 **0.000**. `moe_sum_vec_kernel` (0.226) et
  `act_and_mul_kernel` (0.210) disparaissent aussi (fusionnés dans les épilogues).
  Aucune branche morte, aucune régression silencieuse : c'est un **remplacement**.
- **Le routeur est inchangé** : `topkGating<8,256,...>` x40/pas dans les deux bras
  (0.698 vs 0.689 ms/pas). L'écart ne vient pas du routage.
- Les noyaux du pipeline « separate » (`<64,0,8,64,2>`, `moe_silu_mul_quant`,
  `moe_reduce_kernel`) n'apparaissent qu'à **0.6 appel/pas** en decode c=1 (les
  pas de préfill) : à c=1 le serving est sur le chemin **fused**.

## 2. Décomposition d'un pas de decode c=1 (Q2)

Clocks verrouillés, fenêtre = les 3 requêtes séquentielles de 128 tokens
(`evidence/profile/decode-1/`). ms par pas :

| | BF16 | W4A8 | Δ |
|---|---|---|---|
| **référence hors profiler (aiperf F1, même session)** | **94.82 tok/s** = 10.55 ms/pas | **79.40 tok/s** = 12.59 ms/pas | **+2.05** |
| **total noyaux (trace, 2 rangs)** | **16.17** | **18.10** | **+1.93** |
| chronologie un rang : mur | 19.96 | 19.76 | −0.20 |
| ↳ trous (un rang) | 3.78 (19.0 %) | 1.67 (8.5 %) | −2.11 |
| dispatches/pas | 1461 | 1693 | +232 |
| ↳ **chemin MoE** (§2.1) | **1.79** | **4.41** | **+2.61** |
| ↳ all-reduce TP `cross_device_reduce_1stage` | 4.91 (x82) | 3.90 (x82) | −1.01 |
| ↳ GEMM denses `wvSplitK_hf_sml` | 4.24 | 4.35 | +0.11 |
| ↳ attention `_qsa_sparse_paged_gqa_splitk` (x10) | 0.53 | 0.55 | +0.02 |
| ↳ routeur `topkGating` | 0.70 | 0.69 | −0.01 |
| ↳ normalisation (noyau différent, §4) | 0.13 | 0.27 | +0.14 |

Le Δ noyau de la trace (**+1.93**) et le Δ du pas hors profiler (**+2.05**) sont
d'accord à 6 % : la trace n'invente pas l'écart, elle le range. La reproduction
du SPEED-REPORT est exacte (96.50 / 80.39 → 94.82 / 79.40 dans cette session).

**Reproductibilité** : la session `mix-2`, autre jour/session, autres fenêtres
(découpage par les trous de 12 s, comptage de pas par `count(moe_hist)/40`),
redonne **1.78 vs 4.40 ms/pas** de MoE et 43.9 vs 44.1 µs/appel de gemm1 —
**<1 % d'écart**. C'est la partie stable de la mesure.

### 2.1 Le chemin MoE, ligne à ligne

| noyau | BF16 ms/pas | W4A8 ms/pas |
|---|---|---|
| `fused_moe_kernel` (GEMM1+GEMM2 en 2 lancements) | 1.351 | — |
| `moe_gemm_w4a8_kernel<16,1,4,64,0>` (GEMM1) | — | 1.746 |
| `moe_gemm_w4a8_kernel<16,2,4,64,0>` (GEMM2) | — | 0.741 |
| `moe_sum_vec_kernel` (réduction top-k) | 0.226 | — |
| `act_and_mul_kernel` (silu-mul) | 0.210 | — |
| `moe_act_quant_kernel` | — | 0.671 |
| `moe_schedule_kernel` | — | 0.363 |
| `moe_hist_kernel` | — | 0.170 |
| `moe_scatter_kernel` | — | 0.170 |
| `moe_align_block_size` + `count_and_sort` | 0.005 | — |
| `__amd_rocclr_fillBufferUnAligned` (2 memsets/layer) | — | 0.346 |
| casts `bfloat16_copy_kernel` (bf16→fp32 entrée, fp32→bf16 sortie) | 0.005 | 0.178 |
| **total** | **1.79** | **4.41** |

Par couche (`/40`) : BF16 **45 µs**, W4A8 **110 µs**.

- **GEMM** : 33.8 µs/layer (BF16) contre 62.6 (W4A8). L'int4 est **1.85× plus
  lent** en déplaçant **4× moins d'octets** — 6.3 Mo/layer contre 25.2 Mo/layer
  (poids des 8 experts activés, shard TP=2). Débit effectif : **~100 Go/s pour
  l'int4 contre ~745 Go/s pour le bf16** (pic MI210 1.6 To/s), soit **6 % du pic
  contre 46 %**. Le noyau int4 n'est ni bandwidth- ni compute-bound : il est
  **occupancy/overhead-bound** à M=1 (`BM=16`, 264 blocs balayés par expert pour
  8 experts réels sur 256).
- **Plomberie** : 35 µs/layer (`act_quant` 16.8 + `schedule` 9.1 + `hist` 4.2 +
  `scatter` 4.2) que le BF16 n'a pas (son align/sort coûte 0.13 µs/layer).
- **Taxes du wrapper** : 13 µs/layer (2 `hipMemset` = 8.6 µs, casts = 4.4 µs).
- **Ce que le W4A8 économise** : silu-mul (5.3 µs/layer) et la réduction top-k
  (5.7 µs/layer), fusionnées dans ses épilogues → **−11 µs/layer**.

### 2.2 La part du MoE dans le pas

- BF16 : 1.79 / 16.17 = **11 %** du temps noyau ; 1.79 / 10.55 = **17 %** du pas.
- W4A8 : 4.41 / 18.10 = **24 %** du temps noyau ; 4.41 / 12.59 = **35 %** du pas.

À c=1 le MoE n'est donc pas un parent pauvre : c'est le poste qui a le plus
grossi, et un kernel « 2.6× plus rapide » n'aurait de toute façon pas pu donner
1.2× — mais le kernel réellement exécuté est **2.5× plus lent** que le chemin
BF16 qu'il remplace, pas plus rapide.

## 3. Distance to target (c=1)

Cible opérateur : **≥ 1.0× vs BF16**. Déficit hors profiler : 12.59 − 10.55 =
**2.05 ms/pas** à retirer (17 %). La trace dit où ils sont et ce que chaque
levier rend :

| levier | ms/pas | pas restant / ratio | faisabilité |
|---|---|---|---|
| **(L1)** taxes du wrapper : 2 `hipMemset` (0.346) + cast d'entrée bf16→fp32 + cast de sortie fp32→bf16 (0.178) | **0.52** (25 % de Δ) | 12.07 ms → 0.87× | ~10 lignes : lire `x` en bf16 dans `moe_act_quant_kernel`, écrire la sortie dans son dtype, supprimer `out_f32` et les deux memsets |
| **(L2)** `act_quant` + `schedule` + `hist` + `scatter` (4 noyaux, 3 passes sur `total = M*topk`) | **1.40** (68 %) | 10.67 ms → **0.99×** | fusion en un noyau de préparation ; à M=1 il y a 8 éléments à trier — le coût est de la **latence de lancement**, pas du travail |
| **(L3)** GEMM int4 à M=1 (1.85× plus lent que le GEMM bf16) | **1.14** (56 %) | 9.53 ms → **1.11×** | travail kernel : tuilage M=1, éviter le balayage des 264 blocs vides, occupancy |
| **L1+L2** | **1.92** | 10.67 ms → **0.99×** | |
| **L1+L2+L3** | **3.06** | 9.53 ms → **1.11×** | |

**Équilibre** : les deux leviers « plomberie » (L1+L2 = **1.92 ms/pas**, 94 % de
Δ) amènent à **0.99×** — la cible à 0.03 ms près — **sans toucher au kernel**.
Ils ne changent ni tuilage ni précision : ils suppriment des lancements et deux
copies de dtype. Le levier kernel (L3) est ce qui donne la marge **au-delà** de
1.0×.

Les colonnes ne somment pas à Δ : la trace attribue **+2.61** au chemin MoE
quand le Δ total mesuré est **+2.05**. L'écart (**−0.56**) n'est pas réparti à
la main :
- **−1.01** sur `cross_device_reduce_1stage` — **même 82 appels/pas, mêmes
  tenseurs**, 59.8 µs/appel (BF16) contre 47.5 (W4A8). **NON EXPLIQUÉ**, et
  **instable entre sessions** : dans `mix-2` la même comparaison donne
  2.64 contre 2.89 ms/pas (signe **inverse**). À traiter comme du bruit de
  co-résidence sous profileur, pas comme un effet du checkpoint.
- **+0.14** sur le chemin de normalisation, qui n'est pas le même noyau selon le
  bras (§4).
- le reste est du sous-comptage (<10 µs/pas).

### 3.1 Pourquoi le ratio standalone ne pouvait pas se transporter

Trois différences, toutes mesurées ici :

1. **La baseline n'est pas la même.** Le 2.62× était contre le **W8A8 Triton**
   (0.4954 ms à M=1, PERF-P2B §8.1). En serving, la baseline est le **Triton
   BF16** : 33.8 µs/layer de GEMM, mesuré dans le pas. Le W8A8 de la campagne est
   donc **14× plus lent** que le BF16 que le serving affronte réellement.
2. **La géométrie n'est pas la même.** Le banc de campagne aligne à
   `BLOCK_M=64` (« ours: 512 rows computed at M=1 (BLOCK_M=64) », BENCH-REPORT
   §2) ; le serving exécute **`BM=16, fused`** (`<16,1,4,64,0>` dans la trace).
3. **Le protocole n'est pas le même.** Microbench de cette session, **même
   wheel**, même M=1, shapes TP=2 (`evidence/profile/mix-2/op_microbench-tp2.json`) :

   | protocole | ms/appel | rapport |
   |---|---|---|
   | amorti (ce que voit un pas capturé) | **0.0912** | 1.0× |
   | sync-par-rep (harnais à événements par rep) | 0.1455 | 1.6× |
   | L2 flush 256 Mo entre appels (caches froids) | 0.2864 | 3.1× |

   Le 0.189 ms du §8.1 tombe dans cette fourchette. **Et la géométrie TP=2 n'est
   pas le problème** : à protocole égal, les shapes TP=2 (I_local=256) sont
   **13 % plus rapides** que celles du banc (I=512) — 0.0912 contre 0.1049 ms en
   amorti, 0.1455 contre 0.1519 en sync-par-rep. Le levier « géométrie TP=2 »
   est donc **écarté** ; ce qui reste sur la table est la plomberie (L2) et
   l'efficacité du GEMM à M=1 (L3).

## 4. Trous, lancements, chemin de normalisation (Q4)

- **Trous** : W4A8 **1.67 ms/pas** (8.5 %), BF16 **3.78** (19.0 %). Le chemin
  W4A8 a **moins** de trous que le BF16, pas plus. Les **232 dispatches
  supplémentaires** par pas sont du travail noyau (6 noyaux/layer au lieu de 5),
  pas des bulles.
- **Trous > 100 µs/pas** : 7.1 (W4A8, 1.56 ms) contre 9.7 (BF16, 3.36 ms),
  médiane 159 µs contre 146 µs. Les deux bras sont dans le même régime.
- **La normalisation ne tourne pas dans le même noyau** : BF16
  `layer_norm_fwd_kernel` (0.125 ms/pas) ; W4A8
  `triton_per_fused__to_copy_mean_pow_0` (0.140) +
  `triton_poi_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_sigmoid_view_1`
  (0.128) = 0.268 ms/pas. **+0.14 ms/pas** au détriment du W4A8, cohérent avec
  `-cc.pass_config.fuse_norm_quant=True` qui n'a rien à fusionner quand l'entrée
  du MoE est un tenseur int4 packé. C'est un chemin de compilation différent,
  pas le kernel MoE.

## 5. Préfill (Q5)

Session `mix-2`, `--performance-mode throughput`, **une** requête froide de
93 628 tokens (le prompt réel, lu dans `usage`), découpée par le moteur en
**23 chunks de 4096**. ms **par chunk** :

| | BF16 | W4A8 | Δ |
|---|---|---|---|
| mur un rang | 547.88 | 560.11 | +12.2 (+2.2 %) |
| **total noyaux (2 rangs)** | **409.67** | **448.75** | **+39.1 (+9.5 %)** |
| ↳ **MoE** | **76.69** | **116.83** | **+40.1** |
| ↳ attention (QSA + GDN) | 107.92 | 107.85 | −0.1 |
| ↳ GEMM denses | 114.74 | 116.23 | +1.5 |
| ↳ collectifs | 48.32 | 49.31 | +1.0 |
| ↳ reste (normes, gate-mix, elementwise) | 61.99 | 58.51 | −3.5 |

- **Le déficit préfill est le MoE, à 103 %** : +40.1 ms/chunk de MoE pour
  **+39.1** de total. Le reste du pas est à parité.
- Préfill prend le pipeline **separate**, `BM=64` :
  `moe_gemm_w4a8_kernel<64, 0, 8, 64, 2>` **0.935 ms/appel** contre
  `fused_moe_kernel` **0.684 ms/appel** pour le BF16 → **1.37× plus lent par
  appel en déplaçant 4× moins d'octets**. La règle M-aware envoie bien le préfill
  sur la branche `separate+MODE2+BM64`, celle où la campagne perdait déjà
  (0.54× à M=16384, PERF-P2B §8.1).
- La plomberie du chemin separate coûte **21.4 ms/chunk** (`moe_reduce_kernel`
  12.1 + `moe_silu_mul_quant` 5.7 + `moe_act_quant` 3.6) contre **10.4** côté
  BF16 (`moe_sum_vec` 5.9 + `act_and_mul` 3.5 + `align` 1.0) : **+11 ms/chunk**.
- Le TTFT suit : 12.80 s (BF16) contre 13.09 s (W4A8), **+2.2 %** — cohérent avec
  les 0.91× du SPEED-REPORT à 131k ; le +9.5 % de temps noyau est en partie
  masqué par des trous moins nombreux côté W4A8 sous profileur.
- **Conséquence pour la cible** : en préfill le levier L1+L2 ne suffit pas à
  elle seule (le GEMM `BM=64` pèse plus lourd), mais il retire déjà les ~5 ms de
  casts/memsets par chunk ; le gros du travail est le **GEMM int4 en `BM=64`**,
  qui est 1.37× plus lent que le bf16 pour un quart des octets.

## 6. La théorie CUDA-graph de l'opérateur

Formulation testée : « sous `FULL_DECODE_ONLY`, l'op custom
`moe_w4a8_moe_gfx90a` n'est pas réellement capturé — repli eager silencieux,
capture cassée en morceaux, ou op non capturable ».

**Verdict : RÉFUTÉE en l'état, remplacée par une cause mesurée.**

1. **Les logs de capture sont identiques** : 44 graphes en interactivity dans
   les deux bras (`Capturing CUDA graphs (FULL): 0/44`,
   `evidence/speed/ab-1/serve-*-interactivity.log.txt:162`), 19 en throughput,
   `Graph capturing finished in 15 s, took 0.57 GiB` (W4A8) contre 13 s /
   0.42 GiB (BF16). Aucun warning de repli propre au W4A8 : les seules lignes
   « falling back » des deux logs sont `queue-intercept … system-memory ring`
   (rocprof-sdk, présent dans **les deux** bras) et `GELU tanh → none` (les deux).
2. **La capture agit massivement sur ce bras** : eager archivé (§10 du
   SPEED-REPORT) 9.31 tok/s → **80.39** sous graphes, **8.6×**. Si l'op n'était
   pas capturé, eager et graphes donneraient le même débit.
3. **A/B même build, même session, W4A8, `-cc.cudagraph_mode=none` contre
   `FULL_DECODE_ONLY`** (diagnostic, **jamais** cité comme chiffre de perf) :
   c=1 **9.89–10.46 tok/s** sans graphes contre **79.40** avec → **7.8×** ;
   c=8 **7.03–8.09 tok/s/user** contre **40.55** → **5.1×**. La capture est donc
   le mode de fonctionnement dominant, et elle fonctionne.
4. **La trace ne montre aucun régime eager** côté W4A8 : 1.67 ms/pas de trous
   (**moins** que BF16), 7.1 trous > 100 µs (**moins** que BF16), médiane de trou
   identique, et **tous** les noyaux du chemin MoE présents une fois par couche
   avec des durées stables.
5. **Ce qui reste, et que la trace mesure** : le bras W4A8 profite **moins** de
   la capture (7.8–8.6× contre 10.9× pour le BF16) parce que son pas contient
   **2.4× plus de temps noyau MoE** et **+232 dispatches** à rejouer — pas parce
   que la capture échoue. La capture n'est pas cassée : elle est **moins
   payante** sur un pas plus chargé.

Le corollaire de l'observation eager (le W4A8 **gagne** en eager : 9.46 vs
8.89 tok/s/user) est donc bien expliqué : en eager le pas est borné par le CPU
(106–113 ms/pas dans les deux bras, identiques), ce qui masque la différence de
temps GPU. Sous graphes, le pas devient borné par le GPU, et c'est là que le
chemin MoE W4A8 coûte +2.6 ms/pas.

## 7. Le c=8 : le 0.78× ne se reproduit pas, et la trace dit pourquoi

Session `mix-2`, fenêtre c=8 (8 requêtes × 96 tokens), 98 pas, découpage par les
trous de 12 s, pas comptés par `count(moe_hist)/40` :

| | BF16 | W4A8 |
|---|---|---|
| **référence hors profiler (aiperf F2a, même session)** | **265.13 tok/s** | **266.01 tok/s** — **parité** |
| total noyaux (2 rangs) | 32.99 | 34.33 (+4 %) |
| trous (un rang) | 28.74 (46.6 %) | 13.64 (28.4 %) |
| MoE decode (hors pas de préfill) | ~7.0 | ~5.4 |
| `fused_moe_kernel` (BF16) | 6.47 ms/pas, 80.6 µs/appel | — |
| `moe_gemm_w4a8<16,1,4,64,0>` | — | 2.53 ms/pas, 65.1 µs/appel |

- **Le 0.78× du SPEED-REPORT ne se reproduit pas** : cette session mesure la
  parité (265.13 vs 266.01), comme le §9.2 du rapport l'annonçait déjà (ITL p50
  à parité, déficit produit par une queue bimodale).
- La trace explique pourquoi : à M=8 le GEMM int4 **scale** (43.9 → 65.1 µs/appel
  contre 16.9 → 80.6 pour le bf16, qui se dégrade 4.8×). Le MoE cesse d'être un
  handicap à c=8 et devient un **léger avantage** (~−1.6 ms/pas), tandis que le
  reste du pas est à parité (+4 % de temps noyau, dans le bruit du profileur).
- Les noyaux `<64,0,8,64,2>` (1.6 appel/pas) et `moe_reduce_kernel` présents
  dans cette fenêtre sont **les préfills des 8 requêtes**, pas du decode : ils
  sont exclus des chiffres MoE ci-dessus.

## 8. Reproduire

```bash
# 1. rendu + soumission (le harness réutilisé du SPEED-REPORT)
tools/rebase-prep/w4a8-qwen4/submit_speed_session.sh \
  tools/rebase-prep/w4a8-qwen4/sessions/qwen4-prof-decode-2.toml   # decode c=1
tools/rebase-prep/w4a8-qwen4/submit_speed_session.sh \
  tools/rebase-prep/w4a8-qwen4/sessions/qwen4-prof-mix-2.toml      # c=8 + préfill + eager
# 2. récupération des traces (hors les logs de serve de plusieurs Go)
rsync -a --exclude 'serve-*-prof.log' --exclude 'gpu-sample.txt' \
  aragorn:/srv/gpu-test-sessions/gpu-test-qwen4-prof-decode-2/ \
  tools/rebase-prep/w4a8-qwen4/evidence/profile/decode-1/
# 3. les traces brutes (1.3 Go de CSV) vivent hors du dépôt :
#    ~/.local/share/w4a8-qwen4-profile-evidence/  (voir evidence/profile/README.md)
# 4. analyse (fenêtres de decode depuis les marks CLOCK_MONOTONIC du client)
python3 tools/rebase-prep/w4a8-qwen4/analyze_profile.py \
  tools/rebase-prep/w4a8-qwen4/evidence/profile/decode-1 \
  --json tools/rebase-prep/w4a8-qwen4/evidence/profile/decode-1/analysis.json
```

Pièges rencontrés, pour la session suivante :

- **La file `gpu-test` compte le CPU du sidecar** : `cpu = "30"` (quota 32),
  sinon le workload reste `Pending`
  (`insufficient quota for cpu … 32050m > 32`).
- **`rocprofv3` + SIGTERM = tempête de logs** : son handler écrit
  `rocprofv3 caught signal 15` en boucle et a produit **4.5 Go** de log de serve.
  `stop_serve` envoie SIGTERM puis SIGKILL ; les CSV restent complets (flush
  continu), et ils sont exclus du rsync.
- **Le canary de 5 s** (`rocprof-canary.txt`) choisit la forme d'invocation avant
  de payer 5 min de chargement : `%p` n'est pas supporté ici, les deux rangs
  écrivent dans **le même CSV** (lignes entrelacées, dont des lignes tronquées —
  l'analyseur ne garde que les agents `Agent N`).
- **`import vllm` ne charge pas `libvllm_rocm_C`** :
  `torch.ops._rocm_C.moe_w4a8_moe_gfx90a` lève `AttributeError` tant que
  `vllm._custom_ops` n'est pas importé.
- **Un client de charge par serve, un nom de log par client** : deux runs de
  client dans le même serve écrasent le même fichier (c'est pourquoi le c=8 de
  `mix-2` est découpé par les trous et non par les marks).
- `set -u` + `echo "...TP$TP_RC=$?"` tue le shell (`TP_RC` non liée) : une
  session perdue, gardée en evidence (`gpu-test-qwen4-prof-mix-1`).

## Glossaire

- **`act_quant` / `moe_act_quant_kernel`** — quantification dynamique int8 par
  token des activations en entrée du GEMM int4 (scale = max|x|/127).
- **all-reduce TP (`cross_device_reduce_1stage`)** — réduction inter-GPU de vLLM,
  82 appels/pas, le plus gros poste du pas c=1 dans les deux bras.
- **BF16** — bras de référence, checkpoint non quantifié
  (`/srv/models/Qwen4-35B-A3B`).
- **BM / WAVES / BK / MODE / EPI** — paramètres de tuilage du kernel vendored :
  bloc de lignes (16 en decode, 64 en préfill), vagues, bloc-K (64), mode
  d'atomics (0 = f32 natif, 2 = réduction séparée), variante d'épilogue.
- **CLOCK_MONOTONIC** — horloge commune à `rocprofv3` (`Start_Timestamp`, ns) et
  au client de charge (marks, s) : c'est ce qui permet de découper la trace sans
  calibration.
- **chunk (préfill)** — bloc de `--max-num-batched-tokens 4096` tokens traité en
  un pas de préfill.
- **fused / separate** — les deux orchestrations du kernel vendored : « fused »
  (épilogues + atomics, bande M ≤ 512) et « separate » (intermédiaires fp32 +
  réduction), choisies par la règle M-aware interne.
- **GDN / QSA** — gated delta network (attention linéaire) et attention
  sparse-paged des 10 couches pleines
  (`_qsa_sparse_paged_gqa_splitk_kernel`, 10 appels/pas).
- **ITL / TTFT** — inter-token latency / time to first token.
- **MoE** — mixture of experts ; 8 experts activés sur 256 par token.
- **rocprofv3** — profileur externe ROCm (`--kernel-trace`), la règle du projet
  pour tout chiffre par noyau.
- **TP=2** — tensor parallel sur 2 GPU ; shapes MoE shardées
  (`I_local = 256`, `N1 = 512`, K de w2 = 256).
- **W4A8-int4** — poids int4 groupe 128, activations int8 dynamiques
  (`/srv/models/Qwen4-35B-A3B-W4A8`).
