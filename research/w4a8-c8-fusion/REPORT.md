# c=8 sur Qwen4-35B-A3B W4A8 gfx90a TP=2 — réduire le nombre de dispatches par fusion

Relevé de faits. Worktree `vllm-c8-fusion`, branche `c8-fusion-v1`, base
`origin/gfx90a` = `c37f716c68`. Qwen4-35B-A3B-W4A8, TP=2 sur 2×MI210
(`gfx90a`), Kueue `gpu-test`, horloges verrouillées (STABLE_PEAK, sclk 1700 /
mclk 1600 MHz, échantillonnées toutes les 5 s).

Modèle, lu dans `/srv/models/Qwen4-35B-A3B-W4A8/config.json` :
`num_hidden_layers` 40 (30 `linear_attention` + 10 `full_attention`),
`num_experts` 256, `num_experts_per_tok` 8, `hidden_size` 2048,
`moe_intermediate_size` 512, `hc_count` 4, `hc_lowrank` 256 ⇒
`hyper_hidden_size` 8192, `rms_norm_eps` 1e-6.

---

## 0. Verdict, d'abord

1. **La cible n°1 du brief est DÉJÀ livrée sur cette base, et le brief la compte
   comme reste à faire.** Le brief décrit `moe_act_quant` comme un noyau séparé
   entre gemm1 et gemm2 ; il n'existe pas sur `origin/gfx90a`. L'activation +
   quantification est **déjà dans l'épilogue de gemm1** (EPI 1) et le
   quantificateur d'entrée a été replié dans une seule launch de prep par
   `c372553ea5` (`total <= 64`). §2 le mesure et §3 le démontre noyau par noyau :
   `moe_act_quant_kernel`, `moe_hist_kernel`, `moe_schedule_kernel`,
   `moe_scatter_kernel` et `__amd_rocclr_fillBufferUnAligned` **ne sont pas dans
   le pas**. Le profil du brief (18,157 ms, 1 650 dispatches) est le **bras de
   contrôle** `VLLM_W4A8_FUSE_CHAIN=1`. Le pas livré : **1 445 dispatches**.
2. **La fusion que j'ai livrée ne s'exécute pas à c=8, et la cause est
   maintenant NOMMÉE, avec la preuve du compilateur lui-même.** Le noyau et l'op
   sont là, le numérique est **bit-identique** (0 élément différent sur
   1 536/1 792/2 048 à n = 6/7/8), l'op est dans le `.so` livré — mais le census
   montre `_hc_silu_kernel` **inchangé** entre les deux bras (7 128 launchs des
   deux côtés). La cause : **Dynamo trace le prédicat et décide la branche sur le
   batch du dummy profile run, pas sur celui du decode**. Le dump d'erreur du
   compilateur le prouve argument par argument : poids `(272, 8192)` bf16
   contigu, `use_combine=True`, `MergedColumnParallelLinear` +
   `ReplicatedLinear`, et **le seul motif de refus est `tokens outside the
   path-N band`** sur une taille symbolique (§5.5). C'est la « garde
   torch.compile rejouée », et elle est pire que rejouée : la branche est
   constant-foldée dans le graphe.
3. **Les deux remèdes essayés ne démarrent pas, et c'est un fait sur vLLM, pas
   sur la fusion** : `logger.info_once` dans la région tracée fait refuser
   `logging.Logger` par Dynamo, et `@torch.compiler.disable` produit un graph
   break que vLLM traite comme fatal (`RuntimeError: … Skip inlining
   torch.compiler.disable()d function`). Le moteur n'atteint jamais `/health`,
   donc **aucune mesure n'existe pour ces deux images** (§5.6). Le seul
   mécanisme qui reste est nommé : un opaque custom op avec fake impl, le motif
   que le même fichier emploie déjà.
   Et l'A/B de la nuit (les deux bras exécutant le même chemin) a quand même
   rendu un chiffre utile : **±1,2 % entre deux passes propres, −6,5 % sur une
   passe contaminée**, ce qui borne à ~2 % la taille d'un effet que deux passes
   peuvent résoudre.
4. **Les deux autres cibles butent sur une barrière identifiée et chiffrée** :
   les 40 + 40 launchs restantes de copies vivent dans des épilogues de GEMM que
   ce fork ne possède pas (`moe_gemm_w4a8_kernel` de gemm2, artefact vendored à
   gate sha256, dont l'EPI 2 n'a pas de variante « arrondi au dernier bloc » —
   seul le GEMV down l'a, bande M ≤ 4), et l'all-reduce + norme n'a **aucun**
   noyau qui prenne le combine à 3 voies + la Gemma RMSNorm groupée de Qwen4
   (§6).
5. **Le plafond de la fusion, chiffré** : sur 1 445 dispatchs/step, ~690
   appartiennent à des noyaux qui ne font **que** du plancher (4,52 ms/step), et
   ~1,81 ms/step en est récupérable par épilogue. Même en prenant tout, le pas
   tracé passe de 17,30 à ~15,5 ms, soit **~61 tok/s/user** — 70 demande
   encore −1,2 ms qui n'existent que dans des octets ou dans les deux gros
   buckets qui ont des owners séparés (§7).

---

## 1. Ce qui a été mesuré, et avec quoi

| élément | valeur |
|---|---|
| image du census (base, sans fusion) | `…/vllm-gfx90a:v0.31.1rc0-6842863e69-justai137` — `git diff 6842863e69..c37f716c68 -- csrc vllm` est vide, donc cette image **est** le code de la base |
| image de l'A/B (avec fusion) | `…/vllm-gfx90a:v0.31.1rc0-6fd22e6cff-justai139@sha256:4a7c477d…` |
| sessions | `c8-fusion-prof-1` (census de la base), `c8-fusion-hcab-2` (A/B + census par bras) |
| flag de service | le jeu approuvé verbatim, + `-cc.pass_config.fuse_norm_quant=True`, `-cc.cudagraph_mode=FULL_DECODE_ONLY`, `--performance-mode interactivity` ; env `VLLM_ROCM_DENSE_GEMM_PATH_N=1`, `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`, `HSA_ENABLE_IPC_MODE_LEGACY=0` |
| instrument A | `rocprofv3 --kernel-trace` lancé **parent** du serveur (l'attache ne marche pas dans cette image), une trace de vie entière, fenêtres de decode découpées à l'horloge monotone |
| instrument B | `tools/w4a8-c8-profile/` : client intra-pod (ITL mural) + analyseurs |
| instrument C | `tools/w4a8-c8-fusion/payload/opgate.py` — le gate numérique de l'op, une carte, sans serveur |
| instrument D (écrit ici) | `tools/w4a8-c8-fusion/payload/attribute_kernels.py` — croise un trace kineto (`torch.profiler` de vLLM, `with_stack` + `record_shapes`) noyau ↔ op ATen + forme. **Non utilisé cette nuit** : il exige la capture coupée (`cudagraph_mode=NONE`, qui n'est *pas* `--enforce-eager`), donc une session de plus ; il est prêt et c'est le prochain instrument. |
| concurrence GPU | aucune : mes deux sessions ont tourné seules (aucun pod GPU tiers sur le nœud pendant les fenêtres) |

**Le profileur gonfle le pas de ~5 % (p50) à 12 % (moyenne)** ; tous les
`ms/step` ci-dessous sont les durées noyau du pas tracé, et **les parts** sont la
partie robuste.

---

## 2. Le pas c=8 sur cette base, décomposé

Session `c8-fusion-prof-1`, image `justai137`, une trace rocprofv3 de vie
entière (`2444_kernel_trace.csv`, 489 331 lignes), fenêtre de decode.

**Le diviseur, d'abord, parce que c'est le piège de cet analyseur.**
`analyze_step.py --steps 30` dimensionne sa fenêtre sur l'ITL **moyen** puis
divise par 30. La fenêtre contient en réalité **36,4 pas de decode** :
`topkGating` est une launch par appel d'op MoE, et il y a un appel par couche MoE
(40) ⇒ 1 456 launches / 40 = 36,4. Ce diviseur fait tomber **tous** les noyaux
par couche sur des entiers (30,0 pour GDN, 40,0 pour le routeur, 10,0 pour QSA,
2,0 par couche pour chaque noyau du seam), ce qui est la preuve qu'il est le bon.
Le tableau est donc `imprimé × 30 / 36,4` ; les chiffres imprimés sont 1,213×
trop hauts.

Mural du pas : **17,30 ms p50 tracé** (client de la trace), **16,46 ms p50 /
17,81 ms moyen non profilé** (`client-base-c8.json`). Temps noyau **18,50
ms/step** (deux flux se chevauchent), **1 445 dispatchs/step**.

| bucket | ms/step | % | dispatchs/step |
|---|---:|---:|---:|
| dense linear (path N + hipBLASLt + `wvSplitK`) | **6,716** | 36,3 % | **525,0** |
| MoE op (gemm1 + gemm2 + routeur) | **4,283** | 23,1 % | 157,8 |
| attention (QSA + GDN + conv1d) | 3,454 | 18,7 % | 132,9 |
| **hyper-connexion seam** (`_hc_combine_norm`/`_silu`/`_gate_mix`) | **1,071** | 5,8 % | **242,1** |
| all-reduce custom (`cross_device_reduce_1stage`) | 0,817 | 4,4 % | 82,0 |
| copies/casts (`copyBuffer` 57, `sigmoid` 40, `bfloat16_copy` 39, …) | 0,661 | 3,6 % | 145,8 |
| MoE prep + GEMV (`moe_prep_decode` 40,0, `moe_gemv_up` 1,1) | 0,651 | 3,5 % | 44,2 |
| norm / petit elementwise | 0,648 | 3,5 % | 97,9 |
| other (`postprocess_mamba`, `_gumbel_sample`) | 0,103 | 0,6 % | 16,0 |
| RCCL (le all-gather des logits, 1/pas) | 0,097 | 0,5 % | 1,0 |
| **total** | **18,501** | | **1 444,7** |

### 2.1 Ce que la base a déjà retiré, noyau par noyau

Absents du pas de cette image : `moe_act_quant_kernel`, `moe_hist_kernel`,
`moe_schedule_kernel`, `moe_scatter_kernel`,
`__amd_rocclr_fillBufferUnAligned`. Présent : `moe_prep_decode_kernel` à **40,0
launchs/step** (0,539 ms).

C'est exactement la liste du brief : les 40 launchs de `moe_act_quant`, les 120 de
hist+schedule+scatter, et les 80 `fillBufferUnAligned` (deux `hipMemsetAsync` par
couche, ceux du prep **non** fusionné). **1 650 → 1 445 dispatchs/step, −205
launchs**, et le gain en temps est le chiffre mesuré de la vague :
**−2,0 ms/step, 49,30 → 54,74 tok/s/user** (`research/w4a8-c8-band/REPORT.md`
§5.1, A/B même pod).

### 2.2 Le seam, en noyaux

| noyau | ms/step | n/step | µs/appel |
|---|---:|---:|---:|
| `_hc_combine_norm_kernel` | 0,376 | 79,0 | 4,76 |
| **`_hc_silu_kernel`** | **0,363** | **81,0** | **4,48** |
| `_hc_gate_mix_kernel` | 0,327 | 81,0 | 4,04 |

Deux `GatedResidual` par couche × 40 = 80 calls de chacun ; le reste est la
couche MTP. `_hc_silu` traite **2 048 éléments** (`[8, 256]`) : 4,48 µs sont du
plancher pur.

### 2.3 Les copies, nommées

| noyau | ms/step | n/step | où |
|---|---:|---:|---|
| `__amd_rocclr_copyBuffer` | 0,215 | 57,0 | le write-back du finalize MoE, 40 sur 57 (§4.1) |
| `sigmoid_kernel_cuda` | 0,209 | 40,0 | `qwen3_moe.py:132`, la porte de l'expert partagé |
| `bfloat16_copy_kernel_cuda` | 0,177 | 38,9 | `moe_w4a8_gfx90a.cu:641` `out.copy_(acc)` |
| `elementwise_kernel_manual_unroll<nocast>` | 0,470 | 40,0 | `qwen3_moe.py:132`, le produit par la porte |
| `triton_poi_fused_mul_silu_slice_0` | 0,190 | 40,0 | l'act de l'expert partagé (déjà fusionné par Inductor) |

### 2.4 Ce qui n'a pas bougé, et pourquoi c'est rassurant

Le seam HC (1,071 ms / 242,1) et l'attention (3,454 / 132,9) tombent sur les
mêmes entiers que le profil de contrôle de la campagne : la bande prep ne les
touche pas, donc cette image reproduit bien l'état décrit, sur les buckets qu'elle
n'a pas modifiés. **L'all-reduce, lui, est plus rapide ici : 0,817 ms contre
1,136 ms** (1,183 imprimé chez eux, ramené au même diviseur) — la différence est
la co-tenancié : leur session tracée avait un job d'un autre agent démarré une
minute après le début de la trace ; la mienne a tourné seule.

---

## 3. Cible n°1 — déjà livrée : la preuve, noyau par noyau

Le code, sur la base :

* `csrc/rocm/moe_w4a8_gfx90a.cu:495` — `prep_fused = (chain & 2) && (E <= 256) && (total <= 64) && !separate`.
  À c=8 : `total = M × topk = 8 × 8 = 64`, `E = 256` ⇒ **vrai**. Les six
  launchs de l'ancienne prep (memset counts, hist, schedule, scatter, act_quant,
  memset accum) deviennent **une** launch `moe_prep_decode_kernel`.
* `csrc/rocm/moe_w4a8_gfx90a.cu:570` — le chemin fusionné lance gemm1 en **EPI 1** :
  l'épilogue écrit `y_q` (int8) et `d_ys32` (échelles par 32) et n'utilise pas
  `C`. Il n'existe donc **aucun** noyau d'activation entre gemm1 et gemm2 :
  `moe_silu_mul_quant_kernel` n'est lancé que dans le pipeline `separate`
  (`:600`), et `pick_pipeline_separate(M, total, E)` résout `fused` pour tout
  M ≤ 512.

Le census du dépôt le confirme côté moteur (`research/w4a8-c8-band/REPORT.md`
§5.3, `c8-census-1`) : sur une trace servie au défaut, **120 480**
`moe_prep_decode_kernel` + **4 880** `moe_act_quant_kernel` = **125 360** appels
MoE, exactement les 125 360 `topkGating` — 96,1 % des appels passent par la prep
fusionnée, les 4 880 restants sont les forwards de prefill (`total > 64`).

Rien à faire pour la cible n°1 ; le tableau du brief doit être relu comme le bras
`chain=1`.

---

## 4. Cible n°2 — copies et memsets : l'attribution

`research/w4a8-c8-fusion/COPY-MEMSET-ATTRIBUTION.md` (reconnaissance déléguée,
lecture seule). Elle a aussi établi la **correction de comptage** : la colonne
`n/step` du brief divise par 30 alors que la fenêtre couvre 31,24 pas, donc elle
surestime de 4,25 % (41,7 imprimé = 40,0 vrai : un par couche × 40 couches). Le
§2 ci-dessus pousse la correction plus loin (36,4 pas) parce qu'il compte les pas
par `topkGating` et non par la taille de fenêtre.

| noyau | vrai/step | site | arithmétique |
|---|---:|---|---|
| `fillBufferUnAligned` | 80 → **0** | `moe_w4a8_gfx90a.cu:516` + `:590` (les deux `hipMemsetAsync` du prep **non fusionné**) | 2 × 40, mangés par le prep fusionné |
| `bfloat16_copy_kernel_cuda` | 38,9 | `moe_w4a8_gfx90a.cu:641-642` `out.copy_(acc.view({M,K}))` | 1 × 40 |
| `elementwise_kernel_manual_unroll<nocast>` | 40,0 | `qwen3_moe.py:132` `F.sigmoid(gate(x)[0]) * out` | 1 × 40 |
| `__amd_rocclr_copyBuffer` | 57,0 | **le write-back du finalize MoE** (`topk_weight_and_reduce.py:74`), 40 sur 57 | 1 par appel MoE |

La preuve que `fillBuffer` est mort à c=8 est double : dans la même trace la
fenêtre c=1 montre `moe_prep_decode_kernel` **et zéro** `fillBuffer`, et le census
du §2.1 le confirme à c=8.

#### 4.1 `copyBuffer` : attribué, et mon raisonnement d'origine était faux

Le site, confirmé par lecture (pas par un rapport) :

* `vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py:74` —
  `TopKWeightAndReduceNoOP.apply` fait `output.copy_(fused_expert_output,
  non_blocking=True)` ;
* `vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py:62` —
  `class Gfx90aW4A8Int8Experts(TritonWNA16Experts)`, et
  `experts/triton_moe.py:262` rend `finalize_weight_and_reduce_impl() →
  TopKWeightAndReduceNoOP()` : **une copie par appel MoE, 40/pas**.

**Ce que ma §4 disait — « le compte est invariant à c=1 et c=8, donc ce ne sont
pas des copies d'activation » — ne tient pas** (le fait a été relevé par
`sub-429`) : une copie **une par couche** a un compte invariant *même si sa
taille suit M*. C'est le **compte** qui ne dépend pas de la concurrence, pas la
**taille**. Le discriminant correct est le **prédécesseur immédiat** de la copie,
et il est différent aux deux concurrences parce que `direct_out`
(`csrc/rocm/moe_w4a8_gfx90a.cu:641`) replie le cast bf16 quand le GEMV down sert
la forme :

| concurrence | dernier noyau du MoE | puis | copies |
|---|---|---|---:|
| c=8 (GEMM down) | `moe_gemm_w4a8_kernel<16,2,…>` écrit fp32 | `bfloat16_copy` (le cast), puis la copie | 3 197 |
| c≤4 (GEMV down) | `moe_gemv_down_out_kernel` (le cast est déjà fait) | la copie | 320 |

Relevé **indépendamment** dans la trace de mon bras de contrôle
(`pctl-6848.csv`, vie entière, `evidence/copy_predecessor.py` et
`evidence/copy-attribution.txt`) : 3 197 + 320 = **3 520** copies dont le
prédécesseur est un finaliseur de MoE, contre **3 240** appels MoE
(`moe_gemm_w4a8_kernel<16,2>` 2 920 + `moe_gemv_down_out_kernel` 320) — la
correspondance 1:1 que le raisonnement de `sub-429` prédit.

**Le remède est upstream et débranché**, pas un contournement :
`vllm/model_executor/layers/fused_moe/modular_kernel.py:1520-1531` aliase le
buffer de sortie quand formes/dtype/contiguïté coincident — ce qui **supprime la
copie** — mais sur ROCm la condition est
`rocm_aiter_ops.is_fused_moe_enabled()`, c'est-à-dire **AITER, éteint sur
gfx90a**, alors que la propriété qui rend la copie inutile est que **le finalize
est NO-OP**. Le commentaire upstream le dit mot pour mot : « *This eliminates
~94 % of `__amd_rocclr_copyBuffer` events (Copy 2 of the double-copy MoE
write-back path)* ». Patch de 10 lignes, switch `VLLM_MOE_OUTPUT_ALIAS`
(défaut ON), commit `056e421556` de `sub-429` dans `vllm-c8-harvest`, **0,203 ms
attendus sans un seul nouveau noyau** — une trouvaille de la même famille que
l'alias, pas de la fusion.

**Verdicts.** `fillBuffer` : éliminé, déjà livré. `bfloat16_copy` : fusable dans
l'épilogue EPI 2 de gemm2 — mais gemm2 est `moe_gemm_w4a8_kernel`, artefact
sha256 de la campagne, et l'épilogue qui arrondit n'est instantié que pour le
**GEMV down** (`moe_gemv_down_out_kernel`, W1b) dont la bande s'arrête à M ≤ 4 par
une mesure de débit. `nocast` + `sigmoid` : fusables **dans l'épilogue de path N**
de `shared_expert.down` (`(2048, 256)` est dans `_PATH_N_SHAPES`) — c'est la
**même** modification que celle du §5, un point d'appel de plus, pas une seconde
fusion. `copyBuffer` : attribué au write-back du finalize MoE (§4.1) ; la reconnaissance
avait éliminé les mauvais candidats un par un (chaque `.contiguous()`, les paires
`fill_`/`copy_` de QSA, la voie QSA entière, `rocm_unquantized_gemm_impl`) et
s'était arrêtée sur « non attribué » — c'est le site upstream qui le nomme, pas
l'élimination. Ce qui reste non attribué dans cette famille : le groupe dominant
de la trace, `FillFunctor<bf16> → copyBuffer` (31 408 événements sur la vie
entière, 3,60 µs), qui est un **autre** groupe.

---

## 5. Cible n°3 — le seam hyper-connexion : la fusion livrée, et pourquoi elle ne tire pas

### 5.1 Le besoin, et le mécanisme existant étendu

Par bloc (`GatedResidual.combine_and_mix` / `.mix`), la chaîne est

```
combine_norm(xn)  →  inject: xn @ w_down_inject  →  silu(lowrank)  →  up: lowrank @ w_up  →  gate_mix(xn, gate)
     noyau 1             path N (notre kernel)          noyau 2            path N              noyau 3
```

`_hc_silu` ne peut pas se fondre ailleurs : il est entre deux GEMM. Mais **le
GEMM qui le produit est path N**, dont nous possédons le store. La fusion n'est
donc pas un noyau neuf : c'est **un épilogue de plus dans le store qui existe
déjà**, exactement la forme que W1b avait déjà donnée au GEMV down
(`moe_gemv_down_out_kernel` arrondit en bf16 dans la dernière launch).

Ce qui est écrit (`csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip:107-131`) :

```c
struct DgEpi { bfu16* lo; int silu_cols; float silu_inv; };

__device__ __forceinline__ void dg_store(const DgEpi& e, bfu16* Y, int M, int tok,
                                         int r, float v) {
  if (e.lo != nullptr && r < e.silu_cols) {
    const float x = bf2f(f2bf(v)) * e.silu_inv;   // round the projection FIRST
    e.lo[(size_t)tok * e.silu_cols + r] = f2bf(x * (1.f / (1.f + expf(-x))));
    return;
  }
  Y[(size_t)tok * M + r] = f2bf(v);
}
```

et les **deux** sites d'écriture de path N l'appellent (le `nks == 1` et le
« dernier bloc arrivé » du split-K), ce qui rend la fusion indépendante du
split-K. `e.lo == nullptr` reproduit le store d'origine octet pour octet, donc la
route des 444 familles dense ne change pas.

L'appel, côté modèle (`vllm/models/qwen4_exp/amd/hyperconnection.py`) : un helper
`_down_and_activate(xn)` qui **remplace le bloc dupliqué** de `mix()` et de
`combine_and_mix()` (deux copies du même code avant) et retombe sur la chaîne à
deux launchs dès qu'une condition manque. L'op est
`_rocm_C::dense_gemm_bf16_gfx90a_hc_silu(out, lowrank_out, x, w, cols, div)`.

### 5.2 Les gardes

* **l'artefact** : le nom de l'op lié est dans le `_rocm_C.abi3.so` de l'image
  livrée — **11** occurrences, contre **6** pour l'op préexistant et **0** pour un
  nom absent (le contrôle qui discrimine),
  `evidence-6fd22e6cff/fused-op-in-artifact.txt` ;
* **le refus** : `dense_gemm_bf16_launch_n_epi` prend path N **seulement** ; une
  forme que path N ne couvre pas (`K % 16 != 0`) **lève** au lieu de retomber sur
  un chemin qui ignorerait `epi` ;
* **le pool split-K** : la dégradation en no-split-K est silencieuse ; le
  préchauffage est donc fait dans `process_weights_after_loading`, avec les
  autres formes path N (`[272,8192]` demande 38 912 B / 18 compteurs, lu dans le
  log du serveur) ;
* **le switch** : `VLLM_QWEN4_HC_FUSED_INJECT=0` restaure la chaîne à deux
  launchs, donc une seule image sert les deux bras. Le défaut est `1` ; il est
  aujourd'hui **sans effet** puisque la sélection ne passe pas (§5.4).

### 5.3 Le numérique et l'A/B

**Gate numérique — PASS, et bit-identique** (`opgate.py`, une carte, poids et
activations aléatoires, `[n, 256] @ [272, 8192]`), c'est-à-dire **mieux** que le
« ≤ 1 ULP » demandé :

| n | moitié projection (`out[:, 256:]`) | moitié activée (`lowrank`) |
|---|---|---|
| 6 | bit-identique, 0 ULP | **0** élément différent / 1 536 |
| 7 | bit-identique, 0 ULP | **0** / 1 792 |
| 8 | bit-identique, 0 ULP | **0** / 2 048 |

et la forme refusée : `dense_gemm_bf16_gfx90a_hc_silu: path N refused (n=6,
M=272, K=8184)` — elle lève, elle ne renvoie pas une ligne non activée.

**A/B — et les deux bras exécutent le même chemin** (§5.4), donc ce tableau
mesure la **forme**, pas la fusion. aiperf 0.14.0, F2a (c=8, isl 1024, osl 256,
concurrency 8, 32 requêtes, 8 warmups) et F1 (c=1), même pod, bras dos à dos :

| bras | passe | tok/s/user avg (p50) | ITL avg (p50) ms |
|---|---|---:|---:|
| contrôle (`=0`) | 1 | 51,36 (50,79) | 19,621 (19,690) |
| contrôle | 2 | 51,65 (52,92) | 19,394 (18,898) |
| fusion | 1 | 52,37 (52,38) | 19,134 (19,100) |
| fusion | 2 | **48,31** (50,41) | **21,244** (19,835), p99 28,9 |
| contrôle, c=1 | 1 | 101,46 | 9,857 |
| fusion, c=1 | 1 | 100,52 | 9,948 |

Lecture : les passes propres d'un même bras s'écartent de 1,2 %, une passe du
bras « fusion » s'écarte de 6,5 % — et **aucun** écart entre bras n'est
significatif, ce qui est cohérent avec le census (le code déroulé est identique).
c=1 est neutre (−0,9 % entre bras, sous le bruit de passe). Le chiffre utile de ce
tableau est donc **la taille du bruit de la forme** : ~2,4 % sur une passe, ~8 %
sur une mauvaise. Un gain de 1,9 % ne se démontre pas avec cet échantillon.

**Batterie de dégénérescence** (`decprobe.py --mode stats`, TP=2, n = 1,2,4,6,7,8,
2 reps) : contrôle **14/16** à n=8, fusion **14/16** ; n=7 13/14 contre 14/14.
Identique dans les deux bras, et au niveau du défaut préexistant (une des
réponses fausses est `19*21 → 409`, la même dans les deux bras). La fusion
n'ajoute pas de dégénérescence.

### 5.4 LE CONSTAT : la sélection ne passe pas, et le census le prouve

Census `rocprofv3` des deux bras (même image, même pod, un seul environnement
d'écart), comptes de vie entière, deux rangs :

| noyau | contrôle (`=0`) | fusion (unset) |
|---|---:|---:|
| `_hc_silu_kernel` | 7 128 | **7 128** |
| `_hc_combine_norm_kernel` | 6 952 | 6 952 |
| `_hc_gate_mix_kernel` | 7 128 | 7 128 |
| `dense_gemm_n_kernel<1, 1, 2>` | 4 950 | 4 950 |
| `moe_prep_decode_kernel` | 1 680 | 1 680 |

**Identiques au launch près.** Si `_fused_inject` avait été vrai une seule fois,
`_hc_silu` aurait baissé. C'est donc une **branche morte au point de
fonctionnement**, et c'est le mode d'échec que la doctrine nomme : le noyau neuf
est là, l'ancien n'a pas disparu.

Hypothèses **éliminées** :

1. la variable d'environnement : le log de session imprime le switch à chaque
   serve et dit `switch=unset` pour les deux bras « fusion » — `_FUSED_INJECT`
   est vrai dans le processus du moteur ;
2. le code dans l'image : le `hyperconnection.py` **de l'image** contient
   `_FUSED_INJECT` (ligne 68), `_fused_inject` (307) et l'appel de l'op (298) —
   vérifié dans le conteneur ;
3. le poids et sa forme : le dispatcher lui-même journalise
   `weight [272,8192] routed at n=6..8`, donc `(272, 8192) ∈ _PATH_N_SHAPES` et
   `weight.shape[0] == 272` ;
4. le nombre de tokens côté MoE : il est 8 (`moe_prep_decode` = 40,0/pas, donc
   `total = 64`, et 38,9 gemm Contre 40 calls : le reste est la queue où des
   requêtes finissent et M ≤ 4).

Hypothèses **restantes, non départagées** :

* **`use_combine` ou les `isinstance` au runtime** — le module construit est bien
  `MergedColumnParallelLinear` + `ReplicatedLinear`, mais rien ne prouve que le
  loader ne substitue pas une sous-classe ;
* **l'artefact compilé** — `torch.compile` trace `_fused_inject(xn)` avec une
  forme symbolique ; si Dynamo a spécialisé la garde sur la forme de *prefill*
  (4096) et que la capture cudagraph rejoue le graphe sans re-vérifier, la branche
  `False` est cuite dans le graphe et le sera à jamais ;
* **le nombre de tokens du seam** — `xn` y est le batch complet (HC SP est gaté
  par `enable_hc_sp` / `use_sequence_parallel_moe`, aucun des deux n'est passé au
  serve), donc 8 ; mais ce n'est pas mesuré dans le pas.

### 5.5 LA CAUSE, nommée : c'est le compilateur, et il la donne lui-même

L'instrument a été posé (`logger.info_once` au premier refus **et** à la première
acceptation, avec `(xn, dtype, contiguïté, weight, dtype, contiguïté,
use_combine, type(down), type(up))`), l'image reconstruite (`justai140`), la
session lancée — et **le serveur est mort au démarrage**, sur

```
RuntimeError: Worker failed with error 'logging.Logger method not supported for
non-export cases
  Developer debug context: method: <Logger vllm.models.qwen4_exp.amd.hyperconnection
  (INFO)>.info_once, args: [ConstantVariable(str: 'HC fused inject declined: %s | %s'),
  ConstantVariable(str: 'tokens outside the path-N band'),
  StringFormatVariable('{}{:}{}{}…', [ConstantVariable(str: 'xn='),
  TupleVariable(length=2), ConstantVariable(str: ' '), ConstantVariable(str: 'torch.bfloat16'),
  ConstantVariable(str: ' contig='), ConstantVariable(str: 'True'),
  ConstantVariable(str: ' | w='), ConstantVariable(str: '(272, 8192) torch.bfloat16 contig=True'),
  ConstantVariable(str: ' | use_combine='), ConstantVariable(str: 'True'),
  ConstantVariable(str: ' | down='), ConstantVariable(str: 'MergedColumnParallelLinear'),
  ConstantVariable(str: ' up='), ConstantVariable(str: 'ReplicatedLinear')], {})]
```

Ce dump est le diagnostic complet, et il est **plus fort** que « la garde est
rejouée » : **Dynamo a tracé le prédicat et constant-foldé ses arguments dans le
graphe**. On y lit, valeurs à l'appui :

* `w = (272, 8192) torch.bfloat16 contig=True` → la forme est bien dans
  `_PATH_N_SHAPES`, le poids est bien bf16 et contigu ;
* `use_combine = True`, `down = MergedColumnParallelLinear`,
  `up = ReplicatedLinear` → les deux `isinstance` passent ;
* `xn = TupleVariable(length=2) torch.bfloat16 contig=True` → le tenseur
  d'entrée est bon ;
* **le seul motif de refus est `'tokens outside the path-N band'`**, et
  `TupleVariable(length=2)` dit que la taille est **symbolique** : le refus a été
  décidé sur le batch du *dummy profile run*, pas sur le batch de decode.

Donc la décision est prise **dans** le graphe compilé, une fois, sur une forme qui
n'est pas celle du decode, et la branche `declined` est ce que le graphe porte.
Le signe qui ne trompe pas : `logger` n'est pas supporté par Dynamo en mode
non-export — **donc Dynamo était bien en train de tracer cette fonction**. Les
quatre autres hypothèses du §5.4 sont éliminées par ce même dump.

**Le remède appliqué** (`b9c79b9e26`) : `@torch.compiler.disable` sur
`_down_and_activate`, c'est-à-dire la région que Dynamo ne trace pas, donc le
choix voit la forme **vivante** à chaque appel. C'est le mécanisme que
`vllm/third_party/flash_linear_attention/ops/chunk.py:145` utilise déjà pour un
choix de noyau du même genre. Et l'instrumentation est devenue gratuite : un
`logger.info` sous garde d'un `set` (`_HC_LOGGED`), pour qu'un bloc de decode
paie un lookup et pas une chaîne (le `logger.info_once` construisait ses
arguments à chaque appel, soit 80 f-strings par pas — de quoi manger la moitié
du signal dans un bras chronométré).

**Ce que cela vaut.** Kernel seul : 0,363 ms/step = 1,9 % du pas de 17,30 ms. En
serving, la suppression d'une launch dépendante vaut souvent plus que sa durée
(la vague prep a rendu −2,0 ms là où l'op isolé donnait −0,94 ms), donc **2 à 4 %**
est la fourchette à mesurer — §5.6.

### 5.6 Les deux remèdes, et pourquoi ils ne démarrent pas

Aucun des deux n'a produit de mesure : **le moteur est mort au démarrage** dans
les deux cas, sans jamais atteindre `/health`. Ce n'est donc pas « ça ne tire
pas », c'est « ça ne boote pas », et c'est un fait sur la politique de
compilation de vLLM, pas sur la fusion.

| image | remède | ce que le moteur a dit |
|---|---|---|
| `justai140` (`ae34f1bc39`) | `logger.info_once` dans `_down_and_activate` | `RuntimeError: Worker failed with error 'logging.Logger method not supported for non-export cases'` — Dynamo refuse de tracer un `logging.Logger` |
| `justai141` (`864c4e2f02`) | `@torch.compiler.disable` sur `_down_and_activate` | `RuntimeError: Worker failed with error 'Skip inlining torch.compiler.disable()d function … since it was wrapped with torch.compiler.disable'` (graph break gb0099) |

**vLLM considère un graph break comme fatal** (`core.py:1834` remonte l'erreur du
worker et tue le moteur). Un `torch.compiler.disable` dans le forward d'un modèle
compilé n'est donc pas un mécanisme disponible ici — et le `logger` non plus,
tant qu'il est dans une région tracée.

**Ce qui reste, et c'est le seul mécanisme correct** : un **opaque custom op avec
fake impl** (`direct_register_custom_op`), exactement le motif que le même
fichier emploie déjà pour `qwen4_exp_hc_two_stage_combine_and_mix` : il prend les
**poids** en tenseurs (pas les modules `Linear`), il a un `fake_impl` qui rend
les bonnes formes, et son corps Python s'exécute **eager avec les formes
vivantes**, sans graph break. Le prédicat de bande y est alors légal, et
l'instrumentation avec lui.

Le prix : la variante « deux launchs » doit rester **hors** de l'op (elle appelle
un module `Linear`), donc la décision se scinde en deux : les clauses **statiques**
(switch, `use_combine`, `isinstance`, dtype et forme du poids contre
`_PATH_N_SHAPES`) se résolvent une fois à `process_weights_after_loading` et
deviennent une constante Python — zéro break, zéro branche dynamique — et seule
la **bande de tokens** reste à évaluer, dans l'op opaque. C'est le design à
écrire, et il n'a pas été écrit cette nuit.

**Où on s'arrête, et pourquoi.** La mission dit : une branche morte bien
diagnostiquée vaut mieux qu'un troisième rebuild. Le diagnostic est complet et
autorise un design juste ; les deux implémentations essayées sont des impasses
*mesurées*, pas des hypothèses. Un troisième rebuild à l'aveugle produirait une
quatrième image et pas une mesure.

---

## 6. Cible n°4 — all-reduce + norme : le mécanisme existe, il n'est pas branchable ici

`research/w4a8-c8-fusion/ALLREDUCE-FUSION-RECON.md` (reconnaissance déléguée,
lecture seule). Inventaire de 10 implémentations, avec la réponse à la question
du brief — « le fork possède déjà un all-reduce à résidu/norm fusionné, c'est le
brancher » :

| implémentation | épilogue fusionné | gfx90a | Qwen4 l'utilise ? |
|---|---|---|---|
| vLLM custom AR 1/2-stage (`cross_device_reduce_1stage`) | **non** | oui | **oui**, 82,0 launchs/step |
| QuickReduce (`qr_all_reduce`) | non | oui | non (payload min 2 Mio, quantification `NONE`) |
| aiter `custom_fused_ar_rms` | oui (externe) | **non** — « AITER not built for gfx90a » | non |
| **fork Triton `ar_norm_quant.py`** | **oui** (add + RMSNorm + int8), **prouvé gfx90a** | oui | **non** — flag off, et **zéro site** |
| fork `moe_finalize_ar` | oui (RMSNorm simple) | oui | non — W4A16 seulement |
| minimax / MiniMax-M3 / FlashInfer | oui | **CUDA only** | non |
| monokernel Qwen4 | couche entière | **gfx950, TP=1** | non |

**La réponse est donc « à moitié »** : le transport et la géométrie de ring
existent et sont prouvés sur cette carte, mais **aucun noyau de l'arbre ne prend
un pointeur de pairs, une porte d'injection et `hc_count` flux** — et c'est ce
qu'est l'épilogue de Qwen4 : `_hc_combine_norm` fait un combine à 3 voies
(`res + block·2σ(inj)`) arrondi en bf16, puis une **Gemma RMSNorm groupée** sur
`hc_count·2048 = 8192`. Ni `fused_add_rms_norm`, ni la norme simple du
`finalize_ar`.

Le census de graphe du serveur le dit sans ambiguïté, dans le log de
`c8-fusion-prof-1` : `fusion site census (real graph, one-shot): ops={}
quant_call_forms={} int8_quant_candidates={}` — le pass AR+norm trouve **zéro**
site.

**Le prix, si on le veut** : 2 fichiers neufs du fork (le noyau Triton qui
réutilise `ArNormQuantComm`/`ring_geometry` **verbatim**, et le pass Inductor qui
apparie `all_reduce` + `qwen4_exp_hc_combine_norm`), puis 2 lignes dans
`vllm/compilation/passes/pass_manager.py:201-205` et un champ `PassConfig` dans
`vllm/config/compilation.py:280,361` + 4 dicts de `vllm/config/vllm.py` — les
deux derniers sont du cœur partagé. Gain attendu : ~80 launchs
(`_hc_combine_norm` avalé par l'AR) et ~0,35 ms, plus le round-trip HBM.
**Ce n'est pas une fusion de fenêtre : c'est une demi-journée avec un risque
réel** (le protocole de ring a ses propres pièges ; la recon a vérifié que
`VLLM_AR_NOSYNC=1` est faux par construction).

---

## 7. Le plancher de lancement : ce qui est récupérable, et ce qui ne l'est pas

1 445 dispatchs à 4,3 µs = **6,2 ms** des 18,5 ms de temps noyau. Compter ces
6,2 ms comme « du plancher » est le contresens que la campagne précédente avait
déjà identifié : une launch de GEMM dense à 9,5 µs **achète** son noyau.

Ce qui n'est **que** du plancher (aucun travail réel, ≤ 2 048 éléments/launch) :

| famille | ms/step | launchs/step |
|---|---:|---:|
| seam HC (`combine_norm` 0,376 + **`silu` 0,363** + `gate_mix` 0,327) | 1,071 | 242 |
| copies/casts (`copyBuffer` 0,215, `sigmoid` 0,209, `bfloat16_copy` 0,177, `nocast` 0,470, …) | 0,661 | 146 |
| norm / petit elementwise | 0,648 | 98 |
| prep MoE + GEMV | 0,651 | 44 |
| routeur + elementwise **dans** le bucket MoE (`topkGating` 0,438, `nocast` 0,470, `sigmoid` 0,209, `mul_silu` 0,190, `bfloat16_copy` 0,177) | 1,484 | 160 |
| **total** | **4,52** | **690** |

Sur ces 4,52 ms, ce qu'un **épilogue** peut avaler :

| ce qu'on reprend | ms/step | où | état |
|---|---:|---|---|
| **`_hc_silu`** | **0,363** | store de path N | **écrit, ne tire pas** (§5.4) |
| `nocast` + `sigmoid` | 0,679 | store de path N, forme `(2048,256)` déjà dans `_PATH_N_SHAPES` | même modification, un appel de plus | 
| `bfloat16_copy` | 0,177 | épilogue EPI 2 de `moe_gemm_w4a8_kernel` | bloqué : noyau vendored, pas de variante « arrondi au dernier bloc » hors GEMV (M ≤ 4) |
| `_hc_combine_norm` | 0,376 | épilogue d'all-reduce | bloqué : pas de noyau AR+combine+norm (§6) |
| `copyBuffer` | 0,215 | épilogue du finalize MoE | **attribué** (§4.1) ; le remède est l'alias upstream `VLLM_MOE_OUTPUT_ALIAS` de `sub-429`, pas une fusion |
| **total récupérable** | **1,81** | | (+ l'alias `copyBuffer` ci-dessus, qui n'est pas de la fusion) |

Ce qui **ne** se récupère pas :

* `_hc_gate_mix` (0,327 / 81 launchs) : sa réduction porte sur les `hc_count`
  flux d'une **même colonne**, et ces colonnes sont `hc_count` intervalles
  contigus de 2 048 — donc `hc_count` tuiles N différentes d'un même GEMM. Aucune
  tuile ne les possède toutes : il n'y a pas d'épilogue où la fusionner.
  (Vaut aussi pour `_hc_combine_norm`, qui est déjà fusionné avec le combine.)
* `topkGating` (0,438) : c'est déjà la fusion W3 du routeur.
* `moe_prep_decode` (0,539) : déjà **une** launch au lieu de six.
* `mul_silu_slice` (0,190) : déjà fusionnée par Inductor.
* les 525 launchs de dense linear, 158 de MoE GEMM, 133 d'attention : leur
  plancher est acheté avec le noyau.

**Conséquence chiffrée, et c'est la réponse à « 70 »** : même en prenant **tout**
ce que la fusion peut prendre (1,81 ms/step), le pas tracé passe de 17,30 à
~15,5 ms, soit **~61 tok/s/user** — pas 70. 70 demande un ITL de 14,29 ms, donc
encore −1,2 ms après le plafond de la fusion, et cette marge-là ne se trouve que
dans des octets (largeur des poids) ou dans les deux gros buckets qui ont des
owners séparés (attention 18,7 %, MoE gemm 17,3 %).

---

## 8. Constats et défauts de méthode (enregistrés, pas masqués)

1. **Le tableau du brief est le bras de contrôle.** 18,157 ms / 1 650 dispatches
   / `moe_act_quant` 40 launchs / hist+schedule+scatter présents : c'est
   `VLLM_W4A8_FUSE_CHAIN=1` sur `c372553ea5`. Le défaut livré n'a ni ces noyaux
   ni ces launchs (§3).
2. **Une erreur de comptage dans tous les `n/step` de la campagne** : la fenêtre
   couvre 31,24 pas et le tableau divise par 30 (+4,25 % sur chaque compte). Le
   §2 pousse plus loin : 36,4 pas, parce qu'il compte par `topkGating` au lieu de
   la taille de fenêtre. Toute colonne `n/step` recopiée telle quelle est fausse.
3. **Le premier op-gate a pris un défaut mémoire GPU qui était le mien** : la
   structure d'épilogue était passée au noyau par l'adresse d'une locale de la
   pile hôte. Un argument de noyau est recopié dans le segment kernarg ; l'adresse
   d'une locale ne l'est pas. Corrigé (`5e0ac69b0c`, passage par valeur) — mais
   cela a coûté une session `hcab-1` jetée, et c'est **le gate qui l'a vu**, pas
   une relecture.
4. **La fusion livrée est une branche morte à c=8** (§5.4). Le census est le seul
   instrument qui pouvait le dire, et il l'a dit : c'est exactement pourquoi la
   doctrine l'impose pour chaque fusion.
5. **`attribute_kernels.py` ne peut pas attribuer une launch issue d'un graphe.**
   Sous `FULL_DECODE_ONLY`, les noyaux sont lancés par le graphe, pas par un
   `cpu_op` : kineto ne peut pas corréler. L'instrument exige la capture coupée
   (`-cc.cudagraph_mode=NONE`, qui n'est pas `--enforce-eager`) et **aucun chiffre
   de débit ne sort de ce bras**.
6. **Une inférence fausse de ma part, corrigée par un pair.** J'avais conclu du
   §4 que `copyBuffer` n'était pas une copie d'activation *parce que son compte
   est invariant entre c=1 et c=8* — c'est invalide : une copie **une par
   couche** a un compte invariant même si sa **taille** suit M. Le discriminant
   correct est le **prédécesseur immédiat**, et il change avec la concurrence
   parce que `direct_out` replie le cast bf16 à M ≤ 4 (§4.1). La leçon vaut
   au-delà de ce cas : un compte invariant à la concurrence ne dit rien de la
   *taille* d'une copie, donc rien de sa nature.
7. **Le noyau de path N n'a pas de gate d'octets.** Le Dockerfile de l'image
   épingle le sha256 du noyau MoE vendored mais **pas** celui de
   `dense_gemm_bf16_gfx90a_kernel.hip` : le « verbatim » de path N est un
   commentaire, pas un contrôle. Ma modification est donc passée sans gate
   d'artefact côté noyau — je l'ai compensée par un contrôle du nom d'op lié dans
   le `.so` livré, mais **la bonne correction est d'ajouter le sha256 de path N au
   Dockerfile**, comme celui du MoE.
8. **Cette nuit a coûté une session pour rien** : `c8-fusion-hcab-1` a été
   annulée après 4 minutes, quand l'op-gate a montré le défaut du §8.3 — ses
   résultats auraient été ceux d'un noyau qui fautait.
9. **Deux images de diagnostic sont allées jusqu'au registre sans pouvoir
   démarrer** (`justai140`, `justai141`) : un `logger` dans une région tracée et
   un `torch.compiler.disable` sont deux impasses que vLLM refuse au démarrage.
   Elles sont écrites ici pour qu'aucun agent ne les réessaie : **dans ce modèle,
   un choix dynamique (dépendant de la forme) doit passer par un custom op
   opaque, jamais par un break ni par une région désactivée.**
10. **La leçon de méthode est celle du §5.5** : le diagnostic n'est pas venu de
   l'instrument posé — il est venu de l'erreur de démarrage que cet instrument a
   provoquée, parce que le compilateur imprime les arguments qu'il a tracés.
   Chercher « pourquoi ça ne tire pas » a demandé un run qui *casse*, pas un run
   qui mesure.

---

## 9. Preuves

* `research/w4a8-c8-band/evidence-c8-prof-1/` — le profil de la campagne (bras de
  contrôle), `step-c8.txt`, `step-c1.txt`.
* `research/w4a8-c8-fusion/COPY-MEMSET-ATTRIBUTION.md`,
  `…/ALLREDUCE-FUSION-RECON.md` — les deux reconnaissances.
* `~/.local/share/w4a8-c8-fusion-evidence/c8-fusion-prof-1/` — les JSON du client,
  `session.log`, `step-c8.txt`, et `recount.py` (le re-diviseur par 36,4 pas).
* `~/.local/share/w4a8-c8-fusion-evidence/hcab-2/` — `opgate.json`, les 6 exports
  aiperf, `degen-*.log`, `greedy-*.log`, `session.log`.
* `tools/w4a8-c8-fusion/` — les renderers de session (A/B, census, attribution),
  `payload/opgate.py`, `payload/attribute_kernels.py`.
* `tools/w4a8-c8-band/evidence-6fd22e6cff/` — provenance de l'image de l'A/B,
  `fused-op-in-artifact.txt` (le nom de l'op dans le `.so`, avec son contrôle).
* Sur le nœud : `/srv/gpu-test-sessions/gpu-test-c8-fusion-prof-1/`,
  `…-hcab-2/` (dont les 4 traces rocprofv3).
