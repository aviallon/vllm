# Int8 de bout en bout sur Qwen4-35B-A3B-W4A8 (TP=2, 2× MI210) — revue adversariale des huit claims

Relevé de faits. Worktree `vllm-review-glm`, branche `review-e2e-int8-glm`, base
`c37f716c68`. Modèle : Qwen4-35B-A3B-W4A8, TP=2 sur 2× MI210 (`gfx90a`, CDNA2).
Aucun GPU utilisé : traces, code et rapports déjà sur disque, plus deux calculs
faits ici sur les données publiées (scripts `trace_probe.py`, `fit_check.py`,
sorties `trace_probe.txt`).

Chaque nombre porte sa source : un fichier de recherche, une ligne de code, la
trace brute, ou la mention **calculé ici**. Ce qui n'a pas pu être vérifié porte
la mention **NON VÉRIFIÉ**.

---

## 0. Synthèse

| # | claim | verdict |
|---|---|---|
| 1 | le bucket dense n'est pas byte-bound | **confirmé avec un correctif** : la moitié « fixe » est une moyenne de régression, pas un plancher par lancement ; le quart du bucket qui streame large répond aux octets |
| 2 | le gain int8 de bout en bout est la suppression des conversions | **réfuté** (attribution) : 80 des 230 lancements sont des memsets, déjà retirés à M ≤ 8 par un levier sans rapport avec int8 ; le reste est un coût de lancement |
| 3 | le routeur doit rester bf16 (marge 0,03795 contre 1/128) | **conclusion confirmée, raisonnement réfuté** |
| 4 | RMSNorm et softmax ne peuvent pas passer en int8 | **vrai et hors sujet** |
| 5 | le résidu en int8 accumule l'erreur sur 40 couches | **plausible, non mesuré** ; cohérent avec les faits |
| 6 | le KV cache int8 est la pièce la plus prometteuse | **réfuté** sur les chiffres de la trace ; le mécanisme invoqué (`k_scale`/`v_scale`) n'est pas branché sur ce chemin |
| 7 | antécédents mesurés | **confirmé sauf un nombre** : « LDS +1,5 ms » ne se retrouve pas dans les sources |
| 8 | l'axe dispatch est mort | **confirmé sous sa condition** (« pas un framework ») |

Le budget d'octets du pas, par rang, recalculé à partir de la trace et des
formes : environ **2,17 Go** de poids denses en bf16, **0,51 Go** pour
`lm_head`, **1,5 à 1,9 Go** d'experts en int4 (déjà quantifiés), **≤ 0,2 Go**
de KV. Sur un pas de 18 ms, cela fait une moyenne de **240 à 255 Go/s**, soit
**15 à 16 %** des 1,6 To/s de la carte.

---

## 1. Contexte chiffré du pas à c=8

Source : `~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv`,
rank 0, image `justai120`. Le script `trace_probe.py` de ce dossier retrouve,
sur 172 pas de décodage pur (signature 441 appels `dense_gemm_n_kernel`, aucun
noyau de préfill), les mêmes valeurs que les rapports : pas de **18,93 ms** de
somme de noyaux (18,91 à 19,01 dans les rapports), `fillBuffer` 80/pas à
4,38 µs, `bfloat16_copy` 40/pas à 4,38 µs, `copyBuffer` 57/pas à 3,64 µs.

| famille | ms/pas | appels/pas | remarque |
|---|---:|---:|---|
| dense `dense_gemm_n_kernel` | 5,489 | 441 | 2,174 Go de poids bf16, 396 Go/s |
| MoE (gemm1 2,217 + gemm2 0,990 + préparation) | 3,207 | 80 | poids int4 |
| `lm_head` (hipBLASLt) | 0,553 | 1 | 508,6 Mo, 922 Go/s |
| attention QSA (splitk 1,755, mqa 0,460, merge, prepare) | ≈ 2,48 | 10 | 10 couches, head_dim 256 |
| GDN récurent + conv1d | 0,748 | 60 | état de taille fixe, pas de KV |
| copies, memsets, casts | 0,98 | 230 | voir §3 |
| toutes réductions personnalisées | ≈ 0,86 | 82 | bf16, 4 groupes de travail |

Faits de hardware, source AMD : MI210, 104 unités de calcul, 1,7 GHz,
**1,6 To/s** de bande passante mémoire, 181 TOPS int8 et 181 TFLOPS bf16
(<https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html>).

---

## 2. Claim 1 — « le bucket dense n'est PAS byte-bound »

**Confirmé avec un correctif sur la lecture du « 55 % par lancement ».**

Ce qui est établi (`research/w4a8-c8-dispatch/{gaps,occ,ceiling}-c8.txt`) :

- le bucket déplace 2,174 Go en 5,489 ms, soit **396 Go/s = 25 %** du pic ;
- `lm_head`, seul appel du pas avec 1 294 groupes de travail, atteint
  **922 Go/s** sur le même pas pour les mêmes octets ;
- la sonde de largeur de charge divise les octets par deux **dans le même temps**
  à chaque grille (`research/w4a8-w8a8-fused/REPORT.md` §4.1 : 8,81 à
  8,99 Go/ms lus par des grilles larges, 434 Go/s pour la grille de 68) ;
- la régression pondérée sur 11 géométries redonne ici exactement
  `t = 6,83 µs + octets / 877 Go/s`, r² = 0,918 (`fit_check.py`).

Ce qui doit être corrigé :

1. **« 96,2 % GPU-busy » est vrai et n'est pas l'objet du claim.** La trace
   donne 17,391 ms occupées sur 18,078 ms, trous 0,687 ms/pas
   (`gaps-c8.txt`). « Occupé » veut dire qu'un noyau est résident ; ce sont
   des noyaux de 4 à 15 µs sur 1 à 68 groupes de travail. Si la phrase nie
   les 96,2 %, la trace la réfute ; si elle dit « occupé n'est pas
   byte-bound », elle est juste et mal formulée.
2. **6,83 µs n'est pas un coût par lancement, c'est une moyenne.** Trois
   familles de la table vont plus vite que l'intercept : 4,40, 5,72 et
   6,37 µs (`fit_check.py`). Le modèle à deux termes ajuste le niveau moyen
   d'appels dont les octets et la grille varient ensemble. En retirant
   l'intercept aux familles qui portent des octets, on obtient **570 à
   1 323 Go/s** (`out_proj` 569, `hc.up` 1 106, `qsa.index_qk_proj` 1 323,
   `gdn.in_proj_qkvz` 954) : le quart large du bucket streame à 35 à 83 % du
   pic et **répond aux octets**.
3. **877 Go/s n'est ni une borne de sonde ni un régime atteignable pour ces
   grilles.** C'est la pente de la régression. La sonde de lecture pure
   atteint 684 Go/s à 68 groupes, 1 439 à 256, 1 478 à 416 (`occ-c8.txt`,
   colonne `GB/s@G`). Prendre 877 pour un plafond des petites grilles est trop
   haut ; le prendre pour celui des grandes est trop bas.

**La conséquence mesurée.** Avec l'activation int8 arrivant gratuitement, le
noyau int8 (`v_mfma_i32_16x16x16i8`) donne sur les 11 familles routées
**−0,8 %** à **0,0 %** à n=8 (deux passages du même protocole), et **gagne sur
les familles qui streament** : `gdn.in_proj_qkvz` −4,98 µs, `hc.up` −1,43,
`out_proj` −1,99, `qsa.qkv_proj` −2,17 par appel, et **perd sur
`hc.inject`** (+3,01 µs sur 80 appels) et `mlp.gate`. Router l'int8 sur les
seules six familles gagnantes vaut **−0,386 ms/pas**, soit +2 % en service
(53,4 → 54,5 tok/s/utilisateur).

**Correctif de portée.** « Pas byte-bound à n = 8 pour ce noyau à cette
géométrie » est mesuré. « Jamais byte-bound » ne l'est pas : à n=1 le même
noyau int8 lit **967 à 1 008 Go/s** d'octets int8
(`REPORT-PATHL-SERVING.md` §3), et `lm_head` gagne 1,252× dans la porte
(585,67 → 467,67 µs). Les deux phrases « ce bucket n'a jamais été
byte-bound » (`w4a8-w8a8-fused/REPORT.md` §6) et « l'int8 vaut −3,3 ms »
(`w4a8-c8-band/REPORT.md` §6) sont toutes deux hors de ce que la mesure
couvre.

---

## 3. Claim 2 — « le vrai gain est la suppression des conversions »

**Réfuté comme attribution.** Les trois noyaux cités ne sont pas ce que le
claim dit, et leur coût ne vient pas du type bf16.

L'ordre de lancement d'une couche MoE sur la file 2, lu dans la trace
(`trace_probe.txt`) :

```
fillBuffer (1 groupe)   → moe_hist → moe_schedule → moe_scatter
→ moe_act_quant → gemm1 → fillBuffer (16 groupes) → gemm2
→ bfloat16_copy (8 groupes) → copyBuffer (4 groupes)
```

| noyau | /pas | ms/pas | ce que c'est | source |
|---|---:|---:|---|---|
| `fillBufferUnAligned` | 80 | 0,350 | `hipMemsetAsync(compteurs)` 1 Ko **et** `hipMemsetAsync(accumulateur fp32)` 64 Ko | `csrc/rocm/moe_w4a8_gfx90a.cu:516` et `:591` |
| `bfloat16_copy_kernel` | 40 | 0,175 | `out.copy_(acc.view({M, K}))` : fp32 → bf16, 32 Ko | même fichier, fin de la fonction |
| `copyBuffer` | 57 | 0,207 | 40 copies D2D sans changement de type (une par couche, juste après le cast) + 17 copies de fin de pas | trace, voisins nommés |

- **Les memsets ne sont pas des conversions.** Ce sont des mises à zéro de
  cibles d'accumulation atomique. Un chemin int8 devrait les garder
  (l'accumulateur reste en fp32, cf. §9).
- **Ils sont déjà retirés.** La préparation fusionnée (bit 2 de
  `VLLM_W4A8_FUSE_CHAIN`, bande élargie à 64 slots) remplace memset + hist +
  schedule + scatter + act_quant + memset par un lancement à M ≤ 8
  (`csrc/rocm/moe_w4a8_gfx90a.cu:495-501`). Mesuré en service : **−2,0 ms/pas**
  (`w4a8-c8-band/REPORT.md` §5.1, image `justai131`). Les 0,35 ms de
  `fillBuffer` appartiennent à l'ancre d'avant cette vague.
- **Le coût est le lancement, pas le type.** Chaque noyau ci-dessus déplace
  1 à 64 Ko en 3,2 à 4,4 µs. Le rapport dédié l'a mesuré : « chaque cast
  fait 4,3 µs pour 4 Ko de bf16 et 8 Ko de fp32 ; à 1,6 To/s la conversion
  elle-même fait ~0,01 µs » (`vllm-w4a8-fuse-casts/research/w4a8-fuse-casts/REPORT.md`
  §4). Le pas a **768 lancements de moins de 5 µs** qui portent 3,19 ms et
  900 de moins de 8 µs qui en portent 3,96 (`trace_probe.txt`).
- **Un flot int8 remplace un cast par un autre.** Écrire une sortie int8
  demande une échelle par ligne (maximum de |x| sur la ligne), donc une
  réduction et un noyau de plus, sauf à le plier dans l'épilogue (§9).

**Plafond réel du seau « copies et memsets » : 0,983 ms/pas (5,2 % du
temps de noyau) si
chaque lancement disparaissait**, dont 0,35 ms déjà enlevés. Aucun de ces
octets n'est changé par le choix int8/bf16.

---

## 4. Claim 3 — « le routeur doit rester bf16 »

**Conclusion confirmée ; le raisonnement avancé est réfuté.**

La marge **0,03795** existe : moyenne de l'écart entre les logits 8ᵉ et 9ᵉ
sur 30 040 décisions de routage (`vllm-degen-1ulp/research/w4a8-degen/REPORT-1ULP-ANALYSIS.md`
§2.1).

Trois défauts dans « int8 ≈ 1/128 sur une plage O(1) = 4× plus grossier » :

1. **Deux espaces différents.** Le pas de quantification 1/127 s'applique à
   l'entrée x du routeur (2 048 dimensions), pas aux logits. L'erreur sur un
   logit est Σ eₖ·wₖ avec |eₖ| ≤ max|x|/(2·127) : elle dépend de la norme de
   la ligne de poids et de la corrélation erreur-poids, pas de « la plage » du
   logit.
2. **Une moyenne n'est pas une queue.** Le taux de bascule est la
   proportion de décisions dont la marge est inférieure au bruit. La
   distribution des marges n'est pas dans les données.
3. **Une bascule du 8ᵉ expert n'est pas une corruption.** Le même rapport
   mesure **1 bascule sur 30 040** sous un bruit d'1 ULP de bf16, et un
   bruit synthétique ±1 ULP appliqué à 2,6× cette densité laisse **23/24
   réponses correctes à n=8**. L'effet d'une bascule isolée est faible ; le
   taux n'est donc pas le bon critère.

**Pourquoi le routeur reste en bf16 quand même** : performance. `mlp.gate`
[256, 2048], 1,05 Mo, 40 appels/pas à 8,68 µs. C'est un noyau au plancher
de lancement : le noyau int8 de la porte y est **plus lent** (4,58 → 6,29 µs,
0,728×). Rien à gagner, une précision à perdre.

**La dégénérescence n ≥ 6 n'est pas une affaire de précision.** Cause
établie : deux lancements path N en split-K se chevauchant sur deux flux
partageaient un espace de travail global. Une région par flux corrige
(22/24 à n=8, contre 1/24 sur l'ancre ;
`research/w4a8-degen/REPORT-PER-STREAM-WORKSPACE.md` §1, §5).

---

## 5. Claim 4 — « RMSNorm et softmax ne peuvent pas passer en int8 »

**Vrai, et sans objet.** Le calcul d'une norme et d'une exponentielle se
font en flottant ; aucune proposition ne dit le contraire. La proposition
porte sur les entrées et sorties des produits matriciels. Le stockage de
sortie d'une norme en int8 existe déjà sur ce modèle : la passe de
compilation `fuse_norm_quant=True` et `moe_prep_decode_kernel` quantifient
l'entrée du MoE à la volée (`csrc/rocm/moe_w4a8_gfx90a.cu:497-512`).

Le coût d'un int8 en sortie d'une couche n'est pas la faisabilité, c'est
l'erreur ajoutée à chaque quantification et le lancement nécessaire pour
calculer l'échelle.

---

## 6. Claim 5 — « le résidu en int8 accumule l'erreur sur 40 couches »

**Plausible et cohérent avec l'architecture ; non mesuré sur ce modèle.**

Le modèle a 40 couches (`vllm-degen-fix/research/w4a8-degen/REPORT.md`,
en-tête). La connexion hyperbole reconstruit le flot résiduel : `hc.inject`
(80 appels/pas) et `hc.up` (81) représentent 26 % des octets denses
(`w4a8-c8-band/REPORT.md` §6.1). Quantifier le résidu, c'est quantifier
l'entrée de chaque couche suivante, avec une échelle par ligne recalculée à
chaque couche. Aucune mesure de ce cumul n'existe dans les preuves fournies.

Une quantification poids int8 seule produit, sur ces mêmes poids denses,
une **erreur relative de 0,84 à 0,96 %** (`REPORT-PATHL-SERVING.md` §5,
path I). Les chiffres de qualité annoncés pour le modèle W4A8 (MMLU
−0,53 point, GSM8K −2,67 points) ne se trouvent dans aucun des répertoires
de recherche consultés : **NON VÉRIFIÉ**.

---

## 7. Claim 6 — « le KV cache int8 est la pièce la plus prometteuse »

**Réfuté sur les chiffres disponibles.**

**Le seau « attention 3,36 ms » n'est pas du KV cache.**

| composant | ms/pas | appels/pas | nature |
|---|---:|---:|---|
| `_qsa_sparse_paged_gqa_splitk_kernel` | 1,755 | 10 | lecture dispersée des lignes K/V sélectionnées |
| `_qsa_mqa_paged_kernel` | 0,460 | 10 | score de l'indexeur sur les tokens visibles |
| `fused_recurrent_gated_delta_rule_packed_decode_kernel` | 0,607 | 30 | état récurrent de taille fixe, **pas de KV cache** |
| `_causal_conv1d_update_kernel` | 0,141 | 30 | convolution |
| prepare, merge, topK, indices | ≈ 0,40 | 50 | métadonnées |

Source : `trace_probe.txt` et `all-c8.txt`. Le modèle a 30 couches GDN et
10 couches QSA, head_dim 256, 2 têtes KV (`REPORT.md` du worktree
`vllm-degen-fix`).

**Octets lus par le noyau clairsemé, calculés ici** (code
`vllm/models/qwen4_exp/amd/ops/qsa.py:398-447`, grille de 512 programmes
dans la trace) :

- 8 lignes × au plus 1 024 tokens sélectionnés × 1 Ko par tête
  (K 512 octets + V 512 octets) × 1 à 2 têtes KV par rang ≈ **8,4 à
  16,8 Mo par appel de couche**, au plus 84 à 168 Mo par pas. Le nombre de
  tokens sélectionnés (`indexer_budget`) et le nombre de têtes KV par rang
  (2 têtes globales, TP=2) ne sont pas lisibles localement :
  **NON VÉRIFIÉ** ; le premier est borné par les 1 280 tokens visibles.
- Les partiels de split sont écrits en **fp32** :
  `partial_output = torch.empty((num_splits, *q.shape), dtype=float32)`
  (`ops/qsa.py:1302-1308`), soit environ 7 à 8 Mo écrits et relus par appel
  — **autant que le KV en bf16, ou le double**.
- Débit du noyau : 8,4 à 16,8 Mo de KV en 175 µs = **48 à 96 Go/s**, 3 à
  6 % du pic, avant même de compter les partiels.

Un noyau qui lit moins de 100 Go/s n'est pas limité par ses octets.
Diviser les octets de KV par deux ne peut pas diviser son temps. Même en
supposant le noyau limité par le total de son trafic (KV + partiels), le
KV en int8 ne retirerait qu'un quart à un sixième de 1,75 ms, soit
**≤ 0,29 à 0,44 ms/pas (1,6 à 2,4 %)**.

**Les échelles `k_scale`/`v_scale` existent mais ne sont pas branchées ici.**

- `vllm/models/qwen4_exp/amd/qsa.py:161-170` : types de cache admis par le
  backend QSA : `auto`, `bfloat16`, `float16`, `fp8`, `fp8_e4m3` et trois
  formats Octave. **`int8` en est absent.**
- Lignes 495-501 : avec un cache fp8, le chemin AMD **refuse toute échelle
  différente de 1** (« requires unit scales … not yet ported here »).
- `set_default_quant_scales` crée bien les attributs (`qsa.py:630`), sans
  consommateur sur ce chemin.

**Ce qui existe déjà dans l'arbre :**

- le même noyau Triton lit un cache **fp8 e4m3 sur un octet**, avec
  conversion dans les registres (`ops/qsa.py:437-443`, assertion
  `is_fp8 or k_cache.dtype == q.dtype`) : un essai à un octet par élément
  est possible sans noyau nouveau, à échelles unités ;
- Octave, un format de KV à 3 et 4 bits par valeur avec rotation et
  codebook, de 196 à 248 octets par slot contre 512 pour un int8
  (`csrc/attention/octave_format.cuh`, `docs/design/rocm_octave.md`). Ses
  noyaux couvrent **RDNA3 et CDNA3 seulement** :
  « ROCM_OCTAVE supports RDNA3 and CDNA3 only »
  (`vllm/v1/attention/backends/rocm_octave_attn.py:65`), donc pas MI210 ;
- `int8_per_token_head`, un type de cache int8 par token et par tête, admis
  par le backend `TRITON_ATTN` pour head_dim 256
  (`vllm/v1/attention/backends/triton_attn.py:210-226, 508-509`), pas par
  le chemin QSA clairsemé.

**Antécédent mesuré sur cette machine.** Sur un modèle w8a8-int8, l'A/B du
type de cache KV `int8_per_token_head` contre `bfloat16` a donné
**6 022 contre 11 079 tok/s**, soit **−46 %**, avec pour cause assignée la
quantification dynamique par tête **à chaque écriture de KV en préfill**
(tous les tokens × 10 couches × K et V) et/ou un chemin d'attention plus
lent (`~/Programing/Pro/vllm-meta/research/int8-vs-bf16-gemm-gfx90a-2026-10-17.md`
§0). L'entrée de store citée n'a pas été relue : chiffre **NON VÉRIFIÉ à la
source primaire**, repris tel quel.

**La capacité n'est pas la contrainte.** Le serveur réserve
3 663 039 tokens de KV en bf16 (`REPORT-PATHL-SERVING.md` §1). À c=8 avec
1 024 tokens d'entrée, doubler cette capacité ne change pas la vitesse.

---

## 8. Claim 7 — « antécédents mesurés »

| fait | source | état |
|---|---|---|
| LDS : plus lent en service | `REPORT-PATHL-SERVING.md` §1 | confirmé ; le **« +1,5 ms » n'est pas dans les sources** |
| W8A16 : **+1,72 ms** (18,4 → 20,1 ms), −8,7 % | `REPORT-PATHI-FINAL.md` §2 | confirmé |
| W8A8, activation int8 gratuite : **−0,8 %** à 0,0 % | `w4a8-w8a8-fused/REPORT.md` §3 | confirmé, dans la répétabilité de la porte (±1 %) |
| ajustement `t = 6,83 µs + octets / 877 Go/s`, r² 0,918 | `ceiling-c8.txt` | confirmé, recalculé ici |

Sur le « +1,5 ms » : la table de service donne, pour le noyau à étage LDS,
**46,85 et 46,59 tok/s/utilisateur** contre **54,98 et 52,35** pour
path N (`REPORT-PATHL-SERVING.md` §1). La table ne donne pas l'ITL ; en
premier ordre 1 000/tok/s (aiperf les rapporte sur TTFT + décodage,
l'ITL réel peut différer), l'écart est de **+2,4 à +3,1 ms**, calculé ici.
« +1,5 ms » sous-estime et ne se rattache à aucune mesure publiée. Le même
rapport cite juste « +1,7 ms (W8A16) » et relève que le brief avait lu cette
valeur comme un facteur d'inflation du profileur (`dispatch/REPORT.md` §5.2).

Une précision de plus : les trois A/B de service ont chacun leur témoin
(53,40 ; 54,47 ; 54,98 tok/s/utilisateur). Un « +x ms » n'a de sens qu'avec
le témoin de sa session.

---

## 9. Angles morts

### 9.1 `v_mfma_i32_16x16x16i8` prend ses deux opérandes en int8

Vrai, et c'est le cadre de tout le reste. La référence d'architecture liste
cinq variantes int8 sur MI200 — 32x32x4, 16x16x4, 4x4x4, 32x32x8,
16x16x16 — toutes décrites « Matrix multiply, using FMA with I8 A & B
matrices » (AMD, *« AMD Instinct MI200 » Instruction Set Architecture:
Reference Guide*, p. 148 et 245,
<https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi200-cdna2-instruction-set-architecture.pdf>.
Il n'existe **aucune variante 32x32x16 en int8 sur CDNA2**.

Conséquences :

- **poids int8, activations bf16 = déquantisation dans les registres**, une
  instruction de conversion par poids et par appel, quel que soit le
  nombre de tokens : c'est le +1,72 ms de W8A16, et sa cause mesurée (le
  débit du noyau int8 tombe de 491 à 392 Go/s quand n passe de 1 à 8 ;
  `REPORT-PATHI-FINAL.md` §3) ;
- **le débit de l'instruction int8 égale celui du bf16** : 169,6 contre
  166,9 TFLOP/s sur la sonde de la porte. L'int8 ne raccourcit pas une
  boucle K ; elle divise par deux ce que porte chaque charge, et c'est tout ;
- **l'activation int8 n'a pas besoin d'être « gratuite » à M ≤ 8** : x pèse
  32 à 131 Ko par appel contre 0,1 à 25 Mo de poids. La lire en bf16 et la
  convertir dans le noyau consomme moins de 0,01 ms/pas d'octets.
  L'obstacle est l'**échelle par ligne**, qui demande le maximum de |x| sur
  la ligne avant le premier MFMA. Un découpage en K donne à chaque groupe de
  travail seulement une tranche de la ligne ; une échelle par tranche est
  valide si les partiels sont réduits en fp32 après application de leur
  échelle, ce qui n'est pas le cas du chemin actuel (partiels entiers,
  `w4a8-w8a8-fused/REPORT.md` §2).

### 9.2 Écrire de l'int8 depuis un épilogue

Le calcul de conversion est négligeable. Sur CDNA2 l'instruction de
paquetage est `V_CVT_PK_I16_I32` (deux int32 vers un int16x2) ; la référence
ne liste aucun paquetage vers int8, qui passe donc par décalages ou
`v_perm_b32` (même document, opcode 40 et suivants). Pour 8 lignes × 6 144
colonnes, cela reste sous la microseconde par appel. Le vrai coût est la
réduction du maximum par ligne : elle traverse les tuiles de N et les
découpages de K, donc une seconde passe ou un épilogue persistant.

### 9.3 Split-K, espace de travail par flux, repli sans split-K

- Le protocole split-K de path N publie des partiels **fp32** et utilise un
  compteur atomique par bloc de lignes
  (`csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip:661-692`). Un noyau int8
  avec split-K garde ce trafic : pour `hc.inject`, 4 découpes × 272 × 8 ×
  4 octets ≈ 35 Ko écrits et relus, soit 1,6 % des poids en bf16 et **3,1 %
  des poids en int8**.
- **Un nouveau noyau doit passer par le pool par flux**
  (`csrc/rocm/dense_gemm_bf16_gfx90a.cu:87-224`). Un int8 avec ses propres variables
  globales recrée la classe de défaut qui a produit la dégénérescence.
- **Le repli sans split-K n'a jamais été exercé** : aucune session n'a produit
  l'avertissement « no split-K region »
  (`REPORT-PER-STREAM-WORKSPACE.md` §6). Or les gains int8 mesurés portent
  sur des plans à découpage 4 ou 8 (`gdn.in_proj_qkvz` 4/8/1,
  `qsa.qkv_proj` 4/8/4) ; sans slot d'espace de travail, le même noyau perdrait plus.
- Les gains int8 de la porte ont été mesurés **sans** le pool par flux et
  **sans** le flux auxiliaire de l'expert partagé.

### 9.4 Les activations ne pèsent rien à c=8, calculé ici

Somme sur les 441 appels : entrées ≈ 17 Mo, sorties ≈ 18 Mo par pas et par
rang, contre 2 174 Mo de poids. **1,6 %.** Les passer en int8 retirerait au
plus 0,04 ms à 877 Go/s. `lm_head` : 1 Mo de logits contre 509 Mo de poids.

### 9.5 Préfill à grand M

Tout ce qui précède couvre n ≤ 8. En préfill les mêmes poids passent par
hipBLASLt en bf16 (noyaux `Cijk_…MT192x256x32…`, plusieurs millisecondes
par pas dans la trace). Des poids int8 y exigeraient un GEMM int8 pour
grand M, non mesuré sur ce modèle. La seule mention disponible est
antérieure : sur le modèle w8a8-int8, le GEMM dense int8 est un noyau
Triton `scaled_mm` « sans tuning » (`research/int8-vs-bf16-gemm-gfx90a-2026-10-17.md`
§1.1). Le coût en TTFT d'un poids int8 est **NON VÉRIFIÉ**.

### 9.6 Échantillonneur et logits

`lm_head` produit les logits du pas : 8 × 62 080 en bf16 par rang. Les
sortir en int8 changerait le trait tiré (tri des candidats proches,
logprobs rendus à l'usager). Aucune mesure. La proposition de poids int8
pour `lm_head` et celle de sorties int8 pour ses logits sont deux choses
distinctes ; seule la première paie (551 → ≈ 468 µs mesurés dans la porte,
soit −0,08 ms/pas calculé ici).

### 9.7 Les poids MoE sont déjà int4

Chaque expert pèse 0,75 Mio par rang en int4 (512×2048 + 2048×256, calculé).
À c=8, 64 slots au plus ≈ 48 Mio par couche, soit **1,5 à 1,9 Go par pas**
(calculé ; le « ~1,5 Go NON VÉRIFIÉ » du rapport est compatible), lus en
3,2 ms ≈ **470 à 600 Go/s**. C'est le plus gros flux d'octets du pas, et il
n'y a rien à quantifier de plus.

---

## 10. Ce que la proposition peut payer, et avec quelles bornes

| morceau | effet mesuré ou borné | état |
|---|---|---|
| poids denses int8 sur les 6 familles qui streament | **−0,386 ms/pas** (+2 %) | mesuré en porte, avec activation pré-quantifiée |
| poids `lm_head` int8 | −0,08 ms/pas | temps de porte, non servi |
| poids `lm_head` int8 + 6 familles | **≈ −0,47 ms/pas, ≈ +2,6 %** (54,7 → ≈ 56,1 tok/s/utilisateur), calculé | non servi |
| poids denses int8 partout | **+1,7 ms** (déquantisation) à **−0,04 ms** (activation int8), mesuré | négatif à nul |
| activations et sorties en int8 | ≤ 0,04 ms d'octets, plus un lancement par échelle | calculé |
| remplacement des casts et copies restants | ≤ 0,63 ms si tout disparaissait | indépendant du type |
| KV int8 | ≤ 0,29 à 0,44 ms si le noyau était limité par son trafic | calculé ; le noyau lit 48 à 96 Go/s de KV |

**La proposition, sous sa forme littérale, n'a pas de gain mesuré.** Les
deux leviers qu'elle décrit ont été essayés et rendent nul ou négatif :
poids int8 partout +1,7 ms ; poids int8 avec activation int8 gratuite −0,8 %
à 0 %. Ce qui reste payant tient dans **un routage par famille** : int8 sur
`gdn.in_proj_qkvz`, `hc.up`, `out_proj`, `qsa.qkv_proj`,
`shared_expert.down`, `shared_expert_gate` et `lm_head`, bf16 ailleurs.

### 10.1 Mesures à bornes (aucune ne demande une campagne)

1. **KV à un octet, sans noyau nouveau** : servir `--kv-cache-dtype fp8_e4m3`
   (échelles unités, admises par le backend QSA). Si
   `_qsa_sparse_paged_gqa_splitk_kernel` ne perd pas près de la moitié de
   ses 1,755 ms, le seau n'est pas limité par les octets. C'est un A/B d'une
   session. Si les partiels fp32 de split dominent, c'est leur précision
   qu'il faut réduire, pas celle du KV.
2. **Distribution des marges du routeur** : le recensement de
   `REPORT-1ULP-ANALYSIS.md` enregistre déjà les logits ; en sortir la
   proportion de décisions à marge inférieure à 0,004, 0,008, 0,016 et
   0,032. Zéro GPU supplémentaire si les enregistrements sont gardés.
3. **Routage par famille, en service** : une session, une variable
   d'environnement, un témoin dans le même pod. Le résultat à rejeter est
   « gain ≥ 1 % » ; la porte prédit 2 à 3 %, la dispersion de deux passages
   d'un même bras va jusqu'à 1,1 %.
4. **Le repli sans split-K, sous délai** : forcer un lancement sans slot et
   chronométrer les six familles ; sinon ce chemin reste une ligne jamais
   exécutée.
5. **TTFT en préfill avec poids int8** : avant tout engagement, un point
   unique à 1 274 tokens suffit à savoir si le GEMM int8 pour grand M
   existe sur gfx90a.
6. **Qualité** : les chiffres MMLU/GSM8K du modèle W4A8 doivent être
   retrouvés à la source avant de servir de référence.

---

## 11. Sources

**Dépôts et rapports (lecture seule)**

- `vllm-c8-opt/research/w4a8-c8-band/REPORT.md`,
  `REPORT-PATHI-FINAL.md`, `REPORT-PATHL-SERVING.md`
- `vllm-c8-opt/research/w4a8-c8-dispatch/REPORT.md`,
  `{gaps,occ,pairs,ceiling,all}-c8.txt`
- `vllm-w8a8-fused/research/w4a8-w8a8-fused/REPORT.md`
- `vllm-w4a8-fuse-casts/research/w4a8-fuse-casts/REPORT.md`
- `vllm-degen-1ulp/research/w4a8-degen/REPORT-1ULP-ANALYSIS.md`
- `vllm-degen-fix/research/w4a8-degen/REPORT.md`
- `vllm-review-glm/research/w4a8-degen/REPORT-PER-STREAM-WORKSPACE.md`
- `vllm-meta/research/int8-vs-bf16-gemm-gfx90a-2026-10-17.md`
- trace : `~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv`

**Code**

- `csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip`,
  `csrc/rocm/dense_gemm_bf16_gfx90a.cu`,
  `csrc/rocm/moe_w4a8_gfx90a.cu`
- `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/models/qwen4_exp/amd/ops/qsa.py`
- `vllm/v1/attention/backends/triton_attn.py`,
  `vllm/v1/attention/backends/rocm_octave_attn.py`
- `csrc/attention/octave_format.cuh`,
  `vllm-w4a8-profile/docs/design/rocm_octave.md`

**Externes, consultés pendant la session**

- AMD, *AMD Instinct™ MI210 Accelerators* (104 unités de calcul, 1,7 GHz,
  181 TOPS int8, 181 TFLOPS bf16, 64 Go HBM2e, 1,6 To/s) :
  <https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html>
- AMD, *"AMD Instinct MI200" Instruction Set Architecture: Reference Guide*,
  4 février 2022 (variantes `V_MFMA_I32_*I8`, `V_CVT_PK_I16_I32`) :
  <https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi200-cdna2-instruction-set-architecture.pdf>
- Yuan et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV
  Cache*, ICML 2024 (K par canal, V par token ; la clé a des canaux de
  grande amplitude) : <https://arxiv.org/abs/2402.02750>
- Astral, *Working on projects* (comportement de `uv run` dans un
  répertoire contenant `pyproject.toml`) :
  <https://docs.astral.sh/uv/guid/projects/>

---

## 12. Glossaire

- **bf16** — bfloat16, flottant 16 bits à 8 bits d'exposant et 7 bits de
  mantisse explicites.
- **CDNA2, gfx90a** — l'architecture des MI210 et MI250.
- **D2D** — copie de mémoire graphique à mémoire graphique.
- **GDN** — *gated delta network*, couche récurrente à porte du modèle.
- **GEMM** — produit matriciel général. **MFMA** — *Matrix Fused
  Multiply-Add*, l'instruction matricielle d'AMD.
- **int4, int8** — entiers sur 4 et 8 bits.
- **ITL** — *inter-token latency*, temps entre deux jetons décodés.
- **KV cache** — cache des clés et des valeurs d'attention.
- **LDS** — *Local Data Share*, mémoire partagée par unité de calcul.
- **Mio** — mébioctet (2²⁰ octets). **Mo, Go** — méga-octet, gigaoctet.
- **MoE** — *mixture of experts*. **QSA** — le bloc d'attention
  clairsemée du modèle. **HC** — *hyper-connection*.
- **path N** — le noyau bf16 de produits denses du fork pour les 6 à 8
  rangées. **path I** — sa variante à poids int8. **path L** — sa variante
  à étage LDS.
- **split-K** — découpage de la dimension de réduction entre groupes de
  travail, puis somme des partiels.
- **slot** — une paire (jeton, expert) dans le routage MoE.
- **TTFT** — *time to first token*. **TP=2** — parallélisme tensoriel sur
  deux cartes. **VALU** — *vector ALU*, l'unité
  vectorielle.
- **W4A8, W8A16, W8A8** — poids sur 4 bits avec activations sur 8 ; poids
  sur 8 avec activations sur 16 ; poids et activations sur 8.
- **tok/s/utilisateur** — jetons décodés par seconde et par utilisateur.
