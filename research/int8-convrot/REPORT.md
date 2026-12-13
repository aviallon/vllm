# Int8 dense par rotation (QuaRot / SpinQuant / SmoothQuant / ConvRot) sur Qwen4-35B-A3B W4A8, gfx90a

Mission : décider si l'on engage un chantier « int8 utilisable sur nos GEMM denses »,
en testant sérieusement la thèse de l'opérateur — *« fusionné correctement, c'est
gratuit, et l'amax prévisible supprime la réduction dynamique par token »*.

Aucun GPU n'a été utilisé. Toutes les mesures citées viennent de campagnes déjà
consignées dans ce dépôt (chemins locaux donnés) ou de sources externes consultées
pendant la session. Les calculs marqués **arithmétique** sont les miens, sur des
chiffres sourcés.

---

## 0. Verdict

**Partiellement vraie sur la mécanique, fausse sur la valeur — et, chez nous,
redundante.**

Décomposée en trois affirmations, la thèse donne :

| # | affirmation | verdict | raison décisive |
|---|---|---|---|
| 1 | « une rotation peut être absorbée dans les poids du linéaire producteur, donc aucun noyau de rotation à l'exécution » | **VRAIE, sous conditions** | exact, mais seulement là où *aucune opération élément par élément* ne sépare la rotation du consommateur, et où le poids producteur est **ré-quantifiable**. QuaRot doit garder 1½ transformée de Hadamard en ligne par couche ; SpinQuant garde R3/R4 en ligne ; ConvRot ne fusionne rien (doc vLLM-Omni) |
| 2 | « fusionné correctement, c'est gratuit » | **FAUSSE au sens strict** | QuaRot mesure **jusqu'à 7 %** de surcoût pour la Hadamard en ligne sur la couche `down_proj` (Fig. 6). La fusion dans l'**épilogue du producteur** ramène ça à **0,66–2,30 % de la latence** (mesuré, encodeurs ViT) — petit, pas nul |
| 3 | « l'amax devient prévisible → échelles STATIQUES au lieu d'une réduction par token » | **VRAIE au niveau du principe, non rentable chez nous** | la rotation rend effectivement le per-tensor statique *utilisable* là où il était inutilisable (253,3 → 6,70 de perplexité, Llama-3-8B, AMD Quark), mais (a) le per-token dynamique reste **meilleur** (8,58 vs 7,27 sur Llama-3.1-8B), et (b) ce que la réduction coûte est déjà supprimé chez nous par **fusion**, sans rotation ni changement de dtype |

**Le chiffre.** Le gain maximal mesuré d'int8 sélectif sur nos familles gagnantes
est **0,30–0,37 ms/pas** (deux sweeps, revue adversariale), soit **+1,7 à +2,1 %**
de débit à c=8 — *avant* tout coût de producteur, de rotation ou de checkpoint.
Et ce gain ne demande **aucune rotation** : il demande des poids int8 sur 4
familles. Inversement, une rotation non fusionnée nous coûterait **+1,10 ms/pas**
(161 lancements de plus au plancher de 6,83 µs), soit **−6,4 %** : le chantier
serait perdant d'un facteur 4 sur son propre gain.

**Recommandation : ne pas engager le chantier rotation+statique.** Le seul
sous-chantier qui reste rentable est « int8 sur 4 familles avec activation
fournie par le producteur », il vaut ~2 %, il est orthogonal à la rotation, et
il a une expérience décisive à 1 session GPU (section 10).

---

## 1. Sources

Statuts : **CONFIRMÉ** = la source primaire l'énonce, citée ; **RAPPORTÉ** =
source secondaire crédible ; **CALCUL** = mon arithmétique sur des chiffres sourcés.

| # | source | ce qu'elle établit | statut |
|---|---|---|---|
| S1 | SmoothQuant, arXiv 2211.10438 (`https://ar5iv.labs.arxiv.org/html/2211.10438`) | migration d'échelle activation→poids par canal ; « per-token quantization helps little » ; le statique per-tensor est leur réglage O1 | CONFIRMÉ |
| S2 | QuaRot, arXiv 2404.00456 (`https://arxiv.org/html/2404.00456v1`) | invariance de calcul, fusion dans les poids, 1½ Hadamard/couche, **per-token dynamique**, +7 % de surcoût, MoE = travail futur | CONFIRMÉ |
| S3 | SpinQuant, arXiv 2405.16406 (`https://arxiv.org/html/2405.16406v1`) | rotations **apprises** (Cayley), R3/R4 en ligne, coût de calibration, gains vs QuaRot | CONFIRMÉ |
| S4 | ConvRot, arXiv 2512.03673 (`https://arxiv.org/html/2512.03673`) | rotation par groupes (RHT), W4A4 plug-and-play, latence de rotation | CONFIRMÉ |
| S5 | vLLM-Omni, doc `convrot_int8` (`https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/quantization/convrot/`) | **la variante int8 livrée = poids per-channel, activations dynamiques per-token, rotation en op séparée non fusionnée, CUDA only** | CONFIRMÉ |
| S6 | AMD Quark 0.13, « Rotation pre-processing optimization » (`https://quark.docs.amd.com/latest/pytorch/tutorial_rotation.html`) | mesures perplexité W8A8 **statique per-tensor** avec et sans rotation ; R3/R4 = en ligne ; Hadamard impossible si la dimension ne se factorise pas | CONFIRMÉ |
| S7 | « Localizing and Fixing the Instability of Hadamard Rotations », arXiv 2611.37100 (`https://arxiv.org/html/2611.37100`) | rotation **fusionnée dans l'épilogue du producteur** = 0,66–2,30 % de latence ; une **échelle statique par couche** devient utilisable en fc2 ; instabilité due à la ligne « tout-uns » ; **exempté en SwiGLU** | CONFIRMÉ |
| S8 | QServe, arXiv 2405.04532 (`https://arxiv.org/html/2405.04532v2`) | en W8A8 la déquantification est **entièrement dans l'épilogue** ; en W4A16/W4A4 elle coûte 20–90 % dans la boucle principale | CONFIRMÉ |
| S9 | « Why Gated DeltaNet Survives 4-Bit Quantization », arXiv 2609.04098 (`https://arxiv.org/html/2609.04098`) | GDN = la moitié **facile** à quantifier ; le delta-rule oublie le bruit injecté ; piège du scale global quand des modules calibrés séparément sont fusionnés en un GEMM | CONFIRMÉ |
| S10 | AMD Instinct MI200 (CDNA2) ISA Reference Guide, PDF `https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi200-cdna2-instruction-set-architecture.pdf` | liste exacte des opcodes MFMA int8 de gfx90a ; **pas de 32×32×16 i8** | CONFIRMÉ |
| L1 | `research/w4a8-c8-band/REPORT.md` (ce dépôt) | pas c=8 = 18,16 ms, 54,74 tok/s/user ; MoE prep hexagonal supprimé par `moe_prep_decode_kernel`, mesuré −2,0 ms/pas | mesure locale |
| L2 | `vllm-c8-opt/research/w4a8-c8-dispatch/REPORT.md` | fit `t = 6,83 µs + octets/877 GB/s` ; 55 % du bucket dense payé **par lancement** ; 396 GB/s ; 440 lancements/pas | mesure locale |
| L3 | `vllm-review-kimi/research/e2e-int8-review/REVIEW-KIMI.md` | W8A8 neutre (−0,0412 ms/pas sur 441 appels) ; 4 familles gagnantes = **0,2973 / 0,3666 ms/pas** ; le « 96,2 % GPU-busy » réfuté | revue locale |
| L4 | `DENSE-LINEAR-GATE-REPORT.md` (ce dépôt) | 14 familles, leurs µs/appel et GB/s à n=1 ; `hc.inject` 80/pas, `hc.up` 81/pas, etc. | mesure locale |
| L5 | `W4A8-QWEN4-RUN.md`, `vllm/models/qwen4_exp/common/hyperconnection.py` | formes par rang (hidden 2048, MoE inter 512, N=512/1024) ; structure exacte du hyper-connection | lecture de code |
| L6 | `research/int8-vs-bf16-gemm-gfx90a-2026-10-17.md` (`vllm-meta/research/`) | MFMA i8 == bf16_1k au cycle près ; quantif d'activation = ~7 % du temps kernel en decode | lecture de code + doc AMD |

---

## 2. La mécanique, exactement

### 2.1 Ce qui se replie et ce qui ne se replie pas

Pour un linéaire `y = x W`, une matrice orthogonale `Q` donne l'identité exacte

```
y = x W = (x Q) (Qᵀ W)
```

donc **on peut toujours** mettre `Q` du côté activation et `Qᵀ` dans le poids : le
poids est ré-écrit une fois hors ligne, l'activation est déjà tournée **si son
producteur l'a tournée**. C'est l'affirmation de l'opérateur, et elle est exacte.

Ce qui la casse, c'est tout ce qui s'intercale entre le point de rotation et le
consommateur, parce qu'une rotation ne commute **pas** avec une opération
élément par élément :

- `diag(g) (x Q) ≠ (diag(g) x) Q` — donc **toute porte élément par élément, tout
  SiLU, tout sigmoïde, tout produit de deux tenseurs** interdit le repli ;
- une **norme** ne casse pas le repli, mais seulement parce que QuaRot absorbe son
  gain diagonal dans le poids adjacent et exploite `RMSNorm(X) = RMSNorm(XQᵀ)Q`
  (S2, éq. 3-4) ; le gain `α` n'est **pas** tourné, il est **mangé** par `W` ;
- une **softmax** non plus (elle mélange sur les tokens, pas sur les canaux), donc
  la rotation peut traverser l'attention si elle est appliquée à `V` avant, et
  absorbée dans `W_out` après (c'est le R2 de QuaRot, hors ligne, gratuit).

D'où la règle nette : **une rotation est gratuite si et seulement si son
consommateur est un GEMM dont on possède le poids, et si l'activation tournée
n'est consommée que par des GEMM.** Le premier « si » est une contrainte de
checkpoint, le second une contrainte d'architecture.

### 2.2 Les quatre sites de rotation, et lesquels restent en ligne

SpinQuant nomme les quatre (S3 §3.2, repris par S6) :

| site | où | absorbé ? | qui le paie |
|---|---|---|---|
| **R1** | flux résiduel, entrée des projections `q/k/v` et du premier MLP | oui, dans les poids de tous les producteurs/consommateurs du résidu | personne — **si** tout consommateur du résidu a un poids ré-quantifiable |
| **R2** | par tête, sur `V` → absorbé dans `W_v` et `W_out` | oui, hors ligne | personne |
| **R3** | sur `q,k` (utile seulement pour le cache KV) | non | **en ligne**, par couche |
| **R4** | entrée de la seconde projection MLP, après SiLU/porte | non (la non-linéarité est entre) | **en ligne**, par couche |

QuaRot le dit lui-même : « Instead of requiring two Hadamard transforms per
weight-matrix in the forward pass, QuaRot requires just 1½ Hadamard transforms per
transformer layer » (S2 §1). Ce « 1½ » **est** l'aveu que la gratuité n'est pas
totale : 1 en ligne pour R4 + ½ pour le traitement `q/k`.

### 2.3 Le « no runtime overhead » de QuaRot : ce qu'ils mesurent vraiment

Citation (S2, §5.2) : « We include the runtime with and without Hadamard
operations, as `W_up` and `W_gate` do not require Hadamard transforms, whilst
`W_down` does. We see that the Hadamard transform adds very little overhead to the
forward pass **at most 7% overhead**. »

Donc :

- **CONFIRMÉ** : ce que QuaRot appelle « no runtime overhead » est la
  transformation des **poids** (aucun noyau ajouté pour R1/R2). C'est vrai.
- **CONFIRMÉ et chiffré** : la rotation d'**activation** non repliable coûte
  **jusqu'à 7 %** de la couche concernée, mesuré sur RTX 3090, batch 1.
- **RAPPORTÉ** : 7 % est un surcoût *par couche* avec Hadamard en ligne, pas un
  surcoût de bout en bout — QuaRot ne publie pas le surcoût end-to-end du
  forward de décodage avec les rotations.

### 2.4 La variante qui rend la gratuité presque vraie : fusion dans l'épilogue du producteur

S7 est la seule source qui mesure ce que l'opérateur décrit exactement. Le
transform groupé (GH) « runs inside the kernel of the first MLP layer (fc1) that
produces the input, at **0.7 to 2.3 % of encoder latency** » (S7, abstract ; le
tableau 5 donne 0,66/0,70/1,04/2,30 selon l'encodeur pour le site fc2, et
2,25/2,55/1,83/2,79 pour les sites servis par le noyau LayerNorm).

Et c'est **là** que la thèse de l'amax statique est validée par une mesure : leur
moteur INT4 tourne « per-token activation scales at qkv and fc1 and **one static
scale per layer at fc2** » (S7 §5.3). La raison mécanique : la rotation est
appliquée *dans le noyau qui écrit déjà* l'activation, donc « the three transforms
add little arithmetic and **no separate pass over memory** » (S7 §4.4).

Retenir la nuance : 0,66–2,3 % **n'est pas zéro**. C'est le prix plancher d'une
rotation correctement fusionnée.

---

## 3. SmoothQuant (S1) — ce qu'elle stabilise, ce qu'elle ne fait pas

Mécanique (S1 §4.2) : échelle diagonale par canal `s_j`, migration
`X̂ = X diag(s)⁻¹`, `Ŵ = diag(s) W`, avec
`s_j = max|X_j|^α / max|W_j|^(1-α)` et `α = 0,5` par défaut.

Ce qu'elle **stabilise** : l'amplitude **entre canaux**, qui est la cause réelle de
l'échec du per-tensor. Ce qu'elle **ne fait pas** : elle ne touche pas la variance
**entre tokens**. Et c'est le point qui compte pour la thèse :

> « Due to the persistence of outliers and the small variance inside each channel,
> if we could perform *per-channel* quantization of the activation, the
> quantization error would be much smaller compared to *per-tensor* quantization,
> while **per-token quantization helps little**. » (S1 §3, Table 1)

**Conséquence** : la réduction par token n'existe pas parce que l'amax varie d'un
token à l'autre — elle existe parce que le per-token est la **seule granularité
que le matériel accepte** (S1 §3 : « per-channel activation quantization does not
map well to hardware-accelerated GEMM kernels… scaling can only be performed along
the outer dimensions »). Donc « supprimer la réduction par token » ne supprime pas
une erreur : ça supprime un noyau.

SmoothQuant est aussi **déjà** une solution statique : leurs réglages O1/O2 sont
per-tensor statique (S1 Table 2 « W8A8 | per-tensor | per-tensor static »), avec
des échelles calculées sur un jeu de calibration. Rien de tout cela n'exige une
rotation.

---

## 4. QuaRot (S2) — le traitement des normes, et le trou MoE

- **Fusion des normes** : le gain `diag(α)` du RMSNorm est absorbé dans les poids
  adjacents, la Hadamard `Q` est absorbée dans les poids des deux côtés, et
  l'invariance `RMSNorm(X) = RMSNorm(XQᵀ)Q` fait le reste (S2 §3.4).
- **Granularité de quantification** (S2 §4.2) : « We quantize the input of the
  linear layers using **symmetric per-token** (rows of the input matrix)… the row
  scales are computed by dividing the maximum absolute value of each token by 7. »
  → **QuaRot lui-même est dynamique par token**, pas statique. La thèse de
  l'amax statique n'est donc pas dans QuaRot.
- **W8A8** : « we show that our 6 and 8-bit quantization (weights and activations)
  is **lossless** » avec du round-to-nearest, sans calibration (S2 abstract). À
  noter : *lossless en W8A8*, ce qui veut dire que la rotation n'apporte rien en
  précision à 8 bits — elle apporte le droit d'utiliser des échelles plus grossières.
- **Le trou MoE, explicitement** : « Opportunities to build on QuaRot include
  quantizing the residuals and **extending the method to mixture-of-experts
  architectures** » (S2 §6). Notre plus gros bucket après le dense est le MoE
  (5,27 ms/pas, 27,6 % — L1) : **hors du périmètre publié**.

---

## 5. SpinQuant (S3) — rotations apprises, et leur prix

- **Mécanique** : R1/R2 optimisés sur la variété de Stiefel par Cayley SGD ;
  R3/R4 restent des Hadamard « because they are online rotation operations,
  meaning they cannot be absorbed into the weight matrix » (S3 §3.2) — aveu
  explicite de la non-gratuité des sites intra-bloc.
- **Gain vs QuaRot** : « reduces the gap to full precision by **30.2 %/34.1 %**
  relative to QuaRot » sur LLaMA-2 7B / LLaMA-3 8B (S3 abstract). La variance
  entre rotations aléatoires vaut jusqu'à **13 points** de zero-shot, d'où
  l'intérêt d'apprendre.
- **Coût de calibration** : 100 itérations, 800 échantillons WikiText-2 ;
  **1,25 h** (LLaMA-2 7B), 1,39 h (LLaMA-3 8B), 2,36 h (13B), **12 h sur 8×A100**
  (70B) (S3 §4.1). Réduire à 128 échantillons ne change pas significativement la
  perplexité (S3 §A.2) — le coût est donc modéré.
- **Granularité** : per-token dynamique, comme QuaRot (S3 §4.1).
- **Observation utile pour nous** : « in several activation layers, **the first
  token** displays substantial values in multiple channels. After rotation, this
  outlier is distributed across all channels of the first token » (S3 §B). Une
  rotation **déplace** l'outlier du premier token, elle ne le supprime pas : le
  per-token le gère, un statique global non.

---

## 6. ConvRot (S4) et `convrot_int8` (S5) — ce que le code dit exactement

### 6.1 Le papier

Rotation **par groupes** avec une matrice de Hadamard régulière (pas Sylvester),
complexité `O(K)` au lieu de `O(K²)` ; `ConvLinear4bit` = rotation + quantization +
GEMM + déquantification dans un module. `N₀ = 256` par défaut, `1024` pour les
couches à forts outliers (S4 §5.1). Latence de rotation mesurée : **1,246 ms à
N₀ = 64** (1,55× sur FP16) ; c'est ce qui a motivé le choix de N₀ (S4 §5.1).

Granularité : « per-token/per-channel 4-bit quantization » (S4 §5.1).
C'est du **W4A4**, pas du W8A8 — et c'est un travail **DiT** (transformeurs de
diffusion), pas LLM. Le gain revendiqué (2,26×, mémoire 4,05×) est sur FLUX.1-dev
en RTX 4090, une charge **compute-bound** (S4 §2.2 : « diffusion models are
computationally bounded »). Notre bucket dense n'est **pas** compute-bound.

### 6.2 La variante livrée dans vLLM-Omni (S5) — les lignes qui tranchent

Le tableau de la doc, mot pour mot :

| Method | Weights | Activations | GEMM |
|---|---|---|---|
| `convrot_int8` | INT8, per output channel | INT8, **dynamic per token** | vLLM INT8 kernels |
| `convrot_int4` | INT4, per output channel, packed two per byte | INT4, dynamic per token | INT8 tensor cores on the INT4 values |

Et les limitations, mot pour mot :

> « CUDA only (compute capability 8.0+). Weights are quantized online; ConvRot
> checkpoints are not serialized. »
>
> « Rotation, activation quantization and, for `convrot_int4`, weight unpacking run
> as **separate operations around the GEMM; they are not fused**. »
>
> « Weights are rotated once at load time; activations are rotated with **one small
> reshape-matmul per forward**. »

Donc, pour répondre à la question posée : **`convrot_int8` n'est ni g128, ni
statique.** C'est per-canal pour les poids, **dynamique par token** pour les
activations, et la rotation d'activation est un **op séparé** — exactement ce que
la thèse prédit comme coût. Ce n'est pas un contre-exemple de la thèse, c'est une
implémentation qui a choisi de ne pas la tenter.

---

## 7. Statique vs dynamique : ce qui est réellement économisé

C'est le point technique qui décide de tout, et il n'est écrit nulle part dans les
papiers. Décomposition d'un noyau de quantification d'activation par token en un
seul passage (ce que fait `per_token_quant_int8`, cf. L6 §4) :

1. **lire** l'activation bf16 (M×K octets×2) ;
2. **réduire** : `amax = max|row|` — la ligne est déjà dans les registres ;
3. **convertir** : `round(x·127/amax)` ;
4. **écrire** l'int8 (M×K octets) + M échelles.

Une échelle **statique** supprime l'étape 2 — *laquelle ne coûte quasi rien quand
la donnée est déjà chargée pour l'étape 3*. Elle ne supprime **ni la lecture, ni la
conversion, ni l'écriture**. Autrement dit :

> **Une échelle statique ne supprime pas le noyau de quantification, elle supprime
> une réduction qui est gratuite à l'intérieur de ce noyau.** Le seul mécanisme qui
> supprime le noyau, c'est que le **producteur** écrive directement l'int8 — ce qui
> est indépendant de la rotation, et qui marche aussi bien avec une échelle
> dynamique par token, puisque le producteur a la ligne dans ses registres.

Preuve de ce raisonnement chez nous, deux fois :

- **dense** : les poids sont bf16, il n'y a **aucun** noyau de quantification
  d'activation à supprimer.
- **MoE** : le seul noyau de quantification d'activation du pas était
  `moe_act_quant_kernel`, **0,665 ms/pas** au profil d'avant la vague (L1 §0.2,
  `dense-inv-c8.txt` : 40 appels, 3,5 % du temps kernel). Ce noyau a **déjà été
  supprimé**, non par des échelles statiques mais par la fusion
  `moe_prep_decode_kernel` : « the counts memset, the histogram, the schedule, the
  scatter, **the standalone `moe_act_quant_kernel`**, and the fp32 accumulator
  memset — six launches replaced by one », **−2,0 ms/pas mesuré en service**
  (L1 §4). Le recensement le prouve dans les deux sens : le nouveau noyau sur le
  fil, les anciens disparus (L1 §4.1).

**Conclusion de section** : chez nous, à c=8, il n'y a plus de réduction par token
à économiser. La thèse « l'amax statique supprime la réduction » décrit un gain
qui a déjà été pris, par un mécanisme plus simple (la fusion), qui ne demande ni
rotation, ni calibration, ni checkpoint.

C'est cohérent avec QServe (S8, Fig. 5) : « W8A8 is fast because its main loop
only contains tensor core operations and all dequantization operations are present
in the **epilogue** ». En W8A8, l'application de l'échelle est déjà hors de la
boucle — elle n'est pas le coût.

---

## 8. ISA : ce que gfx90a sait faire en int8, exactement

Extrait de la référence ISA CDNA2/MI200 (S10), §7.1 Table 25 et §12.10 (opcodes) :

`V_MFMA_I32_{*}I8` — variantes disponibles : **4x4x4, 16x16x4, 32x32x4, 32x32x8,
16x16x16**. Définitions exactes :

```
V_MFMA_I32_32X32X8I8   D(32x32I32) = A(32x8I8)  x B(8x32I8)  + C(32x32I32), 1 Blocks, 16 pass
V_MFMA_I32_16X16X16I8  D(16x16I32) = A(16x16I8) x B(16x16I8) + C(16x16I32), 1 Blocks, 8 pass
V_MFMA_I32_32X32X4I8   D(32x32I32) = A(32x1I8)  x B(1x32I8)  + C(32x32I32), 2 Blocks, 16 pass
```

**Réponse à la question posée : il n'existe pas de 32×32×16 i8 sur gfx90a.** Le
32×32 int8 s'arrête à **K=8** ; pour K=16 il faut descendre en 16×16. À noter que
le 16×16×16 fait la moitié du travail du 32×32×8 **en la moitié des cycles**
(8 « pass » contre 16), donc un tile BM=16 ne perd pas de débit MFMA.

Côté bf16, la variante « 1k » (plein débit) offre **32x32x8 et 16x16x16** — les
mêmes formes, les mêmes MAC par instruction. D'où le fait structurel, déjà consigné
localement (L6 §2) : **i8 == bf16_1k au cycle près**, donc pic int8 = pic fp16 =
181 TOPS, et int8 **n'est jamais un levier de compute** sur cette puce. C'est le
plafond matériel, pas une opinion.

---

## 9. Ce que ça donnerait chez nous, chiffré

### 9.1 Les faits à affronter

| fait | valeur | source |
|---|---|---|
| pas à c=8 | **18,16 ms** au profil d'avant la vague ; **18,31 ms** d'ITL et **54,74 tok/s/user** après la vague ; arithmétique de référence de la campagne : 1 ms retirée ≈ **+5,8 %** | L1 §0.4, `w4a8-c8-harvest/REPORT.md` §0 |
| bucket dense | 6,61 ms (34,6 %) / 5,489 ms et 440 lancements selon la fenêtre | L1, L2 |
| fit du bucket | `t = 6,83 µs + octets/877 GB/s`, r²=0,918 ; **55 % payé par lancement** (3,011 ms), 2,478 ms de flux | L2 §4.1 |
| débit du bucket | 396 GB/s, contre 1,6 TB/s de pic ; `lm_head` seul atteint 922 GB/s | L2 §4.1 |
| MFMA i8 | 169,6 TFLOP/s = 94 % du bf16 mesuré | brief / L6 |
| W8A8 à activation gratuite | **neutre : −0,0412 ms/pas sur 441 appels** | L3 §0 |
| int8 sélectif, 4 familles gagnantes | **0,2973 / 0,3666 ms/pas** (deux sweeps), *avant coût producteur* | L3 §0 |
| familles perdantes | `hc.inject` 0,81×, `mlp.gate` 0,73× | brief (microbench 3 bras / 36 cellules) |
| W8A16 | **+1,7 ms/pas** (déquant par élément de poids) | brief, cohérent avec S8 |
| experts MoE | int4, **intouchables** | brief |

### 9.2 Les trois scénarios

**A — int8 partout sur le dense, activation fournie gratuitement.**
Mesuré : **−0,04 ms/pas** → **+0,2 %**. C'est nul, et c'est déjà la borne haute
puisque l'activation y est supposée gratuite.

**B — int8 sur les 4 familles gagnantes seulement** (`gdn.in_proj_qkvz`, `hc.up`,
`gdn.out_proj`, `qsa.qkv_proj`).
`0,297` à `0,366` ms/pas → **+1,7 à +2,1 %** de débit (sur ~18,3 ms), soit 54,74 →
**≈ 55,7 à 55,9 tok/s/user**. C'est le **meilleur cas**, et il ne contient **aucune
rotation** : il ne demande que des poids int8 sur 4 familles et l'activation
fournie par le producteur.

**C — B, mais en payant une quantification dynamique par linéaire** (parce que
l'échelle statique ne suffit pas, ou parce que le producteur n'est pas modifié).
103,6 lancements GEMM/pas (L1 `dense-inv-c8.txt`) × ~7,6 µs par quantification
≈ **+0,79 ms/pas** — 7,6 µs étant la moyenne implicite si la quantification pèse
les ~7 % du temps kernel mesurés en décodage (L6 §4) répartis sur ces 103
lancements. Net : `+0,30 − 0,79 = −0,49 ms/pas` → **−2,7 %**. Perdant.

### 9.3 Ce que la rotation ajoute (ou retire)

**Si la rotation n'est pas fusionnée** : 161 lancements/pas de plus (`hc.inject` 80
+ `hc.up/mixer.up` 81, L4) × 6,83 µs de plancher = **+1,10 ms/pas** → **−6,4 %**.
Le chantier coûte 4× son propre gain.

**Si la rotation est fusionnée dans l'épilogue du producteur** (le seul chemin qui
marche, cf. S7) : chez nous, `_hc_combine_norm` (0,374 ms/pas, 82 appels) et
`_hc_silu` (0,358 ms/pas, 84 appels) écrivent déjà l'activation (L1). Le surcoût
marginal serait de l'ordre de **0,66–2,30 % de la latence** (S7), soit **0,12 à
0,42 ms** sur notre pas. Comparé au gain de 0,30–0,37 ms, **le surcoût de la
rotation mange le gain entier dans le haut de la fourchette**. Il n'y a pas de
marge pour une campagne de checkpoint + calibration + qualité.

### 9.4 Les deux bloqueurs structurels, propres à notre modèle

**Bloqueur 1 — les experts int4 sont sur le chemin du résidu.**
Une rotation R1 du flux résiduel exige que **tous** les consommateurs du résidu
absorbent `Qᵀ` dans leur poids. Les experts MoE (256 experts × `w13`/`w2`, L5)
consomment le même résidu. Absorber `Qᵀ` dans un poids int4 = le **ré-quantifier**.
L'opérateur a déclaré ces poids intouchables ; et la seule alternative — dé-tourner
avant le MoE — ajoute un lancement par couche MoE (41,6/pas) ≈ **+0,28 ms/pas**,
soit à peu près le gain entier.
C'est le point que QuaRot n'a jamais traité : le MoE est explicitement du travail
futur (S2 §6).

**Bloqueur 2 — notre résidu n'est pas un résidu, c'est un hyper-connection à porte
élément par élément.** Dans `vllm/models/qwen4_exp/common/hyperconnection.py`
(`GatedResidual.mix`, l. 200-230), le flux fait :

```
GroupedGemmaRMSNorm par flux → Linear(hc_count·hidden → hc_lowrank) → SiLU
→ Linear(→ hc_count·hidden) → sigmoid → produit élément par élément avec l'entrée
normalisée → moyenne sur les flux
```

Le `sigmoid` puis le **produit élément par élément** sont entre le résidu et tous
ses consommateurs. Or `diag(g)(x Q) ≠ (diag(g) x) Q`. Donc **R1 ne survit pas** à
la traversée d'un hyper-connection : la rotation devrait être **re-faite en ligne à
chaque frontière de bloc**. Notre architecture est, sur ce point, plus hostile que
LLaMA ; c'est un fait de code, pas une hypothèse.

### 9.5 Verdict chiffré

**Gain réeliste du chantier complet : entre −6 % et +2 %. Le meilleur cas (+2,1 %)
est atteint sans rotation.** Ce n'est pas un levier qui mérite un chantier ; c'est
un résidu d'optimisation à prendre si un checkpoint int8 arrive par ailleurs.

---

## 10. L'expérience décisive la moins chère

Elle est **unique** et elle ne demande **aucun checkpoint, aucune rotation,
aucun noyau nouveau** : rejouer le microbench 3 bras existant (L3, 14 familles ×
n=1..8) en ajoutant **un quatrième bras** où l'activation int8 est produite par un
producteur fusionné (échelle dynamique par token calculée dans l'épilogue), pour
les **4 familles gagnantes seulement**, et mesurer le Δ **de bout en bout** (ITL à
c=8), pas la somme de deltas de microbench.

Pourquoi c'est décisif : L3 dit explicitement que `0,2973` et `0,3666` ms/pas sont
« des sommes de deltas de microbenchmark, pas des gains ITL démontrés ». Tant que
le Δ de bout en bout n'est pas ≥ 0,30 ms/pas, le reste du chantier (rotation,
calibration, qualité) n'a aucune base.

Coût : **une session `gpu-test`**, formes synthétiques, deux images, un env var.
Une passe de chaque côté, plus la batterie de dégénérescence n=1,4,8,16.

Si et seulement si ce Δ tient : deuxième expérience, encore sans noyau — un
*hook* de fake-quant en bf16 qui applique rotation + échelles statiques sur les 4
familles et mesure la perplexité et les jeux de tâches. Elle tranche la question
qualité pour quelques heures de GPU, avant d'écrire la moindre ligne de CUDA.

---

## 11. Plan d'implémentation, si l'on y va quand même

Dans l'ordre de rentabilité décroissante, et en restant sur le mécanisme
idiomatique du dépôt :

1. **Activation fournie par le producteur, sans rotation ni dtype nouveau.**
   Le contrat existe déjà : `vllm/model_executor/layers/fusion/quant_activation.py`
   (`QuantizedActivation`, `expose_input_quant_key`, `get_input_quant_key`), et il
   est **déjà branché sur la famille qui gagne** :
   `qwen_gdn_linear_attn.py:1600` accepte un `qkvz_input: QuantizedActivation`.
   Il ne manque que le producteur qui émet l'int8. C'est le seul sous-chantier dont
   le gain (≤2 %) est mesuré, et il ne dépend d'aucune rotation.
2. **Poids int8 sur les 4 familles** : décision de checkpoint (comme pour le
   dense int8 déjà chiffré dans `DENSE-LINEAR-PROPOSAL.md` §5.2), pas de code.
3. **Rotation + statique** : ne l'engager que si (1) et (2) sont faits *et* si la
   qualité W8A8 dynamique ne suffit pas. Mécanisme : `register_quantization_config`
   (`vllm/model_executor/layers/quantization/__init__.py:65`) pour une méthode
   `convrot_int8`-like, `is_static_input_scheme=True` +
   `layer.input_scale` (déjà supporté par
   `compressed_tensors_w8a8_int8.py:106-120`), et le repli de la rotation dans les
   poids au chargement (`process_weights_after_loading`). Les sites R4 non
   repliables exigeraient une rotation en ligne — c'est là que le budget de 0,30 ms
   disparaît (cf. §9.3).

Ce qui **interdit** le plan « QuaRot complet » chez nous, à écrire dans le brief de
tout worker qui le tenterait : les experts int4 (§9.4, bloqueur 1) et la porte
élément par élément des hyper-connections (§9.4, bloqueur 2).

---

## 12. Qualité — leurs mesures, et nos risques propres

### 12.1 Ce que les sources mesurent

| configuration | mesure | source |
|---|---|---|
| W8A8 RTN, rotation | **lossless** (6 et 8 bits), sans calibration | S2 abstract |
| W4A4 Llama-2-70B | −0,29 à −0,47 ppl WikiText-2, 99 % du zero-shot | S2 |
| W4A4KV4 Llama-2-7B, SpinQuant | −2,9 pts vs FP (contre −19,1 pour LLM-QAT) | S3 |
| **W8A8 per-tensor STATIQUE, sans rotation, Llama-3-8B** | **253,27** de perplexité (inutilisable) | S6 |
| **W8A8 per-tensor STATIQUE + QuaRot, Llama-3-8B** | **6,70** (FP = 6,14) | S6 |
| **W8A8 poids per-canal + act per-tensor STATIQUE + Smooth/Rotation, Llama-3.1-8B-Instr** | **8,58** (FP = 7,2155) | S6 |
| **W8A8 poids per-canal + act per-token DYNAMIQUE, même modèle** | **7,27** (le meilleur de la table) | S6 |
| **W8A8 STATIQUE + QuaRot (R1+R2 seuls), Qwen2-7B** | **123,25** — le R4 est impossible (Hadamard indisponible pour cette dimension) | S6 |
| rotation mal placée sur ViT W4A4 | jusqu'à −19 pts top-1 ; DINOv3 tombe au hasard | S7 |

Lecture : la rotation **rend le statique utilisable** (253 → 6,70 : c'est un
résultat net et c'est la validation de la thèse), mais **le statique reste
strictement pire que le per-token dynamique** (+1,3 ppl sur Llama-3.1-8B ; +0,56
sur Llama-3-8B), et il **s'effondre** quand une rotation indispensable n'est pas
applicable (Qwen2-7B : 123). Le dernier point est directement pertinent : nos
dimensions sont des puissances de deux par rang (hidden 2048, MoE inter 512,
`gate_up` N=1024, L5) donc **R4 est dimensionnellement possible** chez nous — mais
il faudrait R4 et R1, et R1 est bloqué par §9.4.

### 12.2 Nos risques propres

**Flux résiduel / hyper-connections.** Au-delà du bloqueur de repli (§9.4), il y a
un risque de *qualité* : la rotation agit sur `hc_count · hidden` (les flux sont
empilés) et chaque flux a sa propre norme (`GroupedGemmaRMSNorm`,
`hc_per_branch_norm`). Une rotation appliquée **identiquement** à tous les flux est
inoffensive pour la moyenne, mais la porte sigmoïde, elle, est calculée *depuis* le
flux tourné : elle serait numériquement identique (le linéaire absorbe `Q`) — sauf
que le produit avec l'entrée normalisée, lui, change de base. Un fake-quant en
bf16 sur le modèle réel est le seul moyen de le savoir ; la théorie ne tranche pas.
Statut : **NON ÉTABLI**.

**GDN (attention linéaire à état récurrent).** La réponse courte : la rotation y
est **inutile et non nécessaire**, et l'état récurrent ne se « rotate » pas comme
un GEMM.

- Mécaniquement : la rotation du flux résiduel se replie dans `W` de
  `in_proj_qkvz` et dans `out_proj` ; le noyau récurrent, lui, ne voit que
  `q, k, v, z` — **inchangés** — donc l'état `S` vit dans l'espace des têtes, pas
  dans l'espace du résidu. Il n'y a rien à tourner *dans* la récurrence. (Dérivation
  sur le code : `qwen_gdn_linear_attn.py` ; l'état est mis à jour par
  `S ← decay·S + β·v kᵀ`, linéaire en `v` à coefficients `(q,k,β)` près.)
- Empiriquement : S9 mesure que **la moitié récurrente est la moitié facile** —
  NVFP4 W4A4 sur les 496 linéaires, GDN inclus, sans rotation, à −0,52 pt de la
  moyenne 5 tâches vs BF16, et « the delta-rule recurrence bounds injected
  quantization noise at a **flat plateau** over 32K tokens ». Leurs portes
  `decay`/`write-strength` sont les couches **les moins** sensibles (un saut de
  ~11 % d'erreur GEMM devient ~2 % en sortie).
- Le piège à retenir : S9 documente qu'un **GEMM fusionné** qui sert des modules
  calibrés séparément **applique silencieusement le mauvais scale global**. Notre
  `gdn.in_proj_qkvz` est exactement un GEMM fusionné (q, k, v, z en une projection).
  Si un jour on quantifie le GDN avec des échelles par module, il faudra vérifier
  l'harmonisation — c'est un défaut silencieux, pas une erreur visible.

**MoE.** Hors périmètre publié de QuaRot (S2 §6). Et nos poids sont int4 : la
littérature « experts quantifiés + rotation » n'existe pas pour ce cas.

---

## 13. Ce qui n'est pas établi

- **Aucune source ne mesure le Δ de bout en bout de int8 sur *nos* formes**, ni
  avec activation fusionnée ni avec échelle statique. L3 le dit explicitement de
  ses propres chiffres.
- **Aucune source ne mesure le coût d'une rotation fusionnée sur un décodeur
  MoE + hyper-connections.** S7 mesure 0,66–2,30 % sur des encodeurs ViT, à
  batch 1 et 8, sur une charge compute-bound ; l'extrapolation à notre pas
  launch-bound est une **hypothèse**, pas un fait.
- **Aucune mesure de qualité sur Qwen4-35B-A3B** en W8A8 statique + rotation. Les
  seules mesures publiques de statique+rotation sont Llama (utilisable) et Qwen2-7B
  (123 de perplexité, R4 impossible) — deux extrêmes.
- **Le devenir de l'amax sous rotation, quantifié** : je n'ai trouvé aucun papier
  qui publie la *stabilité inter-entrées* de l'amax après rotation (écart-type sur
  un jeu de calibration, par couche). Les numéros de S6 prouvent que le statique
  *marche*, pas *à quel point l'amax est stable*. C'est le trou le plus gênant de la
  littérature pour la thèse défendue.
- **W8A16** : le +1,7 ms/pas que nous mesurons est cohérent avec S8 (20–90 % de
  surcoût de déquantification dans la boucle principale) mais n'est pas la même
  mesure ; je ne l'ai pas ré-attribué.

---

## 14. Glossaire

- **amax** — amplitude maximale d'un tenseur (`max |x|`), qui fixe l'échelle d'une
  quantification symétrique.
- **bf16** — *brain floating point*, 16 bits, format des activations/poids non
  quantifiés chez nous.
- **ConvRot / RHT** — rotation par groupes de canaux au moyen d'une matrice de
  Hadamard **régulière** (*regular Hadamard transform*), complexité linéaire.
- **CDNA2 / gfx90a** — architecture des AMD Instinct MI200/MI210 ; pas de FP8, pas
  de FP4.
- **FWHT** — *fast Walsh–Hadamard transform*, la transformée en `O(n log n)`.
- **GDN** — *gated delta net*, l'attention **linéaire** à état récurrent de notre
  modèle (familles `gdn.*`).
- **hc / hyper-connection** — flux résiduel dédoublé en `hc_count` copies, mélangées
  par un linéaire de rang faible et une porte sigmoïde (familles `hc.*`).
- **ISA** — *instruction set architecture*, ici la référence AMD du MI200.
- **ITL** — *inter-token latency*, la latence par token en décodage.
- **MFMA** — *matrix fused multiply-add*, l'instruction matricielle AMD ;
  `v_mfma_i32_16x16x16i8` = int8×int8 → int32.
- **MoE** — *mixture of experts* ; ici 256 experts, poids int4, noyau
  `moe_gemm_w4a8`.
- **PLE** — *per-layer embedding*, famille `ple.kv_proj` de notre modèle.
- **QSA** — l'attention creuse (*sparse attention*) de notre modèle, familles
  `qsa.*`.
- **RMSNorm** — normalisation par la moyenne quadratique, avec gain diagonal.
- **RoPE** — *rotary positional embedding*, encodage de position par rotation des
  couples `q/k` — à ne pas confondre avec les rotations de quantification.
- **SwiGLU** — MLP à porte `SiLU(gate)·up`, l'activation de notre modèle (et la
  raison pour laquelle le défaut de la ligne « tout-uns » de S7 ne nous concerne
  pas).
- **W4A8 / W8A8 / W4A16** — poids 4 bits + activations 8 bits, etc.
- **W8A16** — poids int8, activations bf16 ; chez nous **+1,7 ms/pas**.
