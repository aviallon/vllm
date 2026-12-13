# Qualité — la rotation de quantification, par largeur de bits, et ce qu'elle peut chez nous

Complément à `research/int8-convrot/REPORT.md` (qui traitait la **vitesse**). Ici la
question est : **combien de qualité la rotation récupère-t-elle, à largeur de bits
égale, et y a-t-il quelque chose à récupérer chez nous ?**

Angle imposé par l'opérateur : l'intérêt premier de ConvRot est la **qualité**, pas
la vitesse.

Aucun GPU. Toutes les mesures externes ont leur URL, consultée pendant la session.
Les chiffres marqués **CALCUL** sont les miens (démarche explicitée).

**Correction d'un chiffre du rapport précédent** : j'y citais « 7 % de surcoût » pour
la rotation de QuaRot (mesure par couche, Fig. 6 de QuaRot). FlatQuant mesure le
coût **de bout en bout** des trois Hadamard en ligne de QuaRot : **0,26× de
ralentissement**, contre 0,07× pour sa propre transformation fusionnée (S14 §4.4).
Le 7 % était un plancher par couche ; le coût réel d'un QuaRot non fusionné est
**~26 %**. Cela ne change pas le verdict vitesse (il le renforce), et c'est le seul
point du rapport précédent à corriger.

---

## 0. Verdict qualité

**Trois réponses, dans l'ordre des questions posées.**

**(i) La rotation peut-elle améliorer NOTRE qualité ? Non — pas dans l'état actuel
du modèle.** Nos tenseurs sont soit en **bf16** (tout le dense, donc sans erreur de
quantification à récupérer), soit **déjà au plancher utilisable** (experts W4A8 :
poids int4 GPTQ per-canal + groupe 128, activations int8 dynamiques par token). La
rotation ne récupère une erreur que là où il y a une erreur ; il n'y en a pas sur le
dense (bf16) et la seule marche restante chez les experts est **A8 → A4**, qui est
strictement *plus* basse en précision, pas moins.

**(ii) Le chemin « W4A4-experts-avec-rotation » est-il crédible ? Non, et pour une
raison matérielle avant d'être statistique.** gfx90a **n'a aucune instruction
matricielle int4** : les MFMA entiers de la CDNA2 prennent des entrées **I8** (`V_MFMA_I32_32X32X8I8`, `V_MFMA_I32_16X16X16I8`, …), et le seul opcode int4 est
`V_DOT8_I32_I4`, une instruction **VALU** (dot-product scalaire, pas un cœur
matriciel). Un W4A4 doit donc déballer en int8 et tourner sur le même MFMA i8 :
c'est exactement ce que la doc de `convrot_int4` dit de Hopper — « it saves memory
but is **not faster** than `convrot_int8` there ». Et les octets d'activation de
notre MoE sont négligeables devant les poids (voir §5.4). Donc W4A4-experts =
**aucun gain de vitesse, une perte de qualité garantie**.

**(iii) Si l'écart W4A8↔BF16 est du bruit, le chantier a-t-il un objet ? La
prémisse est fausse : l'écart n'est pas « du bruit », il est *non mesuré*.** Nos
deux tests sont sous-alimentés d'un facteur 10 à 20 : à n=1140, MMLU ne peut
détecter que **2,42 pp** à 80 % de puissance (l'écart observé est 0,53 pp) ; à
n=150, GSM8K ne peut détecter que **7,04 pp** (l'écart observé est 2,67 pp). Les
intervalles de confiance à 95 % sont **[−2,23 ; +1,17] pp** (MMLU) et
**[−7,59 ; +2,27] pp** (GSM8K) : ils **contiennent les effets publiés** d'un W4A4
sur MoE, qui valent −2,2 à −3,5 pp (§3). Autrement dit, nos données ne distinguent
pas « W4A8 est propre » de « W4A8 est aussi abîmé que la littérature le prédit ».

**Conséquence pratique** : avant tout chantier de rotation, le travail à faire est
une **évaluation correctement dimensionnée** (~1 000 questions GSM8K, ou ~6 700
MMLU pour 1 pp), pas un noyau. C'est le seul « chantier qualité » que les chiffres
autorisent aujourd'hui — et il coûte des heures d'eval, pas des semaines de CUDA.

---

## 1. Sources

| # | source | ce qu'elle établit | statut |
|---|---|---|---|
| S1 | SmoothQuant `https://ar5iv.labs.arxiv.org/html/2211.10438` | W8A8 per-tensor statique ; per-token « helps little » | CONFIRMÉ |
| S2 | QuaRot `https://arxiv.org/html/2404.00456v1` | W8A8 **lossless** ; W4A4 Llama ≤0,63 ppl ; MoE = travail futur ; ablation poids-seuls jusqu'à 2,65 ppl | CONFIRMÉ |
| S3 | SpinQuant `https://arxiv.org/html/2405.16406v1` | rotations apprises ; −2,9 pts W4A4KV4 sur Llama-2-7B ; variance 13 pts entre rotations | CONFIRMÉ |
| S4 | ConvRot `https://arxiv.org/html/2512.03673` | W4A4 DiT, groupes de largeur puissance de quatre, **aucune mesure texte/LLM** | CONFIRMÉ |
| S5 | vLLM-Omni `convrot_int8` `https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/quantization/convrot/` | les chiffres « 10,2 % → 1,25 % » et « 77 % → 22 % » sont **sur couches synthétiques DiT-like** ; validation réelle = PSNR vidéo ; « Hopper … not faster » | CONFIRMÉ |
| S6 | AMD Quark rotation `https://quark.docs.amd.com/latest/pytorch/tutorial_rotation.html` | le statique per-tensor passe de 253,27 à 6,70 par rotation (Llama-3-8B) ; **123,25** sur Qwen2-7B ; per-token dynamique = 7,27 | CONFIRMÉ |
| S7 | arXiv 2611.37100 (Hadamard instables sur ViT) | ligne « tout-uns » ; **SwiGLU exempté** ; échelle statique utilisable si rotation fusionnée | CONFIRMÉ |
| S8 | QServe `https://arxiv.org/html/2405.04532v2` | en W8A8 la déquantification est dans l'épilogue | CONFIRMÉ |
| S9 | arXiv 2609.04098 (Gated DeltaNet en NVFP4) | la moitié récurrente est la **facile** ; le bruit ne s'accumule pas ; portes les moins sensibles | CONFIRMÉ |
| S10 | ISA CDNA2/MI200 (PDF AMD) | **aucune MFMA int4** ; `V_DOT8_I32_I4` = VALU | CONFIRMÉ |
| S11 | EAQuant, arXiv 2506.13329 (`https://arxiv.org/html/2506.13329v3`) | W4A4 sur 3 MoE réels, DuQuant (rotation) comme base ; **routeur gardé en W8A8** ; le transform par expert **ne peut pas être absorbé** | CONFIRMÉ |
| S12 | FlatQuant, arXiv 2410.09426 (`https://arxiv.org/html/2410.09426v2`) | table W4A4 comparative (QuaRot/SpinQuant/FlatQuant), calibration 0,9 h, coût de rotation 0,26× vs 0,07× | CONFIRMÉ |
| S13 | FlatQuant GitHub `https://github.com/ruikangliu/FlatQuant` | table W4A4 wiki/C4/QA (S12 la reprend) + **DeepSeek V3/R1 (MoE) MMLU et AIME** | RAPPORTÉ (README, non revu) |
| S14 | arXiv 2604.06515 (MoE mixed-precision, IBM/RPI) | sensibilité par expert ; la métrique « changement de norme du routeur » | CONFIRMÉ |
| L1 | `research/w4a8-c8-band/REPORT.md`, `vllm-c8-opt/research/w4a8-c8-dispatch/REPORT.md` | nos temps de pas, le fit, les buckets | mesure locale |
| L2 | `W4A8-QWEN4-RUN.md` (ce dépôt) | **nos échelles experts : fp32 `[E, N, K/128]`, groupe 128 sur K, symétrique, `s = max|w|/7`, codes ∈ [−7,7]** | mesure locale |
| L3 | `research/w4a8-c8-band/evidence-c8-prof-1/dense-inv-c8.txt` | le dense servi est en `unsigned short` = **bf16** ; aucun noyau int8 dense | mesure locale |
| L4 | brief opérateur (marges du routeur) | marge moyenne 8ᵉ-vs-9ᵉ = **0,038** ; **33 %** des marges ≤ 0,001 | fourni, non re-mesuré ici |

---

## 2. Le gain de qualité de la rotation, par largeur de bits

### 2.1 Le tableau qui répond à la question (W4A4, texte réel)

WikiText-2, perplexité ↓, quantifications **poids ET activations en 4 bits**, table
publiée par FlatQuant (S12/S13, Table 1) qui re-joue les bases QuaRot et SpinQuant
sur les mêmes modèles :

| méthode | 2-7B | 2-13B | 2-70B | 3-8B | 3-70B |
|---|---|---|---|---|---|
| FP16 (référence) | 5,47 | 4,88 | 3,32 | 6,14 | 2,86 |
| **SmoothQuant** (sans rotation) | **83,12** | 35,88 | 26,01 | **210,19** | 9,60 |
| OmniQuant | 14,74 | 12,28 | — | — | — |
| AffineQuant | 12,69 | 11,45 | — | — | — |
| **QuaRot** (Hadamard aléatoire, RTN) | **8,56** | 6,10 | 4,14 | 10,60 | **55,44** |
| **SpinQuant** (rotations apprises, RTN) | **6,14** | 5,44 | 3,82 | 7,96 | 7,58 |
| **FlatQuant** (transforms apprises, RTN) | **5,79** | **5,12** | **3,55** | **6,98** | **3,78** |

Et l'accuracy zero-shot moyenne (Table 3 de la même source), même réglage W4A4 :

| méthode | 2-7B | 2-13B | 2-70B | 3-8B | 3-70B |
|---|---|---|---|---|---|
| FP16 | 69,79 | 72,55 | 77,05 | 73,23 | 79,95 |
| QuaRot (RTN) | 57,73 | 66,25 | 73,47 | 61,34 | 35,36 |
| SpinQuant (RTN) | 63,52 | 68,56 | 75,09 | 66,98 | 65,66 |
| FlatQuant (RTN) | 67,96 | 71,42 | 76,62 | 71,23 | 79,01 |

**Combien de points la rotation récupère-t-elle, à largeur égale ?** En W4A4 sur
LLaMA-2-7B, en perplexité : sans rotation **+77,65** ; Hadamard aléatoire **+3,09** ;
rotations apprises **+0,67** ; transforms apprises **+0,32**. En accuracy :
**−12,06 pts** sans rotation → **−6,27** (QuaRot) → **−1,83** (FlatQuant).

Trois lectures, et la troisième est la plus importante pour nous :

1. **la rotation est le seul mécanisme qui rend le W4A4 utilisable** : sans elle, la
   perplexité est à 83 (2-7B) ou 210 (3-8B) — c'est-à-dire rien ;
2. **la qualité de la rotation compte autant que son existence** : +6,27 → +1,83 pts
   entre un Hadamard aléatoire et une transform apprise, et sur LLaMA-3-70B le
   Hadamard aléatoire **s'effondre** (55,44 de perplexité contre 2,86 en FP16) là où
   SpinQuant tient 7,58 et FlatQuant 3,78. C'est la version mesurée du « 13 points
   d'écart entre rotations » de SpinQuant (S3) ;
3. **à 8 bits, la rotation n'apporte rien** : QuaRot écrit noir sur blanc que sa
   quantification **6 et 8 bits est lossless** (S2, abstract). La rotation à 8 bits
   ne sert qu'à *baisser le coût* (échelles plus grossières, statique per-tensor —
   §4), pas à améliorer la précision.

### 2.2 Jusqu'à quelle largeur la rotation rend-elle la quantification utilisable ?

| largeur | utilisable après rotation ? | preuve |
|---|---|---|
| **W8A8** | oui, et **lossless** même sans rotation-perte | S2 (abstract) ; S6 : le statique per-tensor seul donne 253, la rotation le ramène à 6,70 |
| **W8A8 statique per-tensor** | oui **avec** rotation, non sans | S6 (Llama-3-8B : 253,27 → 6,70) ; mais **123,25 sur Qwen2-7B** quand R4 est impossible |
| **W4A4** | oui, avec rotation apprise, **sur du dense** | S12 : < 1 % de chute sur LLaMA-3-70B |
| **W4A4 sur MoE** | oui mais **coûteux** : −2,2 à −3,5 pts | S11 §3 |
| **W3A4 / W3A3** | **non** | S11 : DuQuant 3-3 sur Mixtral = 11,18 de perplexité (contre 3,84 en FP) ; 2-4 = 7 626 |
| **W2A4** | non | S11 : 7 626 / 8 279 de perplexité |

Le plancher pratique est donc **W4A4**, et il n'est atteignable qu'avec une rotation
*apprise ou au moins régulière et fusionnée*, jamais avec un Hadamard aléatoire sur
un gros modèle.

### 2.3 Les chiffres de ConvRot, vérifiés — et ce qu'ils ne disent pas

L'opérateur cite « erreur INT8 de 10,2 % → 1,25 %, W4A4 de 77 % → 22 % ». **Vérifié,
et requalifié** : ces nombres ne sont pas dans le papier, ils sont dans la
documentation d'implémentation (S5), et leur protocole est explicite :

> « On **synthetic layers with DiT-like outlier channels**, rotation cuts the INT8
> output error from 10.2 % to 1.25 % and the W4A4 error from 77 % to 22 %. »

Donc : **couches synthétiques, fabriquées pour ressembler à un DiT**. Ce n'est ni du
texte, ni même des activations réelles de DiT. La validation sur modèle réel de cette
implémentation est une **PSNR vidéo** (MiniMax-H3, 2×H200) : BF16 référence,
`int8` sans rotation 12,6/22,3 dB, `convrot_int8` 16,6/30,8 dB, `convrot_int4` mixte
11,9/11,5 dB (S5). La rotation y gagne **~4 dB de PSNR moyen et ~8,5 dB sur la
dernière image** — un effet réel et fort, mais sur de la vidéo.

**Le papier ConvRot lui-même ne publie aucune mesure texte/LLM** : tous ses résultats
sont FLUX.1-dev (S4 §5). Sa contribution revendiquée est la réduction du coût de la
rotation (`O(K²)` → `O(K)`) et le traitement des outliers **en ligne** (row-wise) des
DiT, pas un gain de précision sur LLM. À noter aussi : ConvRot **amplifie** les
outliers quand on lui donne une Hadamard Sylvester classique sur un DiT — « the
standard transform amplifies outliers (max = 106.19) while the group-wise regular
transform suppresses them (max = 9.26), compared to the original (max = 14.48) »
(S4, Fig. 3). La rotation n'est pas monotone en qualité : une mauvaise rotation
**dégrade** au-delà du non-tourné.

---

## 3. Le cas MoE — la section qui décide

### 3.1 Oui, la littérature tourne les experts (le « future work » de QuaRot est fait)

QuaRot écrivait « extending the method to mixture-of-experts architectures » comme
perspective (S2 §6). Depuis, deux familles existent :

- **DuQuant** (rotation par blocs + permutation zigzag) est appliqué aux MoE réels et
  sert de **base SOTA** dans S11, sur OLMoE-7B, DeepSeek-MoE-16B et Mixtral-8x7B ;
- **FlatQuant** livre des checkpoints W4A4 pour **DeepSeek V3 et R1** (S13).

### 3.2 Ce que ça coûte, mesuré sur trois MoE réels (S11, Table 1)

Réglage W4A4 (poids et activations 4 bits), **routeur en W8A8**, perplexité
WikiText-2 / C4 et moyenne de 7 tâches :

| modèle | état | PPL wiki | PPL C4 | moy. QA |
|---|---|---|---|---|
| **Mixtral-8x7B** | FP16 | 3,84 | 6,98 | **76,58** |
| | DuQuant W4A4 | 4,47 | 7,47 | **73,06** (−3,52) |
| **DeepSeek-MoE-16B** | FP16 | 6,51 | 9,10 | **69,44** |
| | DuQuant W4A4 | 7,10 | 9,85 | **65,87** (−3,57) |
| **OLMoE-7B** | FP16 | 7,49 | 10,52 | **70,28** |
| | DuQuant W4A4 | 8,64 | 11,51 | **66,69** (−3,59) |

Et les corrections « expert-aware » de EAQuant récupèrent **+1,15 à +1,37 pt** de ces
3,5 : il reste **−2,2 à −2,4 pts** sous le FP16. C'est le meilleur état de l'art
publié pour « rotation + W4A4 sur un MoE réel, en texte ».

Le cas grand modèle (FlatQuant, S13) : DeepSeek V3-Base **MMLU 87,10 (FP8) → 86,32
(W4A4)**, soit **−0,78 pt** ; DeepSeek **R1 AIME2024 79,8 → 73,3**, soit **−6,5 pts**.
Les tâches de raisonnement paient beaucoup plus que le MMLU — cohérent avec le fait
que nos deux métriques les plus sensibles sont GSM8K et les jeux de raisonnement.

### 3.3 Le routeur : il est **protégé**, et c'est un fait de la littérature

Deux sources indépendantes, même conclusion :

- S11 garde « **the router layer … quantized with W8A8** » dans *toutes* ses
  configurations W3A3/W2A4/W4A4, et son ablation (Table 4) mesure ce que coûte de
  descendre le routeur à 4 bits : sur OLMoE en `w3a4`, routeur `Rw8a8` = 63,30 de
  moyenne, routeur `Rw4a4` = **63,00** — 0,3 pt de perte *avant* correction, et leur
  alignement de cohérence de routage (EA-RCA) récupère +0,90 à +1,28 pt ;
- S11 §2.1❷ est explicite sur le mécanisme : « the routing layers … exhibit
  **extreme sensitivity to quantization perturbations** … minute deviations in gating
  scores can distort the top-k selection logic, causing token misrouting and
  cascading performance degradation ».

### 3.4 Le point structurel qui tue le « par expert » chez nous

S11 §2.2, sur l'impossibilité d'absorber un transform par expert (citation exacte,
c'est l'argument le plus important de cette section) :

> « the original activation smoothing method requires per-expert smoothing vectors
> {sⁱ} … the activation scaling operation **xⁱ diag⁻¹(sⁱ) must be dynamically
> executed after expert selection**, introducing O(kd) computational overhead per
> token … the preceding normalizing layer (i.e. RMSNorm and LayerNorm) **can only
> absorb one vector** before inference. »

Un vecteur diagonal, déjà, ne peut pas être absorbé par le producteur partagé parce
que **le routage est dynamique par token**. Une **rotation** est une matrice : elle
est strictement plus coûteuse à appliquer après routage (`O(k·d·b)` au lieu de
`O(k·d)`). Donc, chez nous :

- **rotation partagée par tous les experts** (une seule R) : absorbable, mais
  seulement en ré-écrivant les 256 poids d'experts (ré-quantification), et il faut
  alors que le producteur du résidu émette déjà l'activation tournée — or notre
  producteur est le `mix` d'hyper-connection, qui n'est pas un linéaire (cf.
  `REPORT.md` §9.4, bloqueur 2) ;
- **rotation par expert** : non absorbable par construction, coût `O(k·d·b)` par
  token après routage — c'est exactement ce que S11 refuse et contourne par une
  agrégation en un vecteur **unique**.

Et le routeur, lui, est sur le chemin : il consomme le même résidu. Sa protection en
W8A8 (ou mieux) n'est donc pas optionnelle.

---

## 4. Coût de la calibration — aucun ne demande de ré-entraînement

| méthode | échantillons | temps | GPU | données de domaine ? | ré-entraînement ? |
|---|---|---|---|---|---|
| **QuaRot** | 128 × WikiText-2, 2048 tokens (GPTQ) ; rotation **data-free** | modification 5 min + GPTQ 2 h (Llama-2) | 1×A100 | non (WikiText suffit) | **non** (PTQ) |
| **SpinQuant** | 800 × WikiText-2 | **1,25 h** (2-7B), 1,39 h (3-8B), 2,36 h (13B), **12 h / 8×A100** (70B) | 1 à 8 A100 | non ; robuste à 128 échantillons | **non** (poids gelés, seules les rotations sont optimisées) |
| **FlatQuant** | 128 phrases WikiText-2, 2048 tokens, 15 époques, bsz 4 | **0,90 h** (LLaMA-3-8B), 1,15 h (2-7B), 6,15 h (3-70B) ; **26 GB** | 1 GPU | non : WikiText / C4 / Pile donnent 6,98–7,04 de PPL | **non** (transforms apprises, poids figés) |
| **ConvRot** (`vLLM-Omni`) | **zéro** : rotation Hadamard fixe, quantification en ligne RTN | quelques minutes de chargement | 1 GPU | non | **non** ; mais « checkpoints are not serialized », quantifié à chaque chargement |

Sources : S2 §4.2 et §5.1 (QuaRot : 128 échantillons, 2 h de GPTQ, « no re-training
steps ») ; S3 §4.1 et §A.2 (SpinQuant, 100 itérations, 800 échantillons) ; S12 §4.1
et Table 8 (FlatQuant, 0,9 h, 26 GB) ; S5 (ConvRot : « Weights are quantized online;
ConvRot checkpoints are not serialized »).

**Aucun drapeau rouge « requires retraining »** : les quatre sont du post-training
quantization, poids gelés. Le coût réel est de **1 à 6 heures de GPU par modèle**
(12 h pour un 70B sur 8 GPU), et FlatQuant démontre en plus que le jeu de calibration
n'a pas besoin d'être du domaine (PPL 6,98 → 7,04 entre WikiText, C4 et Pile).

---

## 5. Contraintes de notre format

### 5.1 Ce que porte réellement un expert chez nous (L2)

- `gate_up_proj_scale` / `down_proj_scale` : **fp32, `[E, N, K/128]`** — une échelle
  **par canal de sortie ET par groupe de 128 le long de K** ;
- quantification **symétrique**, `s = max|w| / 7`, codes `clamp(round(w/s), −7, 7)`,
  erreur `≤ s/2` par construction ;
- le chemin gfx90a **force `group_size == 128`** ; layout V5 épinglé (nibbles,
  gate/up entrelacés) ;
- volumétrie : **1548 tenseurs**, dont **82 tenseurs d'experts `I8`** avec leurs 82
  échelles `F32` soeurs (par couche MoE × rang).

### 5.2 Une rotation sur K change-t-elle la structure des échelles de groupe ?

**Non, si — et seulement si — les blocs de rotation sont alignés sur les frontières
des groupes de 128.** Démonstration (mécanique, pas de source) : le GEMM déquantifie
par groupe,

```
out[t,n] = Σ_g  a_scale[t] · b_scale[n,g] · Σ_{k∈g} q_a[t,k] · q_w[n,g,k]
```

et si l'activation et le poids sont tournés par la **même** matrice orthogonale
`R_g` restreinte au groupe `g`, alors
`Σ_{k∈g} (aR_g)_k (R_gᵀ w)_k = Σ_{k∈g} a_k w_k` **exactement**. La somme partielle
par groupe est préservée : le contrat de déquantification par groupe est intact.

Ce qui **change**, c'est la *valeur* de `max|w[k∈g]|`, donc les échelles : il faut
**ré-quantifier** (recalculer `s` et les codes) — la rotation doit être appliquée
**avant** la quantification, jamais après (sinon les codes ne représentent plus les
poids tournés). C'est l'ordre que suivent tous les papiers (rotation → quantif), et
c'est ce qui rend l'opération une **campagne de checkpoint**, pas un patch de noyau.

Conséquence sur le choix de largeur de bloc :

| largeur du bloc | compatible avec nos groupes de 128 ? |
|---|---|
| **64** (ConvRot, puissance de quatre) | **oui** — 2 blocs par groupe, alignement exact |
| 128 (Hadamard simple, puissance de deux) | oui — 1 bloc par groupe ; **mais 128 n'est pas une puissance de quatre**, donc indisponible avec la construction RHT régulière de ConvRot (S4 abstract, S5 « Power of four ») |
| **256 / 1024** (défauts de ConvRot) | **non** — un bloc chevauche 2 ou 8 groupes d'échelle ; la somme totale reste exacte, mais chaque `max|w[k∈g]|` devient un mélange, donc la granularité d'échelle g128 est dégradée |

C'est un point concret et vérifiable : **avec ConvRot, `rotation_group_size = 64` est
la seule valeur qui préserve la sémantique de nos échelles** ; le défaut de 256 les
brouille. (S5 documente d'ailleurs la règle de repli : « a layer whose input it does
not tile uses the largest smaller power of four that does ».)

### 5.3 Le routeur voit-il ses logits modifiés ?

**Algèbre : non, si son poids absorbe la rotation.** `logits = x W_gate` ; avec
`x → x R`, on pose `W_gate' = Rᵀ W_gate` et les logits sont identiques — exactement,
comme pour n'importe quel linéaire. La sélection top-8/256 est donc préservée **en
arithmétique exacte**.

**En pratique : oui, légèrement, par le re-arrondi.** `Rᵀ W_gate` doit être
re-matérialisé ; si le routeur est gardé en bf16 (mantisse 8 bits, demi-ulp relatif
`2⁻⁹ ≈ 0,002`), la perturbation relative du logit est de l'ordre de `ε` (les erreurs
des `K` termes s'ajoutent de façon incohérente), donc **~0,2–0,4 % de |logit|**. Avec
nos marges (moyenne 0,038 ; **33 % ≤ 0,001**, L4) et des logits d'ordre 1, une
perturbation de 0,002–0,004 **retourne la queue des quasi-égalités**. Ce n'est pas
catastrophique (une égalité à 0,001 signifie par construction que les deux experts
donnent presque la même chose), mais ce n'est pas « aucun effet » non plus.
**Statut : NON VÉRIFIÉ** — il n'existe aucune mesure de flips de routage sous
rotation dans la littérature que j'aie trouvée, et S11 traite le problème par
*apprentissage* (EA-RCA : minimiser la KL entre probabilités de routage FP et
quantifiées), pas par analyse.

Ce qui est **mesuré** et suffisant pour la décision : la communauté **protège le
routeur en W8A8** dans toutes ses configurations extrêmes (S11, Table 1 et Table 4),
et le descendre à 4 bits coûte déjà 0,3 pt sur OLMoE. Chez nous, le routeur est en
**bf16** — le noyau de routage du pas porte `topkGating<8, 256, 4, 16, 64, int,
__hip_bfloat16, …>` dans le recensement (`L3`, `dense-inv-c8.txt`) : toute rotation
du résidu l'expose à un re-arrondi qu'il ne subit pas aujourd'hui.

### 5.4 Note de vitesse, parce qu'elle décide du chemin W4A4

Le W4A4-experts est proposé comme « divise les octets d'activation par deux ». Ordre
de grandeur à c=8 (CALCUL, sur L2 et L3) : par appel MoE, l'activation est
`[M=8, K=2048]` = 16 k éléments = **16 kB en int8** (elle est **déjà int8**, c'est le
`moe_act_quant_kernel`) ; les poids touchés sont ~8 experts × (w13 + w2) ≈ **12 Mo en
int4**. Passer A8 → A4 économise **16 kB sur 12 Mo, soit ~0,1 %** des octets. Et le
MAC ne change pas : gfx90a n'a pas de MFMA int4 (S10). La doc de `convrot_int4`
confirme la conséquence sur une puce sans int4 matriciel : « it saves memory but is
**not faster** » (S5). Donc W4A4-experts = qualité en moins, vitesse identique.

---

## 6. GDN / état récurrent, sous l'angle qualité

**Ce qui est mesuré.** S9 quantifie un hybride Qwen3.8-27B (48 couches GDN, 16
d'attention) en NVFP4 W4A4 sur **les 496 linéaires, GDN inclus**, et obtient :

- écart au BF16 « dans le bruit de graine » : **−0,52 pt** de moyenne sur 5 tâches
  (MMLU-Pro, GSM8K, AIME'25, GPQA-Diamond, LiveCodeBench) ; perplexité 32K dont
  l'écart **se réduit** avec la position ;
- mécanisme : « the delta-rule recurrence **bounds injected quantization noise at a
  flat plateau** over 32K tokens and forgets a state impulse within hundreds of
  steps » — l'écriture écrase l'état le long de la direction de la clé courante ;
- et les portes `decay`/`write-strength`, réputées fragiles, sont **les couches les
  moins sensibles** (un saut d'erreur GEMM de ~11 % se compresse à ~2 % en sortie par
  `softplus`/`sigmoid`).

**Ce que ça implique pour la rotation.** L'état récurrent vit dans l'espace des têtes
(`S ← decay·S + β·v kᵀ`, `o = S q`) ; il ne contient **pas** le flux résiduel, donc
une rotation R1 du résidu se replie dans `W` de `in_proj_qkvz` et dans `out_proj`
sans jamais toucher `S`. Il n'y a donc **rien à tourner dans la récurrence** — et
surtout, il n'y a **rien à y gagner** : S9 montre que la récurrence est déjà la
partie indolore à quantifier.

**Ce qui n'est pas établi.** Aucune source trouvée qui quantifie **l'état** `S`
lui-même en dessous de 8 bits avec rotation, ni qui mesure l'effet d'une rotation
appliquée *à l'intérieur* d'une récurrence delta (ce qui n'aurait de toute façon pas
de sens : `S` est mis à jour par un produit extérieur, pas par une matrice fixe).
**Statut : NON ÉTABLI**, et sans enjeu identifié chez nous.

---

## 7. Notre écart mesuré, confronté honnêtement

### 7.1 Les chiffres

| benchmark | BF16 | W4A8 | écart | McNemar | n |
|---|---|---|---|---|---|
| MMLU | 0,8325 | 0,8272 | **−0,53 pp** | p = 0,54 | ~1140 |
| GSM8K | 0,9733 | 0,9467 | **−2,66 pp** | p = 0,29 | ~150 |

(Chiffres du brief opérateur ; non re-mesurés ici.)

### 7.2 (a) La rotation peut-elle récupérer un écart qui n'est pas établi ?

La question contient un piège, et il faut le nommer : **« non significatif » ≠
« nul »**. Calcul de puissance (CALCUL, modèle de McNemar : `z = (b−c)/√(b+c)`, les
paires discordantes `b+c` étant inférées du p publié ; α = 0,05 bilatéral) :

| | MMLU | GSM8K |
|---|---|---|
| paires discordantes inférées | 97 (**8,5 %**) | 14 (**9,5 %**) |
| erreur-type de l'écart | 0,86 pp | 2,51 pp |
| **IC 95 % de l'écart** | **[−2,23 ; +1,17] pp** | **[−7,59 ; +2,27] pp** |
| écart détectable à 80 % de puissance, à ce n | **2,42 pp** | **7,04 pp** |
| n requis pour détecter l'écart observé | **23 826** | **1 052** |
| n requis pour détecter 1 pp / 5 pp | 6 693 (1 pp) | 298 (5 pp) |

**Les deux IC contiennent les effets publiés d'un W4A4 sur MoE** (−2,2 à −3,5 pp,
§3.2) : MMLU descend à −2,23 pp, GSM8K à −7,59 pp. Autrement dit, **nos données ne
permettent pas de dire que W4A8 est propre** ; elles permettent seulement de dire
qu'on ne l'a pas mesuré. Le test MMLU était dimensionné pour voir un écart de
2,4 pp ; on lui demandait d'en voir un de 0,5.

### 7.3 (b) Quelle taille d'échantillon faudrait-il ?

- pour trancher l'écart **observé** (−2,66 pp GSM8K) : **~1 050 questions** GSM8K
  (7× ce qu'on a) ;
- pour trancher une régression de **5 pp** sur GSM8K : **~300 questions** — donc
  l'échantillon actuel (150) est à la moitié de ce qu'il faut pour le pire cas
  réaliste ;
- pour trancher **1 pp** sur MMLU : **~6 700 questions** (6× ce qu'on a) ;
- les deux sont à faire **en apparié** (McNemar sur les mêmes questions, pas deux
  tirages indépendants).

### 7.4 (c) La rotation vaut-elle le coût si l'écart est du bruit ?

Trois cas, et ils n'ont pas la même réponse :

1. **l'écart est réel à ~2–3 pp** (ce que la littérature prédit pour un A4, pas pour
   notre A8) : alors il faut d'abord **mesurer** où il est, puis regarder si un
   levier *moins cher que la rotation* le referme (le passage A8→A4 est le suspect
   n°1 ; nos activations d'experts sont déjà int8, un retour à bf16 sur les seules
   activations d'experts est une expérience de 2 env vars) ;
2. **l'écart est nul (≤1 pp)** : alors il n'y a rien à récupérer, et le chantier
   rotation n'a **aucun objet de qualité** — c'est le verdict du §0 ;
3. **l'écart est entre les deux (1–2 pp, indétectable chez nous)** : c'est le cas le
   plus probable, et le seul remède est l'échantillon. Un chantier de rotation coûte
   ~1–6 h de calibration GPU **plus** une ré-écriture des 1 548 tenseurs **plus** un
   re-test complet : pour viser un effet qu'on ne sait même pas mesurer.

Dans les trois cas, **l'évaluation passe avant le noyau**.

---

## 8. Verdict qualité, en une page

**(i) La rotation peut-elle améliorer notre qualité ? Non, en l'état.**
Nos tenseurs sont en bf16 (dense, L3 : `unsigned short` partout, aucun noyau int8
dense) ou déjà à W4A8 avec échelles per-canal+g128 et activations int8 dynamiques
(experts, L2). La rotation ne rend pas le bf16 meilleur, et la seule marche restante
est A8→A4, strictement pire en précision. **Il n'y a pas de largeur de bits, chez
nous, où la rotation ait une erreur à récupérer.**

**(ii) Le chemin « W4A4-experts-avec-rotation » ? Non — il est bloqué par le
matériel avant de l'être par la statistique.** gfx90a n'a pas de MFMA int4 (S10), donc
W4A4 déballé tourne sur le même MFMA i8 : « not faster » (S5, cas Hopper identique).
Les octets d'activation économisés valent ~0,1 % des octets du MoE (§5.4). Et la
littérature dit ce que ça coûte en qualité sur du texte : **−2,2 à −3,5 pts** de
moyenne zero-shot sur trois MoE réels après les meilleures corrections expert-aware
(S11), **−6,5 pts d'AIME** sur DeepSeek R1 (S13). On paierait une perte garantie pour
aucun gain de vitesse.

**(iii) Si l'écart est du bruit, le chantier a-t-il un objet ? Le chiffre qui
tranche : l'IC 95 % de notre GSM8K est [−7,59 ; +2,27] pp.** L'écart n'est pas
« du bruit » : il est **non mesuré**, et la fourchette d'incertitude est plus large
que tous les effets que la rotation sait produire. Le seul objet qualité qui existe
aujourd'hui est donc **l'instrument de mesure**, pas la quantification.

**Ce que je recommanderais, dans l'ordre :** (1) une évaluation appariée à
n ≈ 1 050 GSM8K et n ≈ 1 600 MMLU sur BF16 vs W4A8 — quelques heures, aucun noyau ;
(2) si un écart ≥ 2 pp est établi, l'expérience A8→bf16 sur les seules activations
d'experts (2 variables d'environnement) pour localiser la cause ; (3) seulement
ensuite, si la cause est bien la quantification d'activation, la rotation — et dans
ce cas avec `rotation_group_size = 64` pour respecter nos groupes de 128, et le
routeur protégé.

---

## 9. Ce qui n'est pas établi

- **Aucune mesure de flips de routage top-8/256 sous rotation** (ni dans S11, qui le
  traite par apprentissage, ni ailleurs). Notre risque (§5.3) est une **borne
  arithmétique**, pas une mesure : **NON VÉRIFIÉ**.
- **Aucune mesure de qualité de `convrot_int8` sur du texte** : ni dans le papier
  (DiT seulement, S4), ni dans la doc (PSNR vidéo, S5). Les 10,2 % → 1,25 % sont des
  **couches synthétiques**.
- **Aucun chiffre publié sur un MoE à experts déjà int4 + activations int8** (notre
  configuration exacte). Toutes les études MoE partent de poids 16 bits.
- **Aucune mesure de rotation avec des échelles per-canal+g128 sur l'axe K** : je
  démontre l'exactitude pour des blocs alignés (§5.2), je ne l'ai pas mesurée, et
  personne ne publie cette combinaison.
- **La puissance statistique de nos deux tests** est *inférée* du p publié et d'un
  modèle de McNemar ; un calcul exact demanderait les comptes de paires discordantes
  `b` et `c`, que je n'ai pas. Les n requis varient de ±20 % selon le taux de
  discordance réel.
- **Le coût de la rotation sur notre pas** (0,26× chez FlatQuant pour un Llama non
  fusionné, 0,66–2,3 % pour une rotation fusionnée en épilogue) n'a pas été mesuré
  sur notre architecture : cf. `REPORT.md` §9.3, qui le traite en vitesse.

---

## 10. Glossaire (compléments)

- **BF16 / FP16 / FP8 / FP4** — formats flottants 16/16/8/4 bits ; **INT4 / INT8** —
  entiers 4 et 8 bits.
- **C4 / WikiText-2 / Pile** — corpus de calibration et d'évaluation de perplexité.
- **GSM8K / MMLU / AIME** — jeux d'évaluation : problèmes de mathématiques scolaires,
  connaissances générales à choix multiple, olympiade de mathématiques.
- **McNemar** — test apparié sur les paires discordantes, adapté à deux systèmes
  évalués sur les mêmes questions.
- **MMLU-Pro / GPQA / LiveCodeBench / RULER** — jeux d'évaluation reasoning /
  long contexte cités par S9.
- **NVFP4** — format NVIDIA 4 bits à échelle E4M3 par bloc de 16 éléments.
- **per-channel / per-token / per-group** — une échelle par canal de sortie / par
  token / par groupe de canaux (ici 128) ; « per-group-128 sur K » = notre format.
- **pp** — point de pourcentage.
- **PSNR** — *peak signal-to-noise ratio*, mesure de fidélité d'image/vidéo en dB.
- **PTQ / QAT** — *post-training quantization* (sans ré-entraînement) / *
  quantization-aware training* (avec ré-entraînement — disqualifiant chez nous).
- **RHT** — *regular Hadamard transform* (matrice de Hadamard régulière, ordres
  puissances de quatre).
- **V5 layout** — le layout de poids int4 épinglé de notre noyau gfx90a (nibbles,
  gate/up entrelacés).
