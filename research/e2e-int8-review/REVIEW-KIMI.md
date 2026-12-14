# Revue adversariale — INT8 de bout en bout pour Qwen4-35B-A3B W4A8, c=8

## 0. Verdict

**La proposition « tous les poids, toutes les entrées et toutes les sorties en
INT8 » n'est pas validée par les preuves présentées. Les claims 1, 2 et 4 sont
faux dans leur formulation ; les claims 3, 5, 6, 7 et 8 mélangent des mesures
réelles avec des conclusions plus fortes que ce qu'elles établissent.**

Le résultat le plus solide est beaucoup plus étroit :

* le noyau W8A8 déjà testé est **neutre en agrégé** (−0,0412 ms/pas sur les 441
  appels, avec activation INT8 fournie gratuitement et sortie **BF16**) ;
* il gagne réellement sur quelques familles et perd sur d'autres. En ne gardant
  que les quatre grandes familles gagnantes et non recouvertes dans la trace —
  `gdn.in_proj_qkvz`, `hc.up`, `gdn.out_proj`, `qsa.qkv_proj` — les deux sweeps
  donnent **0,2973 et 0,3666 ms/pas avant tout coût de producteur**. Ce sont des
  sommes de deltas de microbenchmark, pas des gains ITL démontrés. Les deux
  petites familles supplémentaires du « meilleur cas » du gate ajoutent 0,0188 ms
  de durées de noyaux, mais leur temps est **entièrement recouvert** par d'autres
  noyaux dans la trace : aucun gain mural ne leur est démontré ;
* le bucket « copies et memsets » n'est pas un bucket de conversions INT8. Sur
  les 34 pas complets, il totalise **0,973 ms/pas**, dont seulement **0,798 ms
  exclusif** des autres noyaux. `fillBuffer` est un memset ; `bfloat16_copy` ne
  coûte que **0,169 ms/pas**. Une partie de ce coût est déjà supprimée dans le
  code actuel par la fusion du prétraitement MoE, sans changement de dtype ;
* le KV cache INT8 est une **expérience indépendante**, pas un gain établi. Le
  noyau principal qui lirait ce cache coûte 1,752 ms/pas, pas les 3,36 ms de
  tout le bucket attention. Son intensité arithmétique le place au-dessous du
  point d'équilibre du roofline mémoire, ce qui rend l'hypothèse byte-bound
  plausible mais ne démontre pas le goulot effectif ;
* les sorties du routeur, les logits du sampler, le résidu hyper-connecté et
  les statistiques de normalisation/softmax doivent rester en précision élevée
  par défaut. Cela n'interdit pas des **entrées** INT8 à certains GEMM avec
  sortie FP32/BF16 ; cela interdit de conclure que toutes les sorties peuvent
  être INT8 sans évaluation de qualité.

La version défendable de la proposition est donc : **W8A8 sélectif, sorties
sensibles en BF16/FP32, résidu BF16, producteurs quantifiant seulement lorsque
leur contrat de scale est démontré, et KV INT8 évalué séparément**. Ce n'est pas
un chantier « INT8 de bout en bout », et les preuves actuelles n'en font pas un
levier crédible pour 70 tok/s/utilisateur.

### Tableau des verdicts

| # | Verdict | Raison décisive |
|---|---|---|
| 1 | **RÉFUTÉ** | 96,2 % « GPU-busy » mesure une union d'intervalles, pas une saturation des ressources. Le gate W8A8 gagne de 7 à 15 % sur quatre grandes familles : les octets ont donc un effet mesuré, mais pas partout. |
| 2 | **RÉFUTÉ** | Memsets et copies ne sont pas des conversions. Le gate Q écrit encore BF16. Les conversions sont déplacées/fusionnées, pas supprimées « par construction ». |
| 3 | **AFFAIBLI** | La conclusion prudente sur les logits est défendable, mais l'arithmétique est fausse : 1/128 est 4,86× **plus petit** que la marge moyenne. La distribution des marges et le coût du routeur Q sont les vraies preuves. |
| 4 | **RÉFUTÉ** | Le code fait déjà les accumulations RMSNorm et softmax en FP32 et sait écrire du FP8. Type de stockage et type d'accumulation sont confondus. |
| 5 | **AFFAIBLI** | Le risque est réel mais non mesuré. Il y a 80 combines hyper-connectés sur quatre streams, pas simplement « 40 couches ». Le compromis BF16 résiduel est prudent, pas une preuve de qualité ni de performance. |
| 6 | **AFFAIBLI** | Le cache principal ne couvre que 1,752 ms/pas ; l'indexer a un autre cache et le GDN n'en a pas. QSA supporte FP8, pas INT8. Le roofline est mémoire, mais le goulot effectif n'est pas mesuré. |
| 7 | **AFFAIBLI** | Les chiffres sont vrais pour des noyaux précis, pas pour les concepts généraux. Le W8A16 servi inclut le staging LDS perdant ; le fit 877 GB/s n'est ni une sonde ni une borne physique. |
| 8 | **AFFAIBLI** | Le NO-GO du petit grouped-dispatch est raisonnable, mais 55,3 tok/s n'est pas un plafond démontré. 0,514 ms n'est pas une borne supérieure et le modèle de fit n'est pas un modèle de dépendances. |

---

## 1. Périmètre et ce que les preuves mesurent réellement

Aucun GPU n'a été utilisé pour cette revue. J'ai relu les rapports et le code,
puis rejoué l'analyse sur les **34 pas complets** de la trace rank 0
`2317_kernel_trace.csv`. Les résultats et le script sont dans
`research/e2e-int8-review/{analyze_trace.py,trace-analysis.txt}`.

Deux états du code sont confondus dans les claims :

1. **La trace** vient de `justai120`, avant la fusion du prétraitement MoE à
   c=8. Elle contient `moe_act_quant`, les memsets de compteurs et d'accumulateur,
   et les six lancements de préparation.
2. **Le code actuel** active par défaut `VLLM_W4A8_FUSE_CHAIN=7`. À c=8,
   `prep_fused` remplace ces six lancements par `moe_prep_decode_kernel`
   (`csrc/rocm/moe_w4a8_gfx90a.cu:495-513`). Le rapport c=8 ultérieur mesure
   −2,0 ms/pas pour cette fusion, indépendamment de tout INT8 de bout en bout.

On ne peut donc pas créditer une future quantization de coûts qui ont déjà été
supprimés par une fusion de scheduling.

Enfin, le gate W8A8 est un microbenchmark mono-GPU, à poids synthétiques et
scales puissances de deux, avec activations préquantifiées hors région chronométrée.
Il vérifie le mapping du produit matriciel, **pas la qualité du checkpoint, pas le
coût du producteur, pas la sortie INT8 et pas le serving de bout en bout**.

---

## 2. Claim 1 — « Le dense n'est pas byte-bound ; moins d'octets ne le rend pas plus rapide »

### Verdict : RÉFUTÉ

Les nombres 396 GB/s et 96,2 % sont reproduits, mais la conclusion est un
contresens de mesure.

### 2.1 « GPU-busy » ne signifie pas « ressource saturée »

`union()` dans `analyze_dispatch.py:155` fusionne les intervalles de tous les
noyaux. Un seul workgroup actif suffit à déclarer le GPU occupant sur toute la
durée correspondante. La même trace contient :

* 40 appels/pas à `mlp.shared_expert_gate` avec **1 workgroup**, 0,255 ms/pas ;
* environ 82 all-reduces/pas avec **4 workgroups**, 1,003 ms/pas.

Ces deux exemples suffisent à réfuter l'inférence « 96,2 % busy ⇒ seulement 3,8 %
récupérables à l'intérieur des noyaux ». Les 0,687 ms de trous mesurent le temps
sans **aucun** noyau ; ils ne mesurent ni l'occupation des CU, ni la latence
mémoire, ni le nombre d'instructions en vol.

### 2.2 396 GB/s est un débit moyen, pas un test de byte-boundedness

Le test pertinent est : **à géométrie et nombre d'instructions comparables, que
se passe-t-il quand les octets diminuent ?** Le gate Q apporte une réponse
différenciée, repondérée ici sur les 441 appels réellement présents dans la trace :

| famille | N BF16 | Q W8A8 | Q−N, ms/pas | temps exclusif de la famille, ms/pas |
|---|---:|---:|---:|---:|
| `gdn.in_proj_qkvz` | 35,751 µs | 30,770 µs | **−0,1494** | 0,997 |
| `hc.up` | 9,575 µs | 8,145 µs | **−0,1158** | 0,860 |
| `gdn.out_proj` | 18,735 µs | 16,745 µs | **−0,0796** | 0,863 |
| `qsa.qkv_proj` | 31,550 µs | 29,380 µs | **−0,0217** | 0,280 |
| `hc.inject` | 12,690 µs | 15,700 µs | **+0,2408** | 1,071 |
| `mlp.gate` | 4,580 µs | 6,290 µs | +0,0684 | 0,000 |

Quatre familles gagnent **7 à 15 %**. Donc « moins d'octets ne rend pas la chaîne
plus rapide » est faux. La phrase correcte est : **le noyau Q testé ne convertit
pas une réduction de moitié des octets en un gain 2×, et son agrégé est neutre
parce que les pertes annulent les gains**.

Le probe 4 B/8 B à nombre d'instructions fixe montre une latence presque
inchangée sur quelques cellules. C'est une preuve de latence/instruction-bound
**pour ces cellules et ce schéma de lecture**, pas une propriété universelle du
bucket.

### 2.3 Non-recouvrement ne veut pas dire gain ITL, et les sweeps ne sont pas stables par famille

Sur la trace, les quatre grandes familles gagnantes ci-dessus ne sont pas
recouvertes par d'autres noyaux. Leur somme sur le second sweep est :

```
0,14943 + 0,11583 + 0,07960 + 0,02170 = 0,36656 ≈ 0,3666 ms/pas
```

Le premier sweep des mêmes bras donne respectivement 0,1062, 0,1089, 0,0504 et
0,0318, soit **0,2973 ms/pas**. La fourchette **0,2973–0,3666 ms** mesure donc
aussi la variabilité des argmin par famille ; elle n'est pas une borne de gain.
Le non-recouvrement rend un effet mural possible sous l'ordonnancement actuel,
mais ne prouve ni la criticité de la famille ni une conversion 1:1 en ITL.

À l'inverse, `shared_expert.down` et `shared_expert_gate` apportent −0,0188 ms
de durées de noyaux dans le gate, mais leur temps mesuré exclusif est **0,000 ms**
dans la trace : d'autres noyaux recouvrent ces appels. Leur inclusion dans un
« meilleur cas » à −0,386 ms n'a aucun gain mural démontré.

Le bucket `linear` entier illustre le même besoin de mesure : 6,529 ms de durées
cumulées, 6,182 ms d'union, mais seulement **5,560 ms exclusifs** des autres
buckets. Une réduction de durée de noyau n'est pas automatiquement une réduction
identique du pas mural.

---

## 3. Claim 2 — « Le vrai gain est la suppression des conversions, 0,983 ms et 229,8 lancements »

### Verdict : RÉFUTÉ

### 3.1 Le bucket n'est pas composé de conversions

Sur les 34 pas entiers :

| élément | durée cumulée | appels/pas | durée exclusive | nature |
|---|---:|---:|---:|---|
| `fillBuffer` | 0,338 ms | 80 | 0,169 ms | **memset**, pas conversion |
| `copyBuffer` | 0,204 ms | 57 | 0,198 ms | copie, dont métadonnées ; pas preuve de cast |
| `bfloat16_copy` | **0,169 ms** | 40 | 0,169 ms | sortie FP32 accumulateur → BF16 MoE |
| `_to_copy*` (tous buckets) | 0,266 ms | 60 | 0,266 ms | 0,138 ms dans `copy-cast`, 0,128 ms dans `linear` ; norme/arithmétique fusionnés |
| bucket `copy-cast` complet | **0,973 ms** | **227** | **0,798 ms** | hétérogène |

Les 0,983 ms et 229,8 lancements viennent d'une autre normalisation. Les trois
noyaux nommés dans le claim totalisent **0,711 ms**, pas 0,983 ms. Et même leur
suppression gratuite ne retirerait pas nécessairement cette somme du pas : le
bucket complet n'a que 0,798 ms exclusif ; `fillBuffer` n'en a que 0,169 ms.

Les contextes bruts montrent 40 `fillBuffer` entre les deux GEMM MoE (remise à
zéro de l'accumulateur) et 40 avant l'histogramme (remise à zéro des compteurs).
Ce sont exactement les memsets que `prep_fused` absorbe désormais. Ils ne
disparaissent pas parce qu'un poids devient INT8.

### 3.2 Les conversions ne disparaissent pas : elles changent de place

Le code MoE actuel établit quatre faits :

* le widened copy d'entrée `x32.copy_(x)` est déjà évité pour BF16 lorsque W1 est
  actif (`moe_w4a8_gfx90a.cu:461-470`) ;
* l'activation est quantifiée en INT8 avec scale dynamique par token, ce qui
  exige un max sur la ligne (`moe_w4a8_gfx90a.cu:525-532`) ;
* à c=8, le chemin GEMM ne prend pas `direct_out`, réservé au GEMV ; la sortie
  reste `out.copy_(acc.view(...))` (`:429-430`, `:593-642`) ;
* écrire directement le dtype de sortie dans l'épilogue du second GEMM peut
  supprimer ce lancement **sans rendre les autres activations INT8**.

Surtout, le gate Q ne mesure pas la proposition : sa signature est
`bfu16* __restrict__ Y` et ses deux magasins finaux appellent
`f2bf((float)isum * WSC[r] * XSC[t_loc])`
(`evidence-gate0/gate0.hip:233-236`, `:345`, `:375`). **Il produit du BF16.**
Aucune suppression de conversion de sortie INT8 n'est mesurée.

### 3.3 La scale de sortie est le trou structurel du « producteur gratuit »

Une activation INT8 dynamique par token requiert `max(abs(y))` sur **toute** la
ligne de sortie. Dans le GEMM dense, les colonnes d'une même ligne sont produites
par plusieurs workgroups. Un épilogue local ne connaît donc pas la scale avant
la fin du calcul global. Les possibilités sont :

1. scale statique/calibrée — pas de max, mais risque de saturation et de qualité ;
2. réduction supplémentaire puis second passage — le coût que la fusion voulait
   éviter ;
3. scales par petits groupes de colonnes — possible dans un épilogue si le groupe
   est complet, mais le consommateur Q actuel attend **une scale par token**, pas
   par groupe ;
4. noyau coopératif/persistant — autre géométrie que celle qui a été mesurée.

Le MoE contient déjà l'implémentation instructive de la troisième voie : son
épilogue quantifie par groupes de 32, avec un premier passage pour le max puis
un second qui **recalcule le SiLU** pour économiser les registres
(`moe_w4a8_gfx90a_kernel.hip:2744-2860`). Il documente explicitement le coût
VALU, les barrières et le staging LDS. Une scale par groupe complète après
split-K utilise aussi un compteur « dernier bloc » (`:2948-2978`). C'est une
primitive à réutiliser, pas une conversion gratuite à supposer.

**Conclusion :** une partie des copies peut payer, mais le chiffre attribué à
INT8 est surestimé, en partie déjà acquis par d'autres fusions, et le noyau qui
prouverait le mécanisme de sortie n'existe pas encore dans le gate.

---

## 4. Claim 3 — « Le routeur doit rester BF16/FP32 car 0,03795 contre ~1/128 »

### Verdict : AFFAIBLI — conclusion prudente, démonstration fausse

### 4.1 L'arithmétique du claim est inversée

```
1/128 = 0,0078125
0,03795 / 0,0078125 = 4,8576
```

Le quantum supposé est donc **4,86× plus petit** que la marge moyenne, pas quatre
fois plus grossier. Avec une scale `s`, l'erreur d'arrondi d'un logit est au plus
`s/2`, et celle de la différence de deux logits au plus `s`. Le signe de la
comparaison avec la moyenne ne permet aucune conclusion sur les flips massifs.

De plus, « INT8 ≈ 1/128 » n'est pas une résolution absolue : le pas est la scale,
par exemple `max|logit|/127` pour une quantization dynamique. Et BF16 a lui aussi
environ 7 bits de mantisse stockée ; près de 1, son quantum est du même ordre.
L'argument ne peut pas opposer « BF16 précis » à « INT8 = 1/128 » sans parler de
la distribution et de la scale.

### 4.2 Le JSON brut donne les bons arguments

Le fichier `pathn-measure-rank0.json` contient :

* `margin_mean = 0,0379520`, mais `margin_min = 0` ;
* **9 916 / 30 040 = 33,0 %** des marges ≤ 0,001 ;
* **26 048 / 30 040 = 86,7 %** ≤ 0,0625 ;
* `max_ulp = 1` avec `max_abs = 0,0625`, ce qui montre que certains logits
  comparés sont dans l'intervalle de magnitude [8, 16), où le pas BF16 est
  0,0625. L'hypothèse « plage O(1) » est donc contredite par la mesure elle-même.

La moyenne masque une énorme masse de marges presque nulles et d'égalités. Une
quantization de tous les logits pourrait changer beaucoup d'ensembles top-8 ;
cela doit être simulé sur les logits réels. À l'inverse, le seul ULP BF16 mesuré
ne flippe qu'1/30 040 décisions parce que les différences sont très éparses :
cela ne borne pas l'erreur W8A8.

### 4.3 Il faut distinguer entrée W8A8 et sortie INT8

Le GEMM du routeur peut lire une activation et des poids INT8 puis écrire des
logits FP32/BF16. Rien dans la marge n'interdit cette variante ; il faut mesurer
son taux de flips avec les vrais poids et activations. La quantization directe
des **logits** est une décision différente, et leurs quelques Ko de trafic ne
justifient pas le risque.

Le gate performance tranche déjà dans le sens de l'exception : sur `mlp.gate`,
Q coûte **6,290 µs contre 4,580 µs** pour N, soit +37 % et +0,0684 ms/pas.
Le routeur n'est donc pas une famille à quantifier avec ce noyau, indépendamment
de la précision.

**Conclusion révisée :** garder les logits BF16/FP32 est le bon défaut ; le claim
ne prouve ni que le routeur W8A8 est impossible, ni que l'INT8 implique des
flips massifs.

---

## 5. Claim 4 — « RMSNorm et softmax ne peuvent pas passer en INT8 »

### Verdict : RÉFUTÉ dans son absolutisme

Le claim confond trois choses : stockage des entrées/sorties, précision des
statistiques et précision du produit final.

* RMSNorm charge les valeurs et calcule la somme des carrés en FP32 :
  `x = ...to(tl.float32)`, puis `rrms = tl.rsqrt(tl.sum(x*x)...)` dans
  `amd/ops/hc.py:42-48` et `amd/ops/qsa_prepare.py:107-110`. L'entrée peut être
  INT8 sans changer le type de cette accumulation. La sortie peut ensuite être
  quantifiée ; QSA sait déjà écrire du FP8 avec scale (`qsa_prepare.py:120-132`).
* L'attention QSA initialise `max_value`, `normalizer` et `accumulator` en FP32
  (`amd/ops/qsa.py:390-392`). Le softmax en ligne reste FP32. Les probabilités
  sont converties vers le type de V pour le produit PV (`:456-464`) ; avec un
  cache FP8, V est converti en FP16 (`:442-449`). Un cache INT8 peut utiliser le
  même schéma : **P en BF16/FP16, statistiques FP32, seul le stockage K/V est
  INT8**.
* Le code d'attention unifiée contient déjà une branche native QK INT8×INT8 avec
  accumulateur INT32 et scales par token/tête. Elle garde volontairement PV en
  BF16, avec un commentaire indiquant que PV INT8 était plus lent et mettait la
  précision de P en risque (`triton_unified_attention.py:397-414`, `:1320-1334`).
  C'est un précédent local directement réutilisable, pas une preuve qu'INT8 est
  impossible.

La qualité de la sortie quantifiée reste à mesurer. « Possible avec accumulation
FP32 » ne signifie pas « accuracy préservée ». Mais l'impossibilité alléguée de
variance/accumulation est factuellement fausse.

---

## 6. Claim 5 — « Le résidu INT8 accumule l'erreur sur 40 couches ; résidu BF16 + INT8 autour des GEMM »

### Verdict : AFFAIBLI

Le risque est plausible et le choix conservateur est raisonnable, mais aucune
mesure fournie ne quantifie cette accumulation ni ne valide le compromis.

La topologie est plus sensible que « 40 couches » :

* l'état hyper-connecté a **quatre streams** de 2 048 valeurs, soit 8 192 ;
* chaque couche exécute un combine attention et un combine MLP, soit **80
  combines** avant le mixeur final ;
* `_hc_combine_norm` calcule en FP32 puis arrondit explicitement le résidu
  matérialisé au dtype de sortie **avant** la variance (`amd/ops/hc.py:310-321`).
  En INT8, chaque combine introduirait donc bien une nouvelle quantization ;
* `hc.inject` produit conjointement les 256 valeurs low-rank et les 4 logits
  d'injection (plus le padding). Une scale de sortie commune mélangerait des
  grandeurs aux rôles numériques différents ; les logits d'injection agissent
  ensuite directement sur le résidu.

Le compromis « résidu BF16 + INT8 autour des GEMM » ne supprime pas non plus
toutes les conversions. La même sortie normalisée `xn` alimente le down GEMM
**et** `_hc_gate_mix`, qui n'est pas un GEMM. Si le premier veut du INT8 et le
second du BF16, il faut deux représentations ou une conversion supplémentaire.
Une fusion sélective peut être perdante même si le GEMM isolé gagne.

Enfin, le `qcheck` synthétique ne dit rien de cette chaîne : codes uniformes,
scales puissances de deux, produits exacts. Aucun MMLU/GSM8K et aucune mesure de
dérive du résidu réel n'apparaît dans les preuves citées. La position correcte
est donc : **BF16 résiduel par défaut, avec une mesure de sensibilité par branche
avant toute exception**, pas une loi déduite du seul nombre de couches.

---

## 7. Claim 6 — « Le KV cache INT8 est la pièce la plus prometteuse ; attention probablement byte-bound »

### Verdict : AFFAIBLI

### 7.1 Le périmètre récupérable est plus petit que le bucket attention

La décomposition exacte donne :

| noyau | ms/pas | cache concerné par une variante INT8 |
|---|---:|---|
| `_qsa_sparse_paged_gqa_splitk_kernel` | **1,752** | K/V principal QSA |
| `_qsa_mqa_paged_kernel` | **0,460** | clés compressées de l'**indexer**, cache distinct |
| `_qsa_merge_splitk_kernel` | 0,124 | partials FP32, pas le KV cache |
| `_qsa_prepare_kernel` | 0,140 | normes, RoPE et écriture des caches |
| `topKPerRowDecode` | 0,093 | indices/logits, pas K/V |
| GDN récurrent + convolution | **0,744** | état récurrent/convolutif, pas le KV cache QSA |
| bucket attention complet | **3,380** | hétérogène |

Même une accélération 2× du seul reader principal, borne volontairement
maximale et non une estimation, rapporterait 0,876 ms/pas. Ajouter une
accélération 2× du scorer de l'indexer donnerait 0,230 ms. On ne peut pas
appliquer « KV INT8 » aux 3,36 ms entiers.

### 7.2 Le roofline soutient l'hypothèse mémoire, sans mesurer le goulot réel

Pour le reader principal QSA, la géométrie du code est **8 têtes de requête par
tête KV** (16 têtes Q et 2 têtes KV au total) et `D=256`. Par position et par
tête KV :

* K+V BF16 = `2 × 256 × 2 = 1 024 octets` ;
* QK+PV pour 8 têtes = `2 × 8 × 256 + 2 × 8 × 256 = 8 192 FLOPs` ;
* intensité = **8 FLOP/octet** en BF16, 16 en INT8.

Avec les débits MFMA mesurés dans le gate (166,9 TFLOP/s en BF16 et 169,6 en
INT8) et la bande passante HBM nominale de 1,6 TB/s, les points d'équilibre
sont environ **104 FLOP/octet en BF16 et 106 en INT8**. Comme **8 < 104**, le
reader est bien du côté **mémoire** du roofline : la bande passante plafonne
théoriquement le calcul à 12,8 TFLOP/s. En INT8, **16 < 106** également : le
reader reste du côté mémoire, avec un plafond théorique de 25,6 TFLOP/s. Cela
soutient
l'hypothèse « probablement byte-bound » et laisse un gain aux octets divisés par
deux. Cela ne prouve toutefois pas que le kernel atteint le roofline : latence,
pagination, cache et occupation peuvent empêcher le gain de se matérialiser.
INT8 ne réduit pas le nombre de MAC, et les MFMA INT8/BF16 testés ont le même
débit à 1,6 % près.

Le scorer de l'indexer est différent : quatre têtes, `D=128`, QK seulement,
soit environ **4 FLOP/octet** en BF16. Il est encore plus franchement du côté
mémoire du roofline, mais ce n'est **pas le même cache**. Les scales K/V du
cache principal ne le quantifient pas.

### 7.3 `k_scale`/`v_scale` ne signifient pas « INT8 déjà prêt »

QSA accepte `auto`, BF16, FP16, FP8 et Octave (`qsa.py:156-170`), **pas INT8**.
Le chemin FP8 AMD exige actuellement des scales unitaires (`qsa.py:485-502`) et
`quant_config.kv_cache_scheme` est refusé (`:545-546`). Les `_k_scale`/`_v_scale`
présents sont les scales génériques par défaut, pas une implémentation INT8 par
token/tête.

Le framework possède néanmoins `INT8_PER_TOKEN_HEAD`, avec caches de scales et
un reader Triton déjà instrumenté (`kv_cache_interface.py:45-85`). C'est le bon
point de départ, avec le writer FP8 QSA et la branche QK INT8 de l'attention
unifiée. Un nouveau format isolé serait une duplication inutile.

### 7.4 La borne la moins chère existe déjà : FP8

Le chemin FP8 QSA actuel divise déjà par deux les octets du cache sans écrire le
kernel INT8. Un A/B FP8/BF16 aux mêmes requêtes mesure donc d'abord **l'effet du
nombre d'octets**, en séparant les deux readers. Si FP8 ne change pas le temps du
reader, l'argument « moins d'octets suffit » est fortement affaibli **pour ce
reader**. Un reader INT8 natif pourrait encore gagner par un autre mécanisme,
par exemple QK INT8 sans upcast BF16/FP16 ; ce serait alors une hypothèse
distincte à mesurer. Si FP8 gagne mais perd en qualité, INT8 par token/tête
reste une variante de précision à tester, pas une preuve de performance.

---

## 8. Claim 7 — « Les antécédents sont tous négatifs/neutres ; le fit explique le coût »

### Verdict : AFFAIBLI — mesures vraies, portée surestimée

### 8.1 Ce qui est effectivement mesuré

* **Staging LDS path L :** environ +1,5 ms/pas servi, ≈15 % plus lent. Cela
  rejette ce staging, pas toute organisation LDS et pas un schéma 16 B coalescé
  différent.
* **W8A16 servi :** +1,72 ms/pas. Le kernel path I est construit sur le staging
  path L ; le chiffre servi ne sépare donc pas dequantization et staging. Le gate
  ultérieur, avec l'arithmétique W8A16 sur la lecture path N, mesure +4,6 % en
  isolé. C'est une meilleure borne pour la dequantization, mais toujours pas du
  serving.
* **W8A8 Q :** deux sweeps donnent −0,0 % et −0,8 % sur les 11 familles ; c'est
  neutre à la répétabilité du gate. La repondération exacte ici donne
  `N=5,0739`, `Q=5,0326`, soit **−0,0412 ms/pas**. L'activation est gratuite et
  la sortie BF16 ; aucun coût de producteur ou d'écriture INT8 n'est inclus.
* **Sélectif :** le rapport lui-même calcule −0,386 ms sur six familles au
  second sweep. Les quatre familles non recouvertes totalisent **0,2973 ms au
  premier sweep et 0,3666 ms au second**, avant producteur et sans preuve ITL ;
  les deux autres sont recouvertes.

Ces résultats ferment le **tout-INT8 avec la géométrie Q actuelle**, pas toute
variante sélective et pas le KV cache.

### 8.2 Le fit `6,83 µs + bytes/877 GB/s` n'est pas une loi physique

Le 877 GB/s est la **pente d'une régression sur 11 moyennes de géométries**, pas
une borne de sonde pure-lecture. Les sondes citées par ailleurs sont :

* 881–899 GB/s pour le pattern QKV à 288/1152 workgroups ;
* 1 426–1 478 GB/s pour la lecture coalescée 64 MB à 208/416 workgroups ;
* aucune de ces valeurs n'est un régime atteignable par les petites grilles du
  bucket.

Le fit lui-même se dément comme « coût fixe de lancement » :

* `shared_expert_gate` coûte **6,37 µs**, moins que l'intercept 6,83 µs ;
* `gdn.in_proj_b_a` coûte **5,72 µs**, également moins ;
* retirer `gdn.in_proj_qkvz` change le fit de **877 à 690 GB/s** et l'intercept
  de **6,83 à 5,93 µs** (`trace-analysis.txt`).

Le paramètre `a` absorbe les différences de grille, de burst, de split-K et de
latence. Il ne peut pas être multiplié par un nombre hypothétique de lancements
pour déclarer un plafond.

---

## 9. Claim 8 — « L'axe dispatch est mort ; plafond 55,3 tok/s »

### Verdict : AFFAIBLI — NO-GO local raisonnable, plafond non démontré

Les comptes 320/40/80 sont bien produits par le script. Mais trois sauts de
raisonnement suivent.

### 9.1 Le script ne mesure pas un graphe de dépendances

`cmd_pairs()` écrit littéralement `else "dependency"` dès qu'un autre noyau se
trouve entre deux appels denses (`analyze_dispatch.py:371-374`). Un noyau
intermédiaire n'est pas une preuve formelle de dépendance, et « back-to-back »
n'est pas une preuve d'indépendance. La lecture du modèle confirme plusieurs
chaînes listées, mais elle doit être citée séparément ; l'outil seul ne prouve
pas que les 80 sont « tout ce que le graphe permet ».

### 9.2 0,514 ms n'est pas une borne supérieure

C'est la somme des durées des seconds appels des 80 paires. Une fusion peut :

* être plus lente et récupérer moins que cette somme ;
* élargir la grille et accélérer **aussi le premier** appel, donc récupérer plus ;
* concaténer deux poids de même K (`qkv_proj + index_qk_proj`, par exemple) et
  changer à la fois le plan et le taux de streaming.

Le modèle du rapport prête d'ailleurs **0,547 ms** au passage 441→361
lancements à 877 GB/s, et **0,546 ms** au taux `lm_head`, tous deux supérieurs
à 0,514 ms. Cela prouve seulement que le fit et la prétendue borne ne peuvent
pas être vrais ensemble, pas lequel est faux. Les deux mécanismes indépendants
ci-dessus suffisent déjà à montrer que 0,514 ms n'est pas une borne générale.

### 9.3 55,3 tok/s est la sortie d'un scénario, pas un plafond

Ce chiffre suppose l'intercept 6,83 µs pour chaque lancement restant, un débit
marginal choisi, une conversion 1:1 entre durée de noyau et ITL, et aucun effet
favorable de grille. Nous avons montré que ces hypothèses ne sont pas des bornes.
Le résultat « 40 déjà parallèles ⇒ toujours plus lent si fusionnés » est
également trop fort : le net dépend du lancement supprimé contre le recouvrement
perdu.

**Ce qui reste défendable :** la phase B à une fusion par couche est estimée à
+0,27 ms, sous le bruit de l'A/B, et ne justifie pas un chantier. Le grouped
dispatch de petites paires est un mauvais investissement. Cela ne tue ni le
changement de plan, ni la fusion de producteurs, ni un noyau persistant, ni une
autre forme de regroupement.

---

## 10. Angles morts de la proposition globale

### 10.1 La sortie INT8 n'a pas été mesurée, et sa scale peut coûter un deuxième passage

C'est le premier angle mort. Le gate Q écrit BF16. Le passage à une sortie INT8
change l'épilogue, le contrat de scale, potentiellement le VGPR/LDS/VALU et le
consommateur. Le MoE montre qu'une quantization d'épilogue peut exiger staging,
deux passages, recalcul du SiLU et barrières. Le chiffre « activation
gratuite » ne peut pas être supposé pour un autre graphe de producteurs.

### 10.2 Les poids et activations synthétiques ne prouvent aucune qualité

Les codes uniformes et scales puissances de deux rendent les trois produits
égaux par construction. Le gate prouve le mapping et l'absence d'erreur de
split-K, pas la quantization réelle. Le W8A16 réel avait 0,84–0,96 % d'erreur de
poids, sans évaluation MMLU/GSM8K associée. L'erreur des activations dynamiques,
les scales non puissances de deux et les interactions entre couches sont absentes.

### 10.3 Le prefill et les grands M sont hors preuve

Le sweep couvre n=1…8 ; le rapport note que NT=2 est compilé mais jamais exécuté.
À grand M, les poids sont réutilisés et le GEMM devient davantage compute-bound.
Or le 16×16×16 INT8 n'est pas plus rapide que BF16 (169,6 contre 166,9 TFLOP/s
à grille 416). La variante mesurée n'offre donc pas d'avantage MAC significatif.
Aucun TTFT ni régime de prefill ne peut être extrapolé du decode c=8.

### 10.4 Les petites sorties sensibles ne doivent pas payer pour les gros poids

Routeur, logits d'injection, gates et `lm_head` ont des sorties minuscules par
rapport à leurs poids. Les laisser BF16/FP32 préserve presque tout le gain de
bande passante des poids tout en supprimant le risque de ties et de flips. Le
sampler convertit déjà les logits en FP32 avant le Gumbel/argmax
(`v1/worker/gpu/sample/gumbel.py:324-335`). Des logits INT8 créeraient des
égalités et changeraient aussi le bruit de Gumbel, sans bénéfice de trafic utile.

### 10.5 L'all-reduce TP ne devient pas gratuit en INT8

Il faut des scales compatibles entre rangs, une conversion avant/après et un
nouveau kernel. La trace montre ~82 appels à **4 workgroups** et 1,003 ms/pas :
la latence et le lancement sont des candidats au moins aussi importants que les
quelques Mo de trafic. Diviser le payload par deux ne supprime pas ce coût fixe.

### 10.6 Capacité KV et vitesse KV sont deux sujets

La session alloue environ 3,66 millions de tokens de cache. À c=8 et aux
longueurs testées, la capacité n'est pas le problème. INT8 peut doubler une
capacité utile pour le long contexte sans accélérer ce decode ; le rapport de
performance ne doit pas mélanger ces deux bénéfices.

### 10.7 Le baseline qualité doit être le baseline avec le workspace par stream

L'ancien défaut c=8 était une course split-K, pas une sensibilité ULP du
routeur. Le code actuel possède un workspace par stream. Une évaluation de
qualité INT8 contre l'ancienne image racée attribuerait des différences au mauvais
facteur. Les batteries doivent aussi conserver les deux formes qui distinguaient
le défaut : prompts distincts sans barrière et prompts identiques synchronisés.

---

## 11. Reformulation qui pourrait payer, et mesures bornées

### 11.1 La proposition révisée

1. **W8A8 seulement sur quatre familles au départ** :
   `gdn.in_proj_qkvz`, `hc.up`, `gdn.out_proj`, `qsa.qkv_proj`.
   Scénarios des deux sweeps : **0,2973–0,3666 ms/pas avant producteur**, sans
   conversion démontrée en ITL. Ne pas inclure `hc.inject`,
   `mlp.gate`, `shared_expert.gate_up`, `gdn.in_proj_b_a`, `qsa.index_qk_proj`
   ou `mixer.down`, tous perdants avec Q.
2. **Sorties BF16/FP32** pour routeur, gates d'injection, `lm_head` et sampler ;
   résidu hyper-connecté BF16 ; statistiques RMSNorm/softmax FP32 ; P du PV en
   BF16/FP16.
3. **Quantization de producteur uniquement avec contrat de scale démontré** :
   scale statique, groupe complet, ou deuxième passage compté. Réutiliser les
   primitives d'épilogue MoE par groupes de 32 plutôt que prétendre que le max
   global est gratuit.
4. **MoE séparé du récit INT8** : le prep fusionné est déjà acquis ; la sortie
   directe du second GEMM est une optimisation de dtype indépendante. Ne pas
   additionner leurs anciens coûts au gain W8A8.
5. **KV comme expérience indépendante**, en commençant par le FP8 déjà câblé.
   Si INT8 est nécessaire pour la qualité, utiliser le mécanisme générique
   `INT8_PER_TOKEN_HEAD`, et distinguer cache principal et cache compressé de
   l'indexer.
6. **`lm_head` comme porte séparée éventuelle** : Q vaut 467,67 µs contre 585,67
   pour N dans le gate, mais le serving Cijk est 551,33 µs. Le delta pertinent
   est donc ~0,084 ms/pas, avec sortie logits en précision élevée ; ce n'est pas
   une raison pour quantifier les logits.

### 11.2 Mesures de go/no-go, sans campagne large

| Étape | Mesure bornée | Ce qui arrête le chantier |
|---|---|---|
| **A. Vrais poids** | Quantifier seulement les quatre familles ; erreur de poids et erreur de sortie sur un petit ensemble d'activations réelles, avec scales réelles non puissances de deux. | Toute erreur qui change matériellement les sorties avant même de payer le producteur. |
| **B. Épilogue complet** | Sur ces quatre formes et le plan de production seulement, comparer N, Q→BF16, Q→INT8 avec producteur inclus ; médiane d'au moins trois répétitions. Relevés VGPR/LDS et VALU, pas seulement durée. | Le gain Q→INT8 intégré ne dépasse pas le bruit ou annule les scénarios de 0,2973–0,3666 ms. |
| **C. Un A/B serving** | Mêmes requêtes, même image, un interrupteur ; trace du pas et noms de noyaux. Vérifier que seules les quatre familles changent et mesurer l'ITL, pas la somme des µs. | Gain mural inférieur à la répétabilité, déplacement du coût vers un nouveau quantizeur, ou régression du prefill. |
| **D. KV octets** | A/B BF16/FP8 existant, readers principal et indexer séparés ; enregistrer positions réellement sélectionnées, octets, durées et qualité. | FP8 neutre rejette le gain byte-only **de ce reader** ; ne poursuivre INT8 que pour un mécanisme distinct à borner, comme QK INT8 natif. |
| **E. Routeur** | Sur logits réels, simuler la quantization candidate et compter les flips top-8 ; publier la distribution complète des scales, pas seulement la marge moyenne. | Sortie INT8 rejetée si les flips dépassent le taux de référence ; W8A8 à sortie BF16 reste une question distincte. |
| **F. Qualité après performance seulement** | Une paire baseline/candidate fixe sur MMLU et GSM8K, plus les deux batteries c=8 ; un point de prefill à grand M pour TTFT et qualité. | Pas de déploiement si la qualité sort du bruit du baseline. Aucune campagne de réglage de quantization avant que B/C démontre un gain. |

### 11.3 Les bornes à retenir

* **Dense sélectif :** **0,2973–0,3666 ms/pas** avant producteur pour les quatre
  familles non recouvertes, sur deux sweeps ; le 0,386 ms du rapport à six
  familles est une somme de microbenchmark, pas un gain ITL.
* **Copies de l'ancienne trace :** 0,798 ms exclusif maximum dans le bucket
  hétérogène, mais **non attribuable à INT8**, partiellement déjà supprimé et
  non additionnable au chiffre précédent.
* **KV principal :** 0 à **0,876 ms/pas** sous l'hypothèse extrême « reader deux
  fois plus rapide » ; +0,230 ms pour l'indexer sous la même hypothèse. Ce sont
  des bornes de scénario, pas des prévisions.
* **Ces nombres ne s'additionnent pas** : ils viennent d'images et d'hypothèses
  différentes, se recouvrent et omettent les nouveaux coûts de quantization.

Le gate demandé doit être **sélectif et cumulatif seulement après mesure**. Le
récit « toutes les conversions disparaissent et tous les octets sont gratuits »
est quant à lui réfuté par le code et par la trace.

---

## 12. Sources

### Rapports et données

* `~/Programing/Pro/vllm-meta/vllm-c8-opt/research/w4a8-c8-band/REPORT.md`
* `~/Programing/Pro/vllm-meta/vllm-c8-opt/research/w4a8-c8-band/REPORT-PATHI-FINAL.md`
* `~/Programing/Pro/vllm-meta/vllm-c8-opt/research/w4a8-c8-band/REPORT-PATHL-SERVING.md`
* `~/Programing/Pro/vllm-meta/vllm-c8-opt/research/w4a8-c8-dispatch/REPORT.md`
  et `{gaps,occ,pairs,ceiling,all}-c8.txt`
* `~/Programing/Pro/vllm-meta/vllm-w8a8-fused/research/w4a8-w8a8-fused/REPORT.md`
  et `evidence-gate0/{gate0.hip,gate0.csv,kernels0.log}`
* `~/Programing/Pro/vllm-meta/vllm-degen-1ulp/research/w4a8-degen/REPORT-1ULP-ANALYSIS.md`
* `~/.local/share/w4a8-degen-evidence/1ulp/measure-streamoff-2/probe/pathn-measure-rank0.json`
* `~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv`
* Recompute local : `research/e2e-int8-review/trace-analysis.txt`

### Code

* `tools/rebase-prep/evidence/merge-exec/qwen4-35b-config.json`
* `vllm/models/qwen4_exp/amd/specialized_decode/mono/layout.py`
* `csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip`
* `csrc/rocm/dense_gemm_bf16_gfx90a.cu`
* `csrc/rocm/moe_w4a8_gfx90a.cu`
* `csrc/rocm/moe_w4a8_gfx90a_kernel.hip`
* `vllm/models/qwen4_exp/amd/{qsa.py,qsa_indexer.py,hyperconnection.py}`
* `vllm/models/qwen4_exp/amd/ops/{qsa.py,qsa_prepare.py,hc.py}`
* `vllm/v1/attention/ops/triton_unified_attention.py`
* `vllm/v1/kv_cache_interface.py`
* `vllm/v1/worker/gpu/sample/gumbel.py`

Aucune source externe n'est utilisée.

---

## Glossaire

* **BF16 / FP16 / FP32** — formats flottants 16 bits (bfloat16 / IEEE half) et
  32 bits ; BF16 possède 7 bits de mantisse stockée.
* **INT8 / INT32** — entiers signés 8 / 32 bits.
* **W4A8 / W8A8 / W8A16 / W16A16** — poids 4 bits et activations 8 bits / poids
  et activations 8 bits / poids 8 bits et activations 16 bits / poids et
  activations 16 bits.
* **Q, N, I** — noms des bras du gate : W8A8 INT8, path N BF16, W8A16 avec
  dequantization.
* **TP=2** — tensor parallelism sur deux GPU.
* **GPU** — graphics processing unit, processeur graphique.
* **ROCm** — Radeon Open Compute, la pile logicielle AMD utilisée.
* **MI210 / gfx90a** — carte AMD Instinct et architecture CDNA2 visées.
* **CDNA2** — Compute DNA 2, génération d'architecture des MI200.
* **CU** — compute unit, unité de calcul du GPU ; 104 par MI210.
* **HBM** — mémoire haute bande passante de la carte ; pic nominal ici 1,6 TB/s.
* **MFMA** — matrix fused multiply-add, instruction matricielle AMD.
* **MAC** — multiply-accumulate ; une instruction 16×16×16 en effectue 4 096.
* **VALU** — vector arithmetic logic unit, unité des opérations vectorielles non
  matricielles.
* **LDS** — local data share, mémoire partagée par CU.
* **VGPR** — vector general-purpose register ; son budget influence l'occupation.
* **MoE** — mixture of experts ; ici 8 experts choisis parmi 256 par token.
* **QSA** — attention sparse indexée de Qwen4Exp, avec cache principal et cache
  de clés compressées de l'indexer.
* **GDN** — gated delta network, les 30 couches à attention linéaire/récurrente.
* **KV / K / V / Q** — key / value / query et le cache correspondant.
* **QK / PV** — produits query×key et probabilities×value dans l'attention.
* **RMSNorm** — root-mean-square normalization.
* **HC** — hyper-connection, état résiduel à quatre streams avec combine et
  injection appris.
* **PLE** — per-layer embedding, autre composant du modèle.
* **GEMM / GEMV** — multiplication matrice-matrice / matrice-vecteur.
* **Split-K** — partition de la dimension de réduction K entre workgroups.
* **ITL** — inter-token latency, latence entre tokens décodés.
* **TTFT** — time to first token, coût dominant du prefill.
* **ULP** — unit in the last place, écart d'un représentable flottant au suivant.
* **MMLU** — Massive Multitask Language Understanding, benchmark de
  connaissances et de raisonnement dans de nombreux domaines.
* **GSM8K** — Grade School Math 8K, benchmark de problèmes arithmétiques
  rédigés en langage naturel.
* **JSON** — JavaScript Object Notation, format des enregistrements de marges.
* **MT / NT / U** — paramètres du plan path N : tuiles de lignes de poids, tuiles
  de tokens et profondeur du burst de chargement.
* **M / K / n** — nombre de lignes de sortie d'un poids, dimension de réduction
  du GEMM et nombre de tokens d'activation.
* **c=8 / M=8 / n=8** — huit séquences concurrentes et les huit lignes d'activation
  correspondantes dans les GEMM du decode.
