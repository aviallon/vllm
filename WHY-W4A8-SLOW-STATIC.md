# Pourquoi le W4A8 est plus LENT que BF16 en serving — analyse statique

- **Date**: 2026-12-09 (Europe/Paris). Analyse **statique** (aucun GPU), branche
  `rebase-prep-qwen4-20261208` @ `c4a34b2054`.
- **Question**: le standalone mesurait notre kernel à **2.62×** vs Triton W8A8 à
  M=1 (PERF-P2B-REPORT.md §8.1) ; le serving mesure **0.83×** vs BF16 à c=1
  (SPEED-REPORT.md §1). Réconcilier.
- **Cadre d'acceptation** (directive opérateur, 2026-12-09) : la baseline de
  référence est **BF16** — l'objectif est ≥ 1.0× vs BF16, pas battre le W8A8.
  La section 5 chiffre la **distance to target** ; la section 8 classe les
  findings par levier.
- **Méthode**: chaque claim est vérifié contre le code du worktree, les logs
  d'evidence committed, ou les rapports de campagne
  (`~/Programing/Pro/w4a8-moe-gfx90a`). Un fait non vérifié porte la mention
  **NON VÉRIFIÉ** ; un fait non mesuré porte **NON MESURÉ**.

## 0. Verdicts en un tableau

| # | hypothèse | verdict | poids dans l'écart Δ=2.21 ms/pas (c=1) |
|---|---|---|---|
| H1 | la baseline du ratio n'est pas la même (W8A8 vs BF16) | **PREUVE** — et plus fort que formulé : le standalone n'a **jamais** battu BF16 à M=1 dans une même session (parité 0.98×) | recadre le paradoxe ; n'est pas un « levier corrigeable » |
| H2 | le kernel tourne-t-il réellement dans le chemin serving ? | **PREUVE** (oui, sans wrapper caché) — mais aux **shapes TP=2**, pas celles du standalone | condition du problème, pas cause |
| H3 | overhead par appel (casts, allocs, taxes fixes du kernel) | **PREUVE** de l'existence (code), **NON VÉRIFIÉ** pour le coût exact | estimé 0.3–0.6 ms/pas (15–27 % de Δ) |
| H4 | Amdahl — part du MoE dans le pas | calcul conditionnel : Δ est **entièrement** attribuable au chemin MoE ; il faut −2.21 ms/pas (−55 µs/couche) | borne du levier |
| H5 | conditions de mesure non comparables (horloges, flush, commits) | **partiellement NON VÉRIFIÉ** ; pas capable d'explainer Δ (sclk 1700 MHz observé, pas de throttle) | écarté comme cause majeure |
| H6 | théorie opérateur : les CUDA graphs ne captureraient pas notre op | **RÉFUTÉE** en l'état : l'op est capturé (44 graphs, aucun repli) ; eager/graph ne mesurent pas la même chose | le phénomène est du **temps GPU**, pas un défaut de capture |

**Lecture** : il n'y a pas de paradoxe à réconcilier au sens « le kernel a perdu
2.62× ». (1) Le 2.62× était **contre le W8A8 quantifié**, jamais contre BF16 ;
la seule comparaison même-protocole contre BF16 à M=1 était déjà une **parité
0.98×** (BENCH-REPORT.md §2, clocks non lockés, géométrie BM64). Le serving à
0.83× est le prolongement de cette parité, pas un effondrement. (2) La
comparaison eager (W4A8 **gagne** 9.46 vs 8.89 tok/s/user) ne mesure pas du
temps GPU : l'eager est borné par le CPU (~106–113 ms/pas). Sous graphs, le pas
est borné par le GPU — et c'est là que le chemin MoE W4A8 coûte 2.21 ms/pas de
plus que celui de BF16 à M=1. Décomposer ces 2.21 ms entre taxes du wrapper,
géométrie TP=2 du kernel et plancher de latence M=1 est le travail du
profilage (test discriminant proposé §7.4).

---

## 1. Les faits du chemin serving (tracé complet)

Chaîne, du checkpoint au kernel, avec les refs :

1. **Sélection du backend** : `select_w4a8_int8_moe_backend` renvoie
   `GFX90A_HIP` sur gfx90a
   (`vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py:36-52`
   `_get_priority_backends`, `:113-152`). Prouvé dans le log de serve :
   `moe | 40 | Gfx90aW4A8Int8Experts [w=int4, a=none] | ... layers.[0-39]`
   (`evidence/speed/ab-1/serve-w4a8-interactivity.log.txt`, ligne dispatch —
   SPEED-REPORT §5). **40 couches MoE, toutes sur notre kernel**, aucun repli
   Triton mélangé.
2. **Classe experts** : `Gfx90aW4A8Int8Experts.apply`
   (`vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py:108-161`)
   fait **un seul appel d'op** : `ops.moe_w4a8_moe_gfx90a(output, hidden_states,
   topk_ids, topk_weights, w1, w1_scale, w2, w2_scale, topk)`. Pas de déquant de
   poids par appel (les poids sont packés au chargement,
   `convert_to_w4a8_int8_moe_format_gfx90a`, oracle `w4a8_int8.py:377-424`), pas
   de quant d'activation côté Python (assert `a1q_scale is None` — « the kernel
   quantizes activations internally », `:147-150`).
3. **Wrapper C++** : `moe_w4a8_moe_gfx90a` (`csrc/rocm/moe_w4a8_gfx90a.cu:152-414`)
   orchestre le kernel vendored **verbatim**
   (`moe_w4a8_gfx90a_kernel.hip`, sha256 `f73758a2…` — **identique octave par
   octave** au `kernel/moe_w4a8.hip` de la campagne à `bdc00f0`, vérifié par
   `sha256sum` des deux fichiers ; le wave-5 DMA est derrière un flag default-off
   et n'a pas touché ce fichier).
4. **Règle M-aware, résolue côté hôte à l'appel** (`.cu:232-249`) :
   `pick_pipeline_separate` / `pick_bmode_auto` / `pick_block_m`
   (`moe_w4a8_gfx90a_kernel.hip:1742-1812`). À M=1 (total=8 slots) :
   **fused, MODE 0, BM 16, WAVES 4, BK 64** — exactement l'instanciation où le
   2.62× a été mesuré (commentaire d'en-tête `.cu:20-27`). En serving decode :
   c=1 → M=1, c=8 → M=8, c=32 → M=32, **tous dans la bande fused BM16** (total
   ≤ 4096). La zone du gain standalone est bien la zone exécutée.
5. **Séquence GPU par appel (chemin fused)** — `.cu:330-408` :
   `memset(counts)` → `moe_hist_kernel` → `moe_schedule_kernel` →
   `moe_scatter_kernel` → `moe_act_quant_kernel` → `dispatch_gemm` gemm1 →
   `memset(out)` → `dispatch_gemm` gemm2 (EPI 2 : reduce pondéré par atomics
   f32 intégré). **8 lancements dans l'op**, plus, hors de l'op mais dans le
   wrapper :
   - `x32.copy_(x)` — cast bf16→fp32 de l'entrée (`.cu:313-318`), **toujours
     déclenché en serving** (hidden_states est bf16) ; le harness standalone
     passait du fp32 prêt — cette taxe n'a **jamais été mesurée** par la
     campagne ;
   - `at::empty({M,K}) fp32` pour `out_f32` (`.cu:289`) et
     `out.copy_(out_f32)` — cast fp32→bf16 de sortie (`.cu:410`) ;
   - `at::empty({ws_bytes})` — workspace par appel (`.cu:262`).
   **Total : ~10 nœuds GPU par couche par appel** en serving vs la séquence
   mesurée en standalone (fp32 in, pas de cast de sortie mesuré dans
   EXPERT_PATH — cf. BENCH-REPORT §3, qui chronomètre align/act_quant/gemm1/
   silu/gemm2/reduce, pas des casts d'entrée/sortie).
6. **Quantification des activations** : à l'intérieur de l'op, par **token**
   (`dim3(M)` blocs, `.cu:344-345`), symétrique dynamique `max|x|/127`, **refaite
   par couche** (l'op est appelé 40 fois par pas) — pas de réutilisation inter-
   couches (les activations diffèrent de toute façon). En standalone la même
   kernel était chronométrée : 0.033 ms à M=1 (BENCH-REPORT §3) — ~10 % du
   EXPERT_PATH de l'époque.
7. **Shapes effectives en serving (TP=2)** : `w1_scale [256, 512, 16]`,
   `w2_scale [256, 2048, 2]` par rank
   (`evidence/analysis-qwen4-w4a8-4.txt:1-2`) → **I_local = 256** (moitié de
   l'intermédiaire 512 shardé par TP), K=2048, E=256, topk=8. Le standalone
   tournait sur **I complet = 512** (BENCH-REPORT « Shapes ») : les shapes du
   kernel en serving **ne sont pas celles du banc d'essai**.
8. **Router, expert partagé, all-reduce** : le routeur
   (`vllm_topk_softmax`, `evidence/speed/ab-1/session.log.txt:24-29`) et le
   shared expert (résout **aucun** scheme, reste bf16 — W4A8-QWEN4-RUN.md:95-96)
   sont identiques dans les deux bras ; l'all-reduce TP est du framework, commun
   aux deux bras. Seule la portion « routed experts » diffère entre les bras.

---

## 2. H1 — La baseline du ratio n'est pas la même : **PREUVE**

Le 2.62× de PERF-P2B §8.1 est mesuré **contre le W8A8-int8 Triton tuné**
(`theirs = tuned W8A8`, même session, router exclu des deux côtés). La baseline
BF16 du serving n'a **jamais** été mesurée dans cette session :

- La seule comparaison même-protocole ours-vs-bf16 à M=1 est
  **BENCH-REPORT.md §2** (session `w4a8-bench1`, 2026-12-08) : ours 0.342 ms vs
  « bf16 floor » 0.3346 ms = **0.98×, parité dans le bruit** — et encore avec
  notre géométrie BM64 d'alors (64× de padding de lignes à M=1, §5) qui a été
  corrigée en wave-4 (BM16 fused, 0.189 ms à M=1 clocks lockés).
- Le chemin BF16 de serving à M=1 est **le plus maigre possible** : le naive
  path sans padding (8 lignes réelles, `num_tokens*top_k*4 ≤ E`,
  BENCH-REPORT §5), aucune quant d'activation, aucune déquant de poids, aucun
  rescale après dot. Battre ce chemin est une barre plus dure que battre le W8A8
  tuné, qui paie sa propre quant d'activation dynamique **dans l'intervalle
  chronométré** (BENCH-REPORT §1 « silu-mul and the activation-quant passes are
  inside both timed spans ») et déplace 2× les octets de poids.
- Le serving confirme la barre : à M=1 notre op est **3–4× moins d'octets de
  poids** que BF16 (≈1.5 vs ≈6 Go/token, SPEED-REPORT §1) et tourne à 8 % du
  roofline — le bras n'est pas limité par la bande passante, donc « moins
  d'octets » ne s'est pas converti en « moins de temps ».

**Conséquence sur l'acceptation** (directive opérateur : ≥ 1.0× vs BF16) : le
standalone n'a **jamais démontré** ce gain — il a démontré 2.62× vs W8A8 et
0.98× vs BF16 (parité, géométrie BM64, clocks non lockés). Le serving à 0.83×
n'invalide donc rien : il prolonge une parité légèrement dégradée.

**NON MESURÉ** : le ratio W4A8-vs-W8A8 **en serving** (le bras W8A8 n'a jamais
été servi sur cette machine). Dire « notre int4 aurait un plus grand ratio face
au W8A8 en serving » est une hypothèse plausible (le W8A8 paie quant+rescale
dans les deux chemins) mais elle n'est sourcée par aucune mesure serving.

## 3. H2 — Le kernel tourne-t-il réellement dans le chemin serving ? : **PREUVE (oui)**, avec la réserve des shapes

- **Oui, sans wrapper caché** : un seul appel d'op par couche
  (`w4a8_hip_gfx90a_moe.py:147-160`), aucun chemin de déquant de poids par
  appel, aucun déplacement de tenseurs hors de l'op en dehors des casts
  d'entrée/sortie du wrapper (§1.5). Le dispatch log prouve que les 40 couches
  sont sur `Gfx90aW4A8Int8Experts` (SPEED-REPORT §5).
- **La zone gagnante est bien exécutée** : M effectif en decode = M tokens du
  batch (c=1 → 1 ; le top-8 réparti sur 256 experts donne ~1 ligne par expert
  touché, 8 experts sur 256) → total = 8 slots → fused/MODE0/BM16, la cellule
  du 2.62× (§1.4).
- **Mais les shapes ne sont pas celles du banc** : TP=2 sharde l'intermédiaire
  (I_local=256, §1.7). À M=1 le kernel est dominé par sa latence (align
  1-workgroup, 8 blocs de GEMM minuscules) ; la demi-largeur de N ne divise
  probablement pas le temps par deux, et le chemin BF16 naive est lui aussi
  latence-borné. **L'effet net de TP=2 sur le ratio standalone→serving est
  NON VÉRIFIÉ** — c'est une des deux inconnues que le profilage doit trancher
  (§7.4).
- Le BENCH-REPORT §6 l'avait déjà écrit noir sur blanc : « At M=8 it falls to
  1.3–1.5× slower than all three Triton paths, and at M≥128 it is 3.1× slower
  than tuned W8A8 » — la fenêtre de gain était **étroite et décodage-only**.

## 4. H3 — Overhead par appel : **PREUVE de l'existence, coût NON VÉRIFIÉ**

Inventaire exhaustif des taxes propres au chemin serving-W4A8 (chacune par
couche, par appel), avec ordre de grandeur :

| taxe | ref | présente en standalone ? | estimé (À MESURER) |
|---|---|---|---|
| cast bf16→fp32 `x32.copy_` + alloc | `.cu:313-318` | **non** (fp32 passé prêt) | 1 nœud, ~2–5 µs |
| alloc + memset `out_f32` (M×K fp32) + cast de sortie `out.copy_` | `.cu:289,410` | **non** (sortie fp32 directe dans le harness) | 2 nœuds, ~4–8 µs |
| workspace `at::empty` par appel (+ workspace13/2 alloués par le modular kernel et **ignorés** par notre op, `modular_kernel.py:1495-1510`) | `.cu:262` | harness : hipMalloc unique | ~0 en replay (pool de graphe), ~1–2 µs en eager |
| `moe_act_quant_kernel` (quant int8 par token) | `.cu:344-345` | oui, chronométré (0.033 ms @ M=1, BENCH §3) | dans les 0.189 ms |
| align/schedule/scatter (sorti 1-workgroup + histogrammes) | `.cu:330-341` | oui — 0.081 ms @ M=1 dans BENCH §3, « demo-scale align, known limitation » | dans les 0.189 ms |
| 40 couches × ces nœuds | — | — | **3 nœuds serveur-seuls × 40 = ~120 nœuds/pas** |

Les trois nœuds « serveur-seuls » (casts + memset) sont estimés à ~3 µs/nœud en replay de
graph (fourchette 1–5 µs typique) : **0.36 ms/pas ± facteur 2, soit 15–27 % de
Δ=2.21 ms**. C'est un levier réel et corrigeable (lire le bf16 directement dans
`moe_act_quant_kernel`, écrire le bf16 depuis l'épilogue gemm2, réutiliser le
workspace du framework), mais il n'épuise pas Δ. **Le coût exact de chaque ligne
est NON VÉRIFIÉ** — le profilage le donnera au microseconde.

Le reste du chemin (align, act_quant, GEMM) était **dans** la mesure standalone
— ces taxes ne peuvent pas expliquer un écart standalone-vs-serving ; elles
fixent le plancher de latence M=1 (0.189 ms/couche si le standalone transférait,
soit 7.6 ms/pas — cf. §5).

## 5. H4 — Amdahl et distance to target (chiffrée, ≥ 1.0× à c=1)

**Attribution de Δ.** Les deux bras partagent machine, wheel, flags, routeur,
shared expert, all-reduce, échantillonnage (SPEED-REPORT §2/§8) ; seule la
checkpoint diffère. Donc, à c=1 :

```
Δ = pas_W4A8 − pas_BF16 = 12.10 − 9.89 = 2.21 ms/pas   (ITL p50, SPEED §1)
  = 55.3 µs/couche MoE (40 couches)
  = 18.3 % du pas W4A8 à retirer pour atteindre 1.0×
```

(tout le Δ est attribuable au chemin « routed experts » — kernels + wrapper —
sous l'hypothèse, étayée ci-dessus, que le reste du pas est identique ; le KV
cache 2.26× plus grand du bras W4A8 ne se lit qu'à 1024 tokens de contexte,
~11 Mo/pas, négligeable devant 2.21 ms.)

**Part du MoE dans le pas (borne conditionnelle).** Si le standalone transférait
telle quelle, le chemin experts vaudrait 40 × 0.189 = **7.6 ms/pas (62 % du
pas)** ; avec I_local divisé par deux (latence-dominated, le temps ne divise
pas), une fourchette plausible est **4–7.6 ms, soit 33–62 %**. Ces absolus sont
**NON VÉRIFIÉS** (transférabilité horloges/protocole §6) — mais la conséquence
est robuste dans tous les cas :

> **Pour passer de 0.83× à ≥ 1.0×, il faut retirer 2.21 ms du chemin MoE,
> soit −29 % à −55 % du temps experts W4A8 courant** (2.21/7.6 à 2.21/4.0),
> quel que soit le répartiteur exact. Un kernel « infiniment rapide » ne suffit
> pas : le wrapper et le plancher latence (align, act_quant) survivent.

**Lecture par forme** (SPEED §1/§9) : c=32 est à parité (Δ ≈ 0.35 ms/pas
d'après l'ITL p50, 0.75 ms d'après le débit agrégat — soit 9–19 µs/couche) — la pénalité se dilue avec M, signature d'un coût **fixe par
appel** dominant à M=1 ; c=8 a une queue bimodale (§9.2, p99 56 ms vs 25.9)
non explicable statiquement — NON VÉRIFIÉ ; le prefill 734k à 0.88× est **déjà
prévu par la campagne** : chunked prefill 4096 tokens → 32 768 slots → pipeline
separate/MODE2/BM64, la zone où le standalone perdait 0.54–0.67× vs W8A8 et
~0.68× vs le bf16 floor (PERF-P2B §8.1, BENCH §2 M=512) — la dégradation de
prefill n'est pas un mystère serving, c'est la faiblesse large-M connue du
kernel, diluée par l'attention/GDN dans le pas total.

## 6. H5 — Conditions de mesure non comparables : partiellement NON VÉRIFIÉ, écarté comme cause majeure

- **Horloges** : standalone p2b2 « Clocks LOCKED » (`sessions/w4a8-p2b2.toml:11`,
  log « clock lock acked ») — **la valeur lockée est NON VÉRIFIÉ** (le log ne
  porte que « acked: 3 »). Serving : `lock_clocks=false`, mais **sclk observé à
  1700 MHz sur 201/311 samples, aucun échantillon < 1550 MHz tant que le GPU
  était occupé** (SPEED §7) — pas de throttling contaminant. Si le lock valait
  le max boost, les horloges sont neutres ; un écart d'horloges ne peut pas
  fabriquer 17 % à horloges serving déjà au plafond.
- **Flush cache** : aucun des deux côtés (BENCH §1 « No cache flush between
  iterations » ; serving ne flushera pas non plus) — neutre.
- **Protocole** : standalone = médiane d'évancements par rep, back-to-back ;
  serving = pas réels en replay de graphe. Le harness standalone mesurait notre
  kernel **sans les casts d'entrée/sortie** (§4) et **avec I complet** (§3).
- **Commits vLLM différents** : banc = image `…c22e8f340d…`, serving = wheel
  `…05ebd35c43…` (toml p2b2 vs SPEED §1) ; le code des experts Triton bf16 n'a
  pas de raison de bouger entre les deux, mais c'est une différence
  d'environnement à garder à l'esprit — NON VÉRIFIÉ qu'il est neutre.
- **Taille de batch** : à c=1 le graphe capturé est de taille 1 (liste de
  capture `decode_cudagraph_capture_request_sizes = [1..32, 40..128]`, log de
  serve) — pas de padding au-dessus de M=1. Neutre.

**Verdict** : ces conditions expliquent au plus la marge de quelques %, pas
Δ=2.21 ms. Elles justifient toutefois de ne **jamais** citer le 2.62× comme
promesse serving.

## 7. H6 — « Les CUDA graphs ne captureraient pas notre op » (théorie opérateur) : **RÉFUTÉE en l'état**, avec une relecture du raisonnement eager-vs-graph

### 7.1 Comment l'arbre décide de capturer — et notre op y passe-t-il ?

`FULL_DECODE_ONLY` → `CudaGraphManager.capture` encapsule **tout le forward**
dans `torch.cuda.graph` (`vllm/v1/worker/gpu/cudagraph_utils.py:455-545` ;
`capture_model` : `vllm/v1/worker/gpu/model_runner.py:1163-1246`). Pas de liste
d'ops « autorisées » en mode FULL : tout ce qui est lancé pendant le forward est
enregistré, **à condition d'être capture-safe** (pas de sync hôte, pas
d'allocation hors pool). Notre op satisfait ces conditions :

- **aucune sync D2H dans le chemin servé** : `grep` sur
  `csrc/rocm/moe_w4a8_gfx90a.cu` ne trouve aucun `Memcpy/Synchronize/item` ; les
  seuls `hipMemcpy`/`hipDeviceSynchronize` du fichier kernel vendored sont dans
  `int main()` du harness standalone (`moe_w4a8_gfx90a_kernel.hip:2456`,
  memcpys `:2750-2758`, sync `:2957`) — **code mort dans un shared object**,
  comme l'énoncé du `.cu:11-13` l'atteste. Toutes les décisions hôte (règle M,
  offsets, tailles de grille) dépendent de formes de tenseurs connues au
  lancement, pas de données GPU.
- **allocations** : `at::empty` (workspace, out_f32, x32) — sous capture, le
  caching allocator sert depuis le pool privé du graphe ; au replay, rien ne se
  ré-alloue. Capture-safe par construction.
- **atomics f32** : un kernel atomique est un kernel comme un autre pour la
  capture ; le `memset(out)` qui le précède est dans le même graphe, même
  stream — ordre garanti au replay.
- **preuve structurelle** : si l'op avait fait syncer, la capture aurait **échoué
  bruyamment** (exception au moment du `torch.cuda.graph`). Or 44 graphs sont
  capturés dans les deux bras et le serving a tourné à 0 % d'erreurs (SPEED §1)
  — l'op est donc capturé. **PREUVE** (statique + logs).

### 7.2 Chemins de break/repli de capture

Les `splitting_ops` (liste visible dans le config de serve : `qwen_gdn_attention_core`,
`linear_attention`, etc.) ne gouvernent que le mode **PIECEWISE** ; en FULL ils
sont inopérants, et `use_breakable_cudagraph=False` dans le config résolu
(log `serve-w4a8-interactivity.log.txt:28`). Aucun op custom ne « coupe » un
graphe FULL. **PREUVE** (code + config résolu).

### 7.3 Ce que couvrent les « 44 graphs »

`decode_cudagraph_capture_request_sizes = [1..32] + [40..128 pas de 8]`
= **32 + 12 = 44** descriptors de décodage (log de serve, même ligne que §7.2 ;
la barre « Capturing CUDA graphs (FULL): 0/44 » confirme). Le préfill n'est pas
capturé (mode FULL_DECODE_ONLY). Aucune ligne de warning de repli au W4A8 dans
les logs de serve committed ; le profiler (sub-364) confirme : **même nombre de
graphs dans les deux bras, capture W4A8 15 s / 0.57 GiB, aucun warning propre
au W4A8**. **PREUVE**.

### 7.4 Alors pourquoi « eager gagne, graphe perd » ? — c'est la mesure qui change, pas le chemin

- En eager, le pas vaut **106–113 ms** (9.46/8.89 tok/s/user) : le CPU qui
  lance les kernels domine à 10× près (SPEED §10 quantifie : graphs valent 10.9×
  au bras BF16 — 96.50/8.84 — et 8.5–8.6× au bras W4A8 — 80.39/9.31 ou /9.46). À ce régime, 2.21 ms de GPU sont invisibles
  et le ratio eager (+6 % pour W4A8) ne mesure presque que du CPU.
- Sous graphe, le pas est borné par le GPU : 12.10 vs 9.89 ms. Les kernels
  rejoués sont **les mêmes** que ceux lancés en eager (même op, même règle
  résolue à la capture pour chaque taille de batch). Rien dans le chemin capturé
  ne « fusionne » ni « réordonne » nos kernels : la capture enregistre la
  séquence telle quelle.
- Conclusion : l'écart eager/graph n'est **pas** une pathologie de capture du
  W4A8 ; c'est le premier régime où l'on voit du **temps GPU** — et ce temps-là,
  le chemin MoE W4A8 le trouve 2.21 ms/pas plus cher que le chemin BF16 à M=1.
  Ce qui le coûte (casts du wrapper, géométrie TP=2, plancher latence M=1) est
  l'objet de §4–§5 et du test ci-dessous. **PREUVE** pour la réfutation de la
  théorie ; **NON VÉRIFIÉ** pour la décomposition fine du temps GPU (le replay
  pourrait ajouter un coût par nœud différentiellement sensible au nombre de
  nœuds — notre op en ajoute ~3/couche de plus que le chemin Triton, cf. §4).

### 7.5 Test discriminant PROPOSÉ au worker de profilage (sub-364)

1. **Shapes TP=2 hors serving** : `tools/rebase-prep/w4a8-qwen4/w4a8_op_microbench.py`
   (existe déjà, conçu exactement pour cette question) — mesurer l'op aux shapes
   du rank (w13 [256,512,1024], w2 [256,2048,128], M=1, **entrée bf16**) dans
   les trois protocoles `amortized` / `sync_per_rep` / `l2_flush`, et contre un
   run tp=1 (I=512). Discrimine : artefact de protocole (harness) vs effet TP=2
   (shapes) vs coût wrapper (bf16 in/out vs fp32).
2. **Trace rocprofv3 d'un pas de décodage c=1 sous graphe**, les deux bras :
   compter les instances `moe_*` par pas (attendu : 8/layer × 40 = 320 dans
   l'op + 80 de casts/memsets), somme du temps GPU par noyau, et **temps mort
   entre nœuds** dans la fenêtre du pas ; comparer chaque noyau à la décomposition
   par étage du standalone (BENCH §3) et à 12.10/9.89 ms.
3. **Contrôle interne** : le même tracé sur le bras BF16 donne la part experts
   de chaque pas sans hypothèse — c'est la mesure qui remplace la borne
   conditionnelle de §5.

---

## 8. Classement par levier — quoi corriger pour approcher 1.0× (rappel : cible = retirer 2.21 ms/pas à c=1, 55.3 µs/couche)

1. **Décomposer d'abord (profil §7.5)** — sans ça, chaque levier ci-dessous est
   une estimation. C'est le premier ordre de grandeur à obtenir : part experts
   par pas, part wrapper, part Triton-BF16.
2. **Géométrie/latence du kernel à M=1 sous TP=2** (candidat principal, poids
   inconnu mais probablement le plus gros) : c'est la zone où le standalone
   promettait le plus et où l'écart serving est le plus grand ; le microbench
   tp=1/tp=2 le chiffrera en une session. Pistes si confirmé : BM16 déjà pris,
   rester sous le fused BM16 ; le vrai levier serait la réduction du plancher
   (align 1-workgroup, act_quant) — known limitation du campaign.
3. **Taxes du wrapper (0.3–0.6 ms/pas estimé, 15–27 % de Δ)** : fuse le cast
   bf16 dans `moe_act_quant_kernel` (il lit déjà fp32 — le lire bf16 supprime
   x32 + alloc), écrire le bf16 directement depuis l'épilogue gemm2 (supprime
   out_f32 + memset + cast), réutiliser `workspace13/2` que le modular kernel
   alloue déjà et que l'op ignore. ~10 lignes de wrapper, zéro risque kernel.
4. **Prefill** : la faiblesse large-M est documentée campagne (0.54–0.68×) ;
   un garde M (router vers un chemin bf16/Triton au-dessus d'un seuil de
   slots) transformerait le 0.88× de prefill en ~1.0× au prix de la perte de
   la quant en prefill — décision de design, pas un fix.
5. **Ne pas courir après les horloges** : écarté (§6).

## 9. Registre NON VÉRIFIÉ / NON MESURÉ

- Valeur des horloges lockées en campagne (« acked: 3 », unité inconnue).
- Transférabilité des absolus standalone (0.189 ms) vers serving (horloges,
  I_local, casts) — d'où la borne conditionnelle §5.
- Coût réel des 3 nœuds « serveur-seuls » par couche en replay de graphe.
- Ratio W4A8-vs-W8A8 **en serving** (jamais mesuré).
- Queue bimodale ITL à c=8 (SPEED §9.2) — non explicable statiquement.
- Neutralité des commits vLLM différents banc-vs-serving sur le code Triton bf16.

## Glossaire

- **BF16** — bfloat16, checkpoint non quantifié (baseline d'acceptation).
- **W8A8** — poids int8 × activations int8 (chemin Triton de la baseline
  standalone).
- **W4A8** — poids int4 group-128 × activations int8 dynamiques par token
  (notre kernel HIP gfx90a).
- **ITL / TTFT / ISL / OSL** — inter-token latency / time-to-first-token /
  input / output sequence length.
- **MoE / E / topk** — mixture of experts ; nombre d'experts (256) ; experts
  activés par token (8).
- **TP=2** — tensor parallel sur 2 GPU (l'intermédiaire des experts est shardé,
  I_local=256).
- **EXPERT_PATH** — somme chronométrée align→gemm2→reduce, router exclu
  (protocole du banc standalone).
- **FULL_DECODE_ONLY / PIECEWISE** — modes de capture CUDA graph : graphe complet
  du pas de décodage vs morceaux séparés par op de coupe.
- **DRA** — Dynamic Resource Allocation (claim exclusif de GPU en session).
- **sclk / mclk** — horloges shader / mémoire.
- **AITER** — bibliothèque de kernels d'inférence AMD (hors gfx90a ici).
- **GDN** — gated delta network (couches d'attention linéaire du modèle).