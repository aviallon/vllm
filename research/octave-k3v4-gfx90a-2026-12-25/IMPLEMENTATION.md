# Octave k3v4 sur gfx90a (CDNA2 / MI210) — implémentation

Base : `feat/perf/prefill-moe-fp16-vec` @ `3e93fb489b` (contient Octave/Qwen4,
worktree `prefill-moe-fp16-vec` intact). Travail : branche locale
`feat/kv/octave-k3v4-gfx90a`, worktree
`/home/aviallon/Programing/Pro/vllm-fork.worktrees/octave-k3v4-gfx90a`.
Aucune mutation cluster, aucun déploiement, aucun push, aucun build/push
d'image Harbor.

## Fichiers modifiés

| Fichier | Changement |
| --- | --- |
| `vllm/v1/attention/backends/rocm_octave_attn.py` | `supports_compute_capability` accepte `get_cdna_version() == 2` (gfx90a) ; `_kernel_tier()` rend `"portable"` sur CDNA2 (pas de cap de splits MFMA) ; le chemin natif de `customize_spec` rejette une géométrie autre que `D=256, RoPE=64` (message `only head dimension 256 with 64 RoPE`). Layouts LBHNC et LBNHC conservés sur CDNA2. |
| `vllm/models/qwen4_exp/amd/qsa.py` | validation de géométrie native `(256, 64)` dans `Qwen4ExpQSAImpl.__init__` avant `OctaveFormat` ; aucune restriction QSA spécifique à RDNA4. |
| `csrc/attention/octave_arch.cuh` | `dot4_i8` utilise `__builtin_amdgcn_sdot4` sur `__gfx90a__` (assemble en `v_dot4c_i32_i8_e32`). |
| `csrc/attention/octave_attn.cu` | helpers `load_k8_dequant` / `load_v8_dequant` (tous formats k3v4/k3v3/compact) ; nouveau `decode_sparse_kernel` portable (QSA, splits, fenêtre exacte) ; nouveaux `prefill_prefix_kernel` et `prefill_chunk_kernel` portables (phase 1 split-KV sur le préfixe packé, phase 2 chunk causal fp16 + merge, espace tourné, softmax log2) ; `window_attn_kernel` réécrit avec boucle uniforme + `__syncthreads()` (sûr wave64) ; `octave_decode_sparse` bascule sur le tier portable quand `octave_decode_wmma` rend 0 ; `octave_prefill_portable` exporté. |
| `csrc/attention/octave_prefill_rdna3.cu` | détection `gfx90a -> arch 2` et appel de `octave_prefill_portable`. |
| `CMakeLists.txt` | `VLLM_OCTAVE_KV` activé aussi quand `VLLM_GPU_ARCHES` contient `gfx90a` (les TU WMMA/MFMA compilent en stubs sur gfx90a). |
| `csrc/attention/octave_torch_bindings.cpp` | commentaire de garde seulement. |
| `docs/design/rocm_octave.md` | contrat d'architecture mis à jour : CDNA2/gfx90a, tier portable, tableau des instructions, note « pas d'instructions MFMA/WMMA CDNA3 sur gfx90a ». |
| `tests/kernels/attention/test_rocm_octave.py` | `ARCH == "cdna2"` (gate + skipif sparse) ; cas sparse BF16 GQA 8 sur CDNA2 ; tests dédiés Qwen4 `test_gfx90a_k3v4_qwen4_decode_matches_reference` (hkv=1, 8 query heads, k3v4, BF16, splits 1/37, `use_wmma` True/False) et `test_gfx90a_k3v4_qwen4_prefill_matches_reference` (préfixe 2 splits, GQA 8:1, k3v4). |
| `tests/v1/attention/test_rocm_attention_backends_selection.py` | éligibilité CDNA2 (`supports_compute_capability`, `_kernel_tier == "portable"`, layouts) ; rejet de géométrie native hors 256/64. |
| `tests/config/test_kv_cache_dtype.py` | contrat de format `octave_k3v4` (slot 248, off_k_nope 32, off_v 104, off_scales 232, 4+1 échelles) et slots k3v3/compact. |

## Choix kernel / CDNA2

- **Pas de MFMA/WMMA sur gfx90a** : `__builtin_amdgcn_mfma_i32_16x16x32_i8`
  (CDNA3) est refusé par LLVM en sélection d'instruction sur gfx90a ; les
  sources `octave_decode_mfma_cdna.cu`, `octave_prefill_cdna.cu`,
  `octave_decode_wmma_rdna3.cu`, `octave_prefill_rdna3.cu` compilent en stubs
  via leurs gardes `__gfx942__` / `__gfx1100__`.
- **Tier portable** déjà prévu par le design (`docs/design/rocm_octave.md`) :
  - cache write / rotate / reduce / window store : kernels portables existants
    de `octave_attn.cu`, valables wave32 et wave64 (shuffles confinés aux
    32 lanes, `__syncthreads` aux points uniformes) ;
  - decode dense / MTP : `decode_kernel` portable, `dot4_i8` -> `sdot4`
    (`v_dot4c_i32_i8_e32`), groupes GQA 1/2/4/6/8 (8 = Qwen4 TP=2) ;
  - decode sparse QSA : `decode_sparse_kernel` portable, un warp logique par
    `(query, head, split)`, même codebook int8 et mêmes échelles que le dense,
    masquage des entrées de la fenêtre exacte, puis `window_attn_kernel`
    inchangé sémantiquement mais rendu wave64-safe ;
  - prefill : `prefill_prefix_kernel` + `prefill_chunk_kernel` portables,
    un warp logique par vecteur query, déquantification `LUT[c]*scale/LUT_ONE`
    en fp32, rotations en espace tourné, split-KV sur le préfixe et merge
    log2 dans `ws` (`[num_splits, total_q, hq, D+2]`).
- **Aucun FP8** : que de l'int8/int4 (poids/CB) et du fp16/bf16/fp32.
- Rotations/échelles : le codebook reste `LUT[bits] * scale / LUT_ONE` ;
  le prefill portable calcule le dot produit directement en fp32 sur les
  valeurs déquantifiées (pas de quantification int8 de la query), ce qui
  explique l'erreur mesurée très faible.
- `opencl`/`openmp` : aucun ; uniquement HIP/C++.
- Instructions gfx90a utilisées : `v_dot4c_i32_i8_e32` via
  `__builtin_amdgcn_sdot4`, `v_perm_b32` via `__builtin_amdgcn_perm` (LUT),
  shuffles `__shfl_xor` (masques <= 16), `exp2f`/`fmaxf`, chargements/écritures
  vectoriels `uint32_t`/`__half` ; pas d'instruction matricielle.

## Ce qui a été vérifié localement

Toolchain : image locale existante
`localhost/vllm-gfx90a:v0.35.0-3e93fb489b-justai8` (HIP 7.16 / clang 24,
torch 2.14+rocm10.1), en lecture seule, sans build ni push d'image.

1. **Compilation HIP** des cinq TU
   (`octave_attn.cu`, `octave_prefill_rdna3.cu`,
   `octave_decode_wmma_rdna3.cu`, `octave_decode_mfma_cdna.cu`,
   `octave_prefill_cdna.cu`) pour `gfx90a`, `gfx942` et `gfx1100` avec les
   **flags de livraison** (`-O2 -g -DNDEBUG -std=gnu++20`, `-DUSE_ROCM`,
   `--offload-arch=<arch>`) : 15/15 OK, aucun warning/erreur des TU Octave.
   `-mllvm -amdgpu-mfma-vgpr-form` accepté aussi sur gfx90a.
   Headers torch remplacés par un stub local pour ce contrôle (aucun ajout
   d'API torch nouvelle dans les launchers) ; les sources réelles sont
   compilées telles quelles.
2. **Contrôle de layout** Python (`check_unpack.py`, sans GPU) : les formules
   C++ `load_k8_dequant`/`load_v8_dequant` reproduisent les 32 lanes × 8 dims
   du `reference_dequantize` pour k3v4 (slot 248), k3v3 (216) et compact (196),
   sur 50 slots aléatoires par format et par lane.
3. **Validation GPU locale (gfx1100, wave32)** : harnais C++ autonome qui
   linke les objets Octave réels compilés aux flags de livraison et appelle
   les launchers `octave_cache_store`, `octave_decode`,
   `octave_window_store`, `octave_decode_sparse`, `octave_rotate`,
   `octave_prefill_portable` avec le dispatch `gcnArchName = "gfx90a"` forcé
   (donc le chemin portable CDNA2), comparé au référence PyTorch
   (`rocm_octave.py`) exécutée dans le conteneur :
   - store : erreur relative K/V `0.0` (bit-exact vs `reference_quantize`) ;
   - decode dense Qwen4 (hkv=1, 8 query heads, k3v4, BF16, 37 splits, MTP 4,
     padding) : rel `7.07e-3` (seuil 2e-2), ligne padding nulle ;
   - sparse QSA (BF16, groupe 8, topk 256) : fenêtre off splits=2 rel
     `7.39e-5` ; fenêtre on splits=16 rel `1.55e-5`, 340 hits exacts ;
   - prefill Qwen4 (GQA 8:1, préfixe 2051 = 2 splits, chunk causal) : rel
     `4.00e-4` ;
   - les trois formats k3v4 / k3v3 / k3v3_compact passent les mêmes checks
     (rel prefill `4.00e-4`, `4.03e-4`, `3.92e-4`).
   Le harnais et ses logs sont copiés dans
   `~/.local/share/aragorn-evidence/octave-k3v4-gfx90a-2026-12-25/`.
4. Ruff (`ruff check`) sur les fichiers Python modifiés : OK ;
   `py_compile` : OK.
5. **Flags parity** : les validations de compilation et le harnais GPU local
   ont été exécutés avec l'ensemble exact des flags de livraison
   (`-O2 -g -DNDEBUG -std=gnu++20`), sans sonde de changement de flag ni
   mesure d'occupation ; aucune conclusion d'occupation/VGPR n'est tirée ici.

## Limites et ce qui reste à valider GPU

- **Aucun GPU gfx90a n'a été exécuté** : l'hôte local expose des gfx1100
  (wave32). La validation ci-dessus couvre la logique/le branchement
  `gfx90a` mais pas l'exécution réelle wave64 (CDNA2) : à refaire sur
  MI210 avec l'extension compilée pour `gfx90a`.
- Les kernels portables gfx90a (prefill et sparse principalement) sont
  **corrects mais non optimisés** : le prefill et le sparse n'exploitent ni
  MFMA ni le partage GQA par bloc ; un profil/benchmark de perf reste à faire
  avant d'en tirer des cibles de débit.
- Le prefill portable utilise 1 warp logique par vecteur query (4 par bloc de
  128) et recopie K/V par warp pour le préfixe (`load_k8_dequant` /
  `load_v8_dequant`), sans tuile LDS partagée : coût mémoire supérieur aux
  tiers WMMA/MFMA.
- Le sparse portable n'est pas couvert par un test `hkv=2` en BF16 groupe 8
  dans le harnais (le test GPU `test_sparse_decode_matches_reference` le
  couvre via `hkv in (1,2)` une fois exécuté sur gfx90a).
- `window_attn_kernel` a été rendu wave64-safe par barrières de bloc et boucle
  uniforme ; il n'a été exécuté qu'en wave32 localement.

### Commandes exactes de validation GPU à lancer sur aragorn (non exécutées)

```bash
# 1. image de test construite depuis cette branche (hors périmètre ici) avec
#    PYTORCH_ROCM_ARCH=gfx90a ; ou build locale dans le conteneur de dev :
#    cd <checkout branch> && PYTORCH_ROCM_ARCH=gfx90a python setup.py build_ext --inplace
# 2. tests kernels Octave (formats, decode, sparse, prefill, Qwen4) :
pytest tests/kernels/attention/test_rocm_octave.py -q
# ciblé gfx90a/Qwen4 :
pytest tests/kernels/attention/test_rocm_octave.py -q -k "gfx90a or cdna2"
# 3. sélection/éligibilité backend :
pytest tests/v1/attention/test_rocm_attention_backends_selection.py -q -k "octave or cdna2"
# 4. contrat de format CPU :
pytest tests/config/test_kv_cache_dtype.py -q -k "octave"
```

Aucune session Kueue `gpu-test`, aucun pod, aucune ressource cluster n'a été
créé. Aucun build/push d'image, aucun déploiement, aucun push git.

## Risques

- **Wave64 non exécuté** : les chemins wave64 (registre/shuffle/barrière) sont
  raisonnés et compilés pour gfx90a mais non mesurés sur MI210 ; à valider en
  priorité sur aragorn.
- **Perf** : le tier portable gfx90a est un tier de correction/bring-up, pas
  une cible de performance ; un prefill long ou un QSA top-k élevé sera plus
  lent qu'un chemin MFMA/WMMA (aucun n'existe sur CDNA2).
- **Validation vectorielle** : le harnais local a utilisé des K/V aléatoires et
  des shapes Qwen4/Octave (256/64, GQA 8, BF16) ; la validation modèle
  complète (cohérence end-to-end) reste à faire.
- **Couverture de tests gfx90a** : `test_rocm_octave.py` est skip si l'op
  `octave_decode` n'est pas enregistré ; une image gfx90a sans
  `VLLM_GPU_ARCHES` contenant `gfx90a` ne doit pas être utilisée pour valider.

## Correction 2026-12-25 (soir) — tier MFMA CDNA2 réel, et état des vérifications

La conclusion « pas de MFMA sur CDNA2 » était fausse : `v_mfma_i32_16x16x32_i8`
est CDNA3-seulement, mais CDNA2 a `v_mfma_i32_16x16x16i8` (16×16×16 int8, un
dword par lane) et `v_mfma_f32_16x16x16f16` (déjà utilisée par le PV). Intrinsics
vérifiées par compilation réelle (hipcc 7.16 / clang 24, `-O2 -g -DNDEBUG
-std=gnu++20 -DUSE_ROCM --offload-arch=gfx90a`) et confirmées en assembleur :
`v_mfma_i32_16x16x16i8 v[0:3], v0, v1, 0` et `v_mfma_f32_16x16x16f16 v[0:3],
v[4:5], v[8:9], 0`.

### Implémentation (commit `146d445ae1`, branche `feat/kv/octave-k3v4-gfx90a`)

- `csrc/attention/octave_decode_mfma_cdna.cu` : le QK int8 prend la largeur au
  compile (`OCTAVE_MFMA_K16` sur `__gfx90a__`, `__gfx942__` inchangé). La
  requête est empaquetée en 16 dwords de 4 int8 (au lieu de 8 longs) et chaque
  bloc de 64 dims fait 4 pas de MFMA 16×16×16 au lieu de 2 pas de 16×16×32 ;
  mapping des dims identique au chemin CDNA3 (`dim = 64b + 16gq + 4h + e`), donc
  K et Q se rencontrent dim pour dim.
- `csrc/attention/octave_prefill_cdna.cu` : même largeur choisie au compile
  pour la phase prefix (16 pas de 16 dims par lane au lieu de 8 pas de 32) ;
  la phase chunk (fp16) et la PV sont communes (le fp16 16×16×16 est identique
  sur CDNA2 et CDNA3).
- `csrc/attention/octave_prefill_rdna3.cu` / `octave_decode_wmma_rdna3.cu` :
  `gfx90a` dispatche vers le tier MFMA (le tier portable reste joignable pour
  référence, `VLLM_OCTAVE_PREFILL_PORTABLE=1` pour le prefill).
- `vllm/v1/attention/backends/rocm_octave_attn.py` : `_kernel_tier()` rend
  `mfma` sur CDNA2, layouts `LBHNC` seulement, `_split_cap = 256`.
- `tests/v1/attention/test_rocm_attention_backends_selection.py`,
  `docs/design/rocm_octave.md`, `csrc/attention/octave_arch.cuh` mis à jour.

Compilation locale des 5 TU aux flags de livraison (`-O2 -g -DNDEBUG -std=gnu++20`,
`-DUSE_ROCM`) pour `gfx90a`, `gfx942`, `gfx1100` : 15/15 OK.

### Validation GPU réelle sur MI210 (gfx90a, wave64) — sessions `gpu-test`

Harnais autonome (sans torch, shim `torch/all.h` fonctionnel, détection d'arch
réelle via `hipGetDeviceProperties`) compilant les vrais objets Octave pour
`gfx90a` puis comparant à la référence PyTorch/`rocm_octave.py` :

| Test (sessions 8–9) | Résultat |
| --- | --- |
| cache store k3v4 | bit-exact (rel K 0.0, V 0.0) |
| sparse decode QSA (portable) | PASS : off 7.4e-5, on 6.2e-5, 339 hits exacts |
| prefill MFMA CDNA2 (Qwen4 GQA 8:1, préfixe 2 splits) | **PASS : 4.0e-4** |
| decode dense MFMA CDNA2 (GQA 8:1, 37 splits) | **ÉCHEC : rel 6.31** |
| sonde fragment `v_mfma_i32_16x16x16i8` | layout confirmé : C = col `l%16`, lignes `4*(l/16)+i` |

Le **decode MFMA est encore faux sur CDNA2** : la sortie est monospike (dim 0 =
42, tout le reste nul) et diffère aussi du portable (rel 1.008). Le prefill
MFMA, qui partage la même intrinsèque et le même mapping dims→k, passe à 4e-4 :
la faute est donc dans le chemin decode (`decode_mfma`), pas dans la largeur
MFMA ni dans la lay-out des fragments. Je n'ai pas pu la localiser dans le
temps imparti (le kernel `decode_mfma` n'avait jamais été exécuté sur du
matériel avant ces sessions). **Sans correction, le tier MFMA ne doit pas être
activé pour le decode en prod.**

### Microbench (même GPU, MI210, clocks verrouillés, 50 iters chaudes, splits 37)

| num_q | MFMA (ms) | portable (ms) | ratio |
| --- | --- | --- | --- |
| 1 | 0.0291 | 0.0715 | 2.46× |
| 2 | 0.0320 | 0.0731 | 2.29× |
| 8 | 0.0353 | 0.1468 | 4.16× |
| 16 | 0.0395 | 0.2197 | 5.57× |
| 64 | 0.1106 | 0.8837 | 7.99× |

(Ce sont des timings de noyau isolé, pas des benchmarks `aiperf` ; **aucune
comparaison contre le chemin prod BF16** n'a été produite : le harnais autonome
ne peut pas compiler les en-têtes C++ de torch dans l'image de session
(`c10/cuda/impl/cuda_cmake_macros.h` absent, `torch/all.h` absent), et je n'ai
pas construit de kernel flash-attention BF16 de référence dans la session.
La baseline réellement mesurée est le tier portable k3v4, pas la prod.)

### Ce qui reste

1. Corriger `decode_mfma` sur CDNA2 (bug non localisé ; prefill OK).
2. Benchmark vs prod BF16 (Qwen4 full-attention / QSA) : nécessite soit une
   image torch compilable dans la session, soit un harnais flash-attention
   BF16 autonome ; puis la campagne b=1…128 et prefill 1k…32k.
3. Validation queue réelle avec le tier MFMA activé après correction.

## Correction 2026-12-25 (nuit) — cause du bug decode, validation MI210 et benchmark vs prod BF16

### Cause et correctif de `decode_mfma` sur CDNA2 (commit `b766c8afb2`)

Le PV CDNA2 construisait le fragment A du MFMA fp16 en élargissant chaque octet
biaisé du codebook en fp16 **dénominal** `[b, 0x00]` (sélecteur `v_perm` `0x0C`),
soit `b * 2^-24`. Or `v_mfma_f32_16x16x16f16` sur gfx90a **flushe à zéro les
entrées fp16 dénormales** : A = 0, donc O = 0, et la sortie écrite devenait
`-corr * kOut` **constant sur les 256 dims**. La rotation inverse FWHT du
`reduce_kernel` transforme un vecteur constant en pic unique en dim 0 — exactement
le `[42.0, -0.0, 0.0, ...]` observé (norme 518 vs 83, rel 6.31).

Le correctif réutilise le schéma déjà valide du prefill/WMMA : `tr4` rassemble les
4 tokens d'une dim dans un dword, `bytes_to_h4` élargit chaque octet biaisé en
fp16 **normal** `1024 + b` (exact), et le débiaisage devient
`corr = 1152 * cp`, `kOut = 1 / (PSCALE * LUT_ONE)`. Aucun test/harnais modifié.

### Validation MI210 réelle (sessions `gpu-test` 10 et 11, 1 GPU, horloges verrouillées)

Compilation locale aux flags de livraison (`-O2 -g -DNDEBUG -std=gnu++20
-DUSE_ROCM --offload-arch=<arch>`) des 5 TU Octave pour gfx90a, gfx942,
gfx1100 : **15/15 OK** (logs `compile-3arch/`).

Harnais réel sur MI210 (session 10, `octave-k3v4-gfx90a-10`, résultats
`gfx90a-sessions/oct10-results/`) :

| Test (gfx90a) | k3v4 | k3v3 | compact |
| --- | ---: | ---: | ---: |
| store K/V rel | 0.0 / 0.0 | 0.0 / 1.6e-5 | 0.0 / 1.6e-5 |
| decode MFMA splits=1 qg=4 | 1.708e-3 | 1.659e-3 | 1.666e-3 |
| decode MFMA splits=37 qg=4 | 1.708e-3 | 1.659e-3 | 1.666e-3 |
| decode MFMA splits=37 qg=1 | 1.708e-3 | 1.659e-3 | 1.666e-3 |
| decode portable splits=37 | 7.07e-3 | 7.05e-3 | 6.57e-3 |
| sparse QSA off / on | 7.4e-5 / 2.4e-4 | 2.1e-5 / 1.9e-5 | 1.2e-4 / 4.6e-5 |
| prefill MFMA cdna (préfixe 2 splits, GQA 8:1) | 9.91e-3 | 9.96e-3 | 1.02e-2 |
| prefill portable (référence) | 4.0e-4 | 4.0e-4 | 3.9e-4 |

Tous les checks `rel < 2e-2` passent, padding nul. L'écart du prefill MFMA
(~1e-2) vient de la quantification int8 de la query du préfixe (le portable fait
un dot fp32 déquantifié) ; c'est le comportement d'origine du prefill CDNA, pas
une régression introduite ici.

### Benchmark comparatif vs prod BF16 (session 11, même MI210, horloges verrouillées)

- **Prod** : harnais Python dans l'image de prod (`vllm-gfx90a:v0.35.0-3e93fb489b-justai8`),
  appelle le vrai `vllm.models.qwen4_exp.amd.ops.qsa.qsa_sparse_paged_attention`
  (kernel Triton split-K + merge) avec la géométrie Qwen4 TP=2 locale : 8 query
  heads, 1 KV head (GQA 8:1), D=256, cache BF16 **entrelacé** `[blocks, PAGE=1088,
  1, 2*D]`, `selection_width` prod = 2051 (budget 2048 + ratio 4 − 1). Le profil
  est celui choisi par `sparse_paged_profile()` (CDNA2) : decode b≤8
  `BM8/BN16/splits64/w4`, b=16 `BM8/BN16/splits32/w4`, b≥32
  `BM8/BN64/splits8/w2` ; prefill `BM16/BN16/splits1/w1` (déjà celui de la
  branche `feat/perf/qsa-prefill-tile`). `kernel_ms` = split-K + merge directs
  avec buffers préalloués (sans l'allocation `torch.empty` de l'API) ; `api_ms`
  inclut cette allocation (~0.04–0.06 ms, dans `prod_bench.jsonl`).
- **Candidat** : harnais C++ autonome (stub torch) compilé et lié aux vrais
  objets Octave (mêmes flags de livraison, `--offload-arch=gfx90a`), cache k3v4
  (slot 248 B, BLOCK=16, 32768 tokens), qui appelle les launchers réels
  `octave_decode` (MFMA dense), `octave_prefill_cdna` (chunk dense, ctx=0) et
  `octave_decode_sparse` (tier portable QSA gfx90a : sparse + fenêtre exacte
  fp16 + reduce). Temps = **1 couche d'attention, kernel seul**, buffers
  préalloués. Note : la baseline « dense prod » = kernel QSA prod avec
  `logical_indices` = toutes les clés (même noyau, sélection dense) ; sparse =
  sélection récente `topk=2051` des deux côtés. Côté candidat : dense decode
  `num_kv_splits` d'entrée 256 (le noyau plafonne `ns = min(256, ceil(8×CU/groupes))`),
  sparse decode `splits=32`, sparse prefill `splits = max(2, min(32, 65536/L))`
  = 32/32/16/8/4/2 pour L=1k…32k.

**Decode dense (MFMA k3v4 vs prod BF16 QSA kernel en sélection dense)**, ms/layer :

| b | KV=1024 prod | k3v4 | ratio k3v4/prod | KV=32768 prod | k3v4 | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1346 | 0.0800* | 0.59 | 0.5576 | 0.0710 | 0.13 |
| 2 | 0.1296 | 0.0526 | 0.41 | 1.002 | 0.0910 | 0.09 |
| 4 | 0.1466 | 0.0531 | 0.36 | 1.459 | 0.1043 | 0.07 |
| 8 | 0.1826 | 0.0514 | 0.28 | 2.375 | 0.1346 | 0.06 |
| 16 | 0.2504 | 0.0597 | 0.24 | 4.620 | 0.2067 | 0.04 |
| 32 | 0.1315 | 0.0701 | 0.53 | 1.305 | 0.4738 | 0.36 |
| 64 | 0.1515 | 0.0864 | 0.57 | 1.927 | 0.8955 | 0.46 |
| 128 | 0.1978 | 0.1203 | 0.61 | 3.180 | 1.647 | 0.52 |

KV=8192 est dans la même veine (prod 0.215–0.874 ms, k3v4 0.0566–0.463 ms,
ratio 0.12–0.53 ; min/max sur b). *Premier point mesuré de la session : médiane
0.0800 ms, minimum 0.0490 ms (jitter de chauffe) ; la médiane reste reportée.

**Prefill dense (chunk MFMA vs prod sélection dense)**, ms/layer :

| L | prod | k3v4 | ratio k3v4/prod |
| ---: | ---: | ---: | ---: |
| 1024 | 0.5554 | 0.1784 | 0.32 |
| 2048 | 1.558 | 0.3864 | 0.25 |
| 4096 | 5.672 | 1.070 | 0.19 |
| 8192 | 22.04 | 3.532 | 0.16 |
| 16384 | 87.97 | 13.46 | 0.15 |
| 32768 | 428.9 | 52.31 | 0.12 |

**Sparse QSA decode (chemin prod réel, topk=2051)**, ms/layer :

| b | KV=1024 prod | k3v4 | ratio | KV=32768 prod | k3v4 | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1398 | 0.2864 | 2.05 | 0.1362 | 0.2696 | 1.98 |
| 2 | 0.1667 | 0.2819 | 1.69 | 0.1627 | 0.2677 | 1.65 |
| 4 | 0.1994 | 0.2723 | 1.37 | 0.1936 | 0.2789 | 1.44 |
| 8 | 0.2571 | 0.2880 | 1.12 | 0.2608 | 0.3101 | 1.19 |
| 16 | 0.3878 | 0.3117 | 0.80 | 0.3958 | 0.3864 | 0.98 |
| 32 | 0.1739 | 0.4261 | 2.45 | 0.1747 | 0.5906 | 3.38 |
| 64 | 0.2123 | 0.6055 | 2.85 | 0.2163 | 0.9736 | 4.50 |
| 128 | 0.3018 | 1.021 | 3.38 | 0.3040 | 1.750 | 5.76 |

(KV=8192 : identique à KV=32768 à ±0.2 %.)

**Sparse QSA prefill (chemin prod réel, topk=2051)**, ms/layer :

| L | prod | k3v4 | ratio k3v4/prod |
| ---: | ---: | ---: | ---: |
| 1024 | 1.045 | 4.186 | 4.00 |
| 2048 | 1.632 | 13.01 | 7.97 |
| 4096 | 3.089 | 39.20 | 12.69 |
| 8192 | 6.124 | 42.10 | 6.87 |
| 16384 | 12.28 | 49.32 | 4.02 |
| 32768 | 24.52 | 346.8 | 14.14 |

**Total 10 couches full-attention Qwen4 (kernel seul, ×10)** : decode dense b=1
KV=1k 1.35 ms prod vs 0.80 ms k3v4 ; b=128 KV=32k 31.8 vs 16.5 ms ; dense prefill
L=32k 4.29 s vs 0.52 s ; sparse decode b=1 KV=32k 1.36 vs 2.70 ms ; sparse decode
b=128 KV=32k 3.04 vs 17.5 ms ; sparse prefill L=1k 10.5 vs 41.9 ms, L=32k 245 vs
3468 ms. Les deux tableaux par forme ci-dessus donnent le reste (×10 direct).

**Débits équivalents (tok/s, kernel seul, 1 couche ; diviser par 10 pour les 10
couches full-attention), prod → k3v4 :**

| b | dense decode KV=1k | KV=8k | KV=32k |
| ---: | ---: | ---: | ---: |
| 1 | 7432→12500 | 4647→17655 | 1793→14077 |
| 2 | 15432→37994 | 6155→30414 | 1996→21968 |
| 4 | 27292→75301 | 9042→51440 | 2742→38344 |
| 8 | 43821→155763 | 11787→97656 | 3369→59453 |
| 16 | 63897→268097 | 12920→166113 | 3463→77399 |
| 32 | 243307→456621 | 81168→191388 | 24525→67545 |
| 64 | 422384→740741 | 115673→246002 | 33211→71466 |
| 128 | 647243→1063830 | 146385→276339 | 40251→77722 |

| b | sparse QSA decode KV=1k | KV=8k | KV=32k |
| ---: | ---: | ---: | ---: |
| 1 | 7151→3492 | 7225→3711 | 7344→3709 |
| 2 | 11996→7094 | 12255→7521 | 12291→7472 |
| 4 | 20064→14689 | 20593→14327 | 20661→14343 |
| 8 | 31114→27778 | 30712→25893 | 30675→25800 |
| 16 | 41254→51335 | 40322→41322 | 40420→41408 |
| 32 | 183992→75103 | 184501→54245 | 183148→54185 |
| 64 | 301430→105706 | 296294→65638 | 295855→65735 |
| 128 | 424174→125312 | 421270→73059 | 421050→73152 |

| L | dense prefill prod→k3v4 | sparse QSA prefill prod→k3v4 |
| ---: | ---: | ---: |
| 1024 | 1843832→5739910 | 979633→244637 |
| 2048 | 1314832→5300207 | 1255015→157390 |
| 4096 | 722158→3826571 | 1326002→104478 |
| 8192 | 371720→2319136 | 1337746→194603 |
| 16384 | 186247→1217485 | 1334121→332218 |
| 32768 | 76408→626380 | 1336193→94474 |

Régressions nommées (toutes sur le **tier sparse portable**, pas le MFMA) :
sparse decode 1.37×–5.76× plus lent que prod (pas de MFMA, un warp par
(row, head) sans partage GQA, moitié de vague wave64 perdue quand `ns=1`) ;
sparse prefill 4.0×–14.1× plus lent (même tier; à L=32768 `splits=2` donc
`ns=1` → 1026→2051 clés par demi-vague active et working set 8 Mo > L2, mesuré
au diagnostic session 12 : `win=0` 183.8 ms à splits 2/4/8 ~181 ms, `win=1`
348/241/210 ms — le coût est bien le noyau portable, pas la fenêtre). Le tier
dense MFMA en revanche est 1.64×–22× plus rapide que le kernel prod en sélection
dense équivalente. Détail complet et diag : `gfx90a-sessions/oct11-results/`,
`oct12-results/`, harnais dans `bench-payload/`.

## Correction 2026-12-25 (nuit 2) — tier MFMA sparse QSA (decode + prefill) sur gfx90a

### Implémentation

- `octave_decode_mfma_cdna.cu` : nouveau noyau `decode_mfma_sparse` (une wave
  par `(query token, KV head, split)`), colonnes MFMA = les 8 têtes GQA du même
  token ; K/V lus depuis `indices` (topk) avec `v_mfma_i32_16x16x16i8` (QK,
  hi/lo query) et `v_mfma_f32_16x16x16f16` (PV), masquage de la fenêtre exacte
  (`wtags`/`stags`, 64 récents + 4 sinks), skip des tuiles/splits vides,
  double échelle de requête par bloc K dans `octave_prefill_cdna.cu`, dispatch
  `octave_decode_wmma` → `octave_decode_mfma_sparse` sur gfx90a/gfx942, log
  unique `[octave] sparse QSA: MFMA CDNA tier decode_mfma_sparse (arch=..., ns=...,
  tps=..., topk=...)`. Le tier portable (`decode_sparse_kernel`) reste le repli.
- Nombre de splits adaptatif (`ns_eff = min(num_kv_splits, ceil(832/waves))`) :
  garde 26 splits pour b≤32, 13 pour b=64, 7 pour b=128, 1 pour les prefills
  L≥832 (une wave par ligne de requête) ; réduit le staging de requête redondant
  et les splits vides.
- `octave_attn.cu` : `window_attn_kernel` réécrit — range CH=28 lignes K/V
  exactes en LDS (une lecture par ligne pour les 8 têtes, online softmax depuis
  LDS, 2 barrières par chunk au lieu de 2 par token, LDS 29 Ko → 2 blocs/CU).
  `window_store_kernel` inchangé (hors coût mesuré). Nouveau `reduce_warp_kernel`
  (un warp 32 lanes par tête, combinaison split + rotation V inverse en
  shuffles sans barrière) utilisé sur gfx90a quand `num_q ≥ 256` et `ns ≤ 64`
  (prefill) ; le reduce 256 threads reste pour les petits decodes.
- Flags de livraison (`-O2 -g -DNDEBUG -std=gnu++20 -DUSE_ROCM`) : compilation
  `gfx90a`, `gfx942`, `gfx1100` **15/15 OK** (logs `compile-sparse-mfma-9/`).

### Validation MI210 (sessions `gpu-test` 13, 14, 18, 24, 25, 26 ; 1 GPU, horloges verrouillées)

| Format | decode dense splits=37 | sparse off / on (fenêtre) | prefill MFMA | prefill portable |
| --- | ---: | ---: | ---: | ---: |
| k3v4 | 1.71e-3 | 5.59e-4 / 4.39e-4 | 8.35e-3 | 4.00e-4 |
| k3v3 | 1.66e-3 | 5.59e-4 / 4.64e-4 | 8.40e-3 | 4.03e-4 |
| compact | 1.67e-3 | 6.22e-4 / 4.86e-4 | 8.44e-3 | 3.92e-4 |

Tous les checks `rel < 2e-2` passent, padding nul ; sparse QSA off/on validé à
chaque étape, y compris le fix du shuffle divergent (source lue par une lane
inactive → pointeur nul, corrigé en exécutant le shuffle sur toute la vague).
Le préfill MFMA dense est passé de 9.9-10.2e-3 à 8.35-8.44e-3 par l'échelle de
requête int8 **par bloc 64** (au lieu d'une échelle globale) ; le reste (~8e-3)
vient de la quantification int8 simple de la requête (le portable fait un dot
fp32 sur K déquantifié ; le decode dense MFMA utilise hi+lo int8). Le log de
session 26 confirme le dispatch : `decode_mfma_sparse (arch=gfx90a..., ns=1,
tps=2064, topk=2051)` pour le prefill et `ns=26` pour le decode.

### Benchmark final vs prod (session 26, même MI210, horloges verrouillées, 1 couche kernel seul, ms)

Prod = `qsa_sparse_paged_attention` BF16/QSA de l'image prod
`v0.35.0-3e93fb489b-justai8` ; candidat = `octave_k3v4` MFMA CDNA2.
`kernel_ms` = split-K + merge directs avec buffers préalloués.

**Sparse QSA decode** (topk=2051), ratio candidat/prod :

| b | KV=1k prod | k3v4 | ratio | KV=8k prod | k3v4 | ratio | KV=32k prod | k3v4 | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1478 | 0.1560* | 1.055* | 0.1395 | 0.1269 | 0.909 | 0.1376 | 0.1283 | 0.933 |
| 2 | 0.1675 | 0.1270 | 0.758 | 0.1666 | 0.1294 | 0.777 | 0.1640 | 0.1301 | 0.793 |
| 4 | 0.1906 | 0.1270 | 0.667 | 0.1973 | 0.1288 | 0.653 | 0.1963 | 0.1290 | 0.657 |
| 8 | 0.2578 | 0.1299 | 0.504 | 0.2624 | 0.1318 | 0.502 | 0.2610 | 0.1323 | 0.507 |
| 16 | 0.3901 | 0.1354 | 0.347 | 0.4011 | 0.1371 | 0.342 | 0.3966 | 0.1370 | 0.345 |
| 32 | 0.1728 | 0.1482 | 0.857 | 0.1741 | 0.1558 | 0.895 | 0.1774 | 0.1557 | 0.877 |
| 64 | 0.2155 | 0.1859 | 0.863 | 0.2162 | 0.1946 | 0.900 | 0.2144 | 0.1931 | 0.901 |
| 128 | 0.3022 | 0.2562 | 0.848 | 0.3059 | 0.3757 | 1.228 | 0.3050 | 0.3728 | 1.222 |

*`min_ms` au premier point KV=1k = 0.1262 ms (médiane 0.1560, jitter de chauffe
comme session 11) ; aux KV=8k/32k la médiane b=1 est 0.1269/0.1283 ms.

**Sparse QSA prefill** (topk=2051) :

| L | prod | k3v4 | ratio k3v4/prod |
| ---: | ---: | ---: | ---: |
| 1024 | 1.0533 | 1.0267 | 0.975 |
| 2048 | 1.6374 | 2.2267 | 1.360 |
| 4096 | 3.0966 | 4.7328 | 1.528 |
| 8192 | 6.1799 | 5.5133 | 0.892 |
| 16384 | 12.3980 | 7.5562 | 0.609 |
| 32768 | 24.7679 | 23.6318 | 0.954 |

**Dense MFMA k3v4** (rappel, reste 0.04-0.62× prod) : decode KV=1k ratio
0.23-0.62, KV=8k 0.08-0.53, KV=32k 0.04-0.52 ; prefill L=1k..32k 0.32 / 0.25 /
0.19 / 0.16 / 0.15 / 0.12. Aucune régression dense ; dense préfill L=32k =
52.63 ms vs prod 433.6 ms.

**Total 10 couches full-attention (kernel seul, ×10)** : sparse decode b=1
KV=32k 1.38 ms prod vs 1.28 ms k3v4 ; b=16 3.97 vs 1.37 ms ; b=64 2.14 vs
1.93 ms ; b=128 3.05 vs 3.73 ms ; sparse prefill L=1k 10.5 vs 10.3 ms, L=8k
61.8 vs 55.1 ms, L=32k 247.7 vs 236.3 ms ; dense decode b=1 KV=32k 5.60 vs
0.69 ms ; dense prefill L=32k 4.34 s vs 0.526 s.

Débits équivalents (tok/s, 1 couche, décode dense = b/temps, sparse prefill =
L/ms×1000, prod→k3v4) : sparse decode b=1 KV=32k 7 267→7 794, b=16 40→117,
b=64 299→518, b=128 420→343 ; sparse prefill L=1k 971→999, L=8k 1331→1496,
L=32k 1325→1389 ; dense decode b=1 KV=32k 1 785→14 407 ; dense prefill L=32k
76→622 tok/s.

### Régressions résiduelles nommées et plan

1. **Sparse decode b=128 à KV≥8k, ratio 1.22** : `ns=7` (896 waves, une vague
   complète de 832) et le noyau `window_attn_kernel` ajoute ~61 µs à b=128
   (diag session 26 : win=0 0.301 ms, win=1 0.362 ms) — le window tourne encore
   un bloc 256 threads par ligne et paie ~50 µs de latence de bloc sur 2
   vagues de blocs. Plan : fusionner la fenêtre exacte (68 tokens) dans le
   noyau MFMA sparse en fp16 MFMA, ou découper la fenêtre sur plusieurs blocs ;
   pipeline le gather de la tuile suivante en registres pour gagner ~15 % de
   plus. Les b≤64 sont tous ≤0.95× prod.
2. **Sparse prefill L=2048/4096, ratio 1.36/1.53** (L=1024 et L≥8192 sont
   ≤0.98×) : à `ns=1` la grille ne fait que 2048/4096 waves (2.5/4.9 vagues de
   la concurrence 832) et la fenêtre exacte coûte 0.50/0.96 ms mesurés au diag
   (win=0 1.72/3.76 ms, win=1 2.23/4.72 ms) ; pour ces L, 50 %/25 % des indices
   sont -1 et le noyau scanne quand même les 129 itérations de tuiles et calcule
   16 colonnes MFMA dont 8 inutiles (GQA 8:1). Plan : tuiler plusieurs lignes
   de requête par bloc (façon BM16 prod) pour réduire le tail de vagues et
   amortir le parcours des indices, et fusionner la fenêtre exacte (même
   chantier que 1) ; à défaut, choisir `ns=2` pour ces L (plus de vagues, coût
   de staging de requête doublé) — non retenu faute de mesure.
3. **Précision préfill MFMA ~8.35e-3 vs portable 4e-4** : échelle de requête
   par bloc 64 déjà ajoutée (9.9e-3 → 8.35e-3) ; le résidu est l'int8 simple
   de la requête. Plan : packing hi+lo de la requête (comme le decode MFMA,
   double le QK) si la précision portable devient une exigence, au prix de
   2× QK sur un chemin qui garde 3-8× de marge sur prod.

Preuves : `gfx90a-sessions/oct13..oct26-results/` (dont `oct26-results/bench/`
prod_bench.jsonl, oct_*.txt, diag2.txt), `compile-sparse-mfma-*/` (15/15
arch+flags), `session26-payload/` ; sessions 13-26 toutes archivées `done`.

## Correction 2026-12-26 — fenêtre exacte MFMA, tuiles compactées et préfill single-int8

### Implémentation (branche `feat/kv/octave-k3v4-gfx90a`)

- `octave_decode_mfma_cdna.cu` :
  - **Sélection des splits** (`octave_decode_mfma_sparse`) par modèle de coût
    continu (tuiles/vague + staging + trafic `mid_o` par split + remplissage
    jusqu'à deux vagues/SIMD) : `ns=13` à b=128, `ns=26` pour b≤32, `ns=1`
    pour les prefills L≥2048, `ns=2` pour L=1024. Évite les splits
    pathologiques (ns=10..26) qui saturaient le reduce.
  - **Liste compacte de tuiles** dans la pré-scan (déjà 4 tuiles/64 lanes en
    parallèle) : les tuiles entièrement `-1` et celles dont les 16 entrées sont
    toutes masquées par la fenêtre exacte (tags `wtags`/`stags` vérifiés) ne
    sont plus parcourues ; le chemin « tuile vide » avec `continue` (qui
    dupliquait les 64 VGPR de `O` en copies PHI et plafonnait l'occupation à 2)
    est supprimé, et le scaling `O *= alpha` est rendu inconditionnel.
  - **Prefetch des métadonnées** de la tuile suivante (`lookup_tile` en tête de
    boucle) et `bshift` (décalage quand `block_size` est une puissance de 2) à
    la place de la division entière dans `lookup`.
  - **Mode requête single-int8** (`LOQ=false`, échelle de requête par bloc 64) :
    template `decode_mfma_sparse<VB,KC,LOQ,T>` ; QK en 16 MFMA au lieu de 32,
    VGPR 167 → **3 vagues/SIMD** (au lieu de 240 → 2) sur le chemin prefill.
    Le flag est passé par `qsa.py` (`max_query_len > 128`) et n'active le mode
    que sur CDNA2 (`use_single = cdna2 && single_q`), gfx942/gfx1100 restent en
    hi+lo (comportement inchangé).
  - **`window_mfma_kernel`** (gfx90a seul ; ancien `window_attn_kernel` conservé
    pour gfx942/gfx1100 et en repli) : une vague par (requête, tête KV), QK/PV
    MFMA 16×16×16 sur les entrées exactes (`wtab`/`stab`), 32 canaux pour les 8
    têtes GQA, **MFMA BF16 natif `v_mfma_f32_16x16x16bf16_1k`** (plus de 200
    conversions fp16), scan compacté par ballot (un atomic par tranche, plus 64
    atomics sérialisés), chargement des indices 4 par 4, préchargement des 16
    fragments K, préchargement V en uint4, rotation FWHT en espace V et écriture
    d'un split `mid_o` ; `octave_attn.cu` le sélectionne sur CDNA2.
  - `bshift` et `single_q` propagés dans les signatures C++ (`octave_attn.cu`,
    `octave_decode_wmma_rdna3.cu`, `octave_torch_bindings.cpp`, schéma
    `octave_decode_sparse(..., bool single_q=False)`).
- Validation MI210 (3 formats, flags livraison) : `ALL CHECKS PASSED` pour
  k3v4, k3v3 et compact — dense decode rel ≤1.71e-3, sparse on 8.3-8.4e-4,
  sparse-on-single 9.8-10.2e-3, sparse prefill 4.3-5.1e-3, prefill MFMA
  8.35-8.44e-3, portable 3.9-4.0e-4 ; logs de dispatch confirmés
  (`decode_mfma_sparse ... hi_lo/single_int8`, `window_mfma arch=gfx90a`).

### Benchmark final (session 45, MI210, horloges verrouillées, image prod identique)

Tableau complet et valeurs en ms : `results/RESULTS-2026-12-26-final.txt`,
preuves brutes `gfx90a-sessions/oct45-results/`.

Ratios k3v4/prod (kernel seul, 1 couche) :
- **Sparse decode** : KV=1k `0.90-1.36` (b=2..128 `0.58-0.91` ; b=1 médiane
  jitter 1.36, min 0.133 ms vs prod 0.131) ; KV=8k `0.89-1.14` (b=2..64
  `0.37-0.94`, b=128 1.078) ; KV=32k `0.87-1.12` (b=2..64 `0.37-0.94`,
  b=128 1.089).
- **Sparse prefill** : L=1k **0.676**, 2k **0.840**, 4k **0.979**, 8k **0.816**,
  16k **0.752**, 32k **0.898** — toutes ≤ 1.0.
- **Dense** : decode 0.23-0.62 (KV1k), 0.08-0.53 (KV8k), 0.05-0.52 (KV32k) ;
  prefill 0.305 / 0.247 / 0.189 / 0.160 / 0.153 / 0.122.

Régressions résiduelles nommées : (1) sparse decode b=128 à KV≥8k : ratio
1.078-1.089 ; le noyau sparse seul gagne (0.263 ms), mais le chemin fenêtre
(exact window shadow + split de reduce supplémentaire) ajoute ~60 µs au-dessus
de prod 0.305-0.310 ms ; les tentatives de split de fenêtre (×4) et de staging
LDS (occupation 1) ont été mesurées et rejetées (régressions 1.2-1.4×) : la
piste restante est de replier la fenêtre exacte dans le noyau sparse ou de
partager les lignes wtab entre requêtes voisines. (2) sparse decode b=1 :
la médiane sur 21 répétitions reste bimodale (0.146-0.178 ms vs prod
0.129-0.131) tandis que `min_ms` est 0.122-0.133 ms (≤ médiane prod), le coût
fixe fenêtre/split (sinks = 5 tuiles à KV=1k) et le jitter hôte/GPU restent
la cause.

Sessions 27-45 archivées `done` (nettoyage cluster vérifié) ; aucun push, aucune
image Harbor, aucune mutation prod.

## 2026-12-26 (nuit 3) — fenêtre exacte fusionnée dans le noyau sparse, staging allégé, mesure interleavée

### Décomposition mesurée avant optimisation (sessions 47-48, 50-52)

Les mesures par noyau (batch de 32-64 lancements dans une paire d'events) et la
trace `rocprofv3` séparent les coûts (b=128, KV=8192, ms) :

| étage | seul (batch) | dans la chaîne |
| --- | ---: | ---: |
| `decode_mfma_sparse` (13 splits, 10 tuiles) | 0.1836 | 0.202-0.207 |
| `window_mfma_kernel` (128 blocs) | 0.0244 | 0.043-0.046 |
| `reduce_kernel` (14 splits) | 0.0213 | ~0.021 |

- **Interaction L2** : sparse et fenêtre se ralentissent mutuellement de ~20 µs
  chacun (+41 µs sur `sp+win`, `win+sp` identique ; `sp+sp` et `win+win` sans
  surcoût ; trace rocprof : sparse 182→203 µs, fenêtre 23.6→44 µs, gaps GPU
  nuls). Cause : le flux de 13.7 Mo de `mid_o` écrit par le sparse évince les
  jeux de lecture (indices 1 Mo, cache 0.5 Mo, wtab 64 Ko) de l'autre noyau.
  Les stores `__builtin_nontemporal_store` (glc slc) suppriment l'interaction
  mais ralentissent le sparse de +36 µs (écriture write-through) : **rejeté**
  (session 53).
- **Fenêtre (b=1, une vague)** : 0.0217 ms dont scan 7.4 µs, QK+softmax ~5.7 µs,
  PV ~4.6 µs, rotation/écriture ~2.6 µs (modes DIAG du probe).
- **Staging requête sparse** (recalculé par chacune des ns vagues) : 20.2 µs
  de latence pour b=1 (une vague/SIMD), S=36.2 µs par vague à 2 vagues/SIMD
  (soit ~72 µs du noyau b=128, 35 % de son temps) ; coût par tuile T=6.8 µs
  (ns=13/tps=160) — le noyau est borné par l'issue (vague64 = 4 cycles par
  instruction) et les latences de chargement.
- **Reduce** : `reduce_kernel` (256 threads, 15 Mo lus pour 14 splits) 21.3 µs
  à b=128, 5.6 µs à b=1 ; `reduce_warp_kernel` est plus lent dans les deux cas
  (23.1 / 17 µs) — seuil `num_q >= 256` conservé.
- **Hôte** : enqueue 10.1 µs (sans fenêtre) / 15.1 µs (avec appel fenêtre
  séparé) ; les médianes single-call intègrent en plus ~13 µs par noyau lancé.

### Implémentation

1. `window_mfma_block<T>` extrait de `window_mfma_kernel` (même corps, `qi`/`kvh`
   passés en paramètres) ; `window_mfma_kernel` reste le wrapper autonome
   (prefill, compact, gfx942 portable).
2. **Scan de fenêtre** : chaque lane parcourt sa tranche d'indices par 8
   chargements groupés, calcule un bitmask de candidats sans branche, et
   n'ajoute un hit qu'avec un `atomicAdd` shared (plus de `__ballot` +
   atomic + `__shfl` par chunk) ; 10.9 → 7.4 µs.
3. **Rotation/écriture fenêtre** : lecture LDS transposée (dim `l32 + 32 d`,
   sans conflit de bancs), signes hissés (un mot par `d`, bit `l32`), stride
   LDS `D + 4` ; 24.7 → 21.7 µs en mode 0 (b=1).
4. **Staging requête sparse** : chargements `uint4` (8 au lieu de 64
   `ushort`), mots de signes hissés (4 chargements au lieu de 64) ; S 20.2 →
   13.7 µs (b=1), 36.2 → 25.8 µs par vague (b=128).
5. **Fusion fenêtre + sparse (CDNA2, décodage hi_lo, K 4/3 bits non compact)** :
   `decode_mfma_sparse` reçoit `win_blocks = num_q * num_kv_heads` blocs
   supplémentaires en tête de grille qui exécutent `window_mfma_block` ; plus
   de noyau fenêtre séparé, plus d'interaction L2, et à b=1 la vague fenêtre
   (1 bloc) tourne en parallèle des 26 vagues sparse : `max(34.5, 22)` au lieu
   de la somme. `octave_window_mfma_eligible` (mfma TU) porte la condition ;
   `octave_decode_wmma`/`octave_decode_mfma_sparse` propagent `wtab`, `stab`,
   `v_signs`, `fuse_window`, `fused_out`. Les instantiations `LOQ=false`
   (prefill single-int8 : 167 VGPR, occ 3) et K compact (166 VGPR, occ 3) ne
   compilent pas le chemin fenêtre (`if constexpr (LOQ && !KC)`) et gardent
   leur budget registres ; `octave_window_mfma` reste le repli (prefill,
   compact, gfx942→portable). Log : `decode_mfma_sparse (..., hi_lo,
   win_fused=1)`.
6. Chaîne (batch, ms) : b=1 KV=8k 0.0669 → **0.0423** ; b=128 0.290 → **0.244** ;
   enqueue hôte 16.6 → 10.8 µs. 3 architectures compilées aux flags livraison
   (15/15) ; ressources gfx90a : hi_lo 207 VGPR / 0 spill / occ 2 / LDS 6728,
   single-int8 167 VGPR / occ 3 / LDS 2052, `window_mfma_kernel` 156 VGPR.

### Validation MI210 (session 55, flags livraison, 3 formats k3v4/k3v3/compact)

`ALL CHECKS PASSED` ×3 : dense decode ≤1.71e-3 ; sparse on 8.07e-4..8.50e-4 ;
sparse-on-single 9.8e-3..10.1e-3 ; sparse prefill 4.3e-3..5.1e-3 ; prefill
MFMA 8.35e-3..8.44e-3 ; portable 3.9e-4..4.0e-4 ; padding nul. Logs de dispatch
confirmés (`decode_mfma_sparse ... hi_lo, win_fused=1` et
`single_int8, win_fused=1` pour le prefill — fusion inactive côté prefill par
construction).

### Benchmark final (session 55, MI210 1 GPU, horloges verrouillées 1700/1600)

Ratios single-call médiane k3v4/prod (même protocole, image prod identique) :
- **Sparse decode** : KV=1k 0.703 (b=1) puis 0.482/0.435/0.317/0.215/0.557/
  0.609/0.607 (b=2..128) ; KV=8k 0.645 puis 0.506/0.399/0.300/0.216/0.722/
  0.754/0.861 ; KV=32k 0.640 puis 0.527/0.398/0.305/0.217/0.731/0.768/0.862.
  **Tous ≤ 0.862**.
- **Sparse prefill** : L=1k 0.637, 2k 0.815, 4k 0.957, 8k 0.799, 16k 0.738,
  32k 0.881 — tous ≤ 0.957 (régression prefill de la fusion sans garde `LOQ`
  mesurée puis corrigée : occ 3 restaurée).
- **Dense** : decode 0.044-0.607 ; prefill 0.321/0.246/0.189/0.161/0.153/0.121.

**Interleavé A/B b=1 et b=128** (4 rounds alternés prod/octave, même GPU
verrouillé, 61/41 appels par round après 8 warmups ; en-tête 0000:e3:00.0
NUMA1, prod Qwen4 sur le claim NUMA0, aucun autre process dans le pod) :

| b | KV | prod p50/min (µs) | k3v4 p50/min (µs) | ratio p50 | ratio min | batch GPU k3v4/prod | host µs k3v4/prod |
| ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | 1k | 128.3 / 122.9 | 83.0 / 74.2 | **0.647** | 0.604 | 0.439 | 10.4 / 98.6 |
| 1 | 8k | 129.4 / 125.9 | 82.2 / 73.9 | **0.635** | 0.587 | 0.442 | 10.3 / 95.9 |
| 1 | 32k | 128.8 / 125.6 | 81.9 / 74.4 | **0.636** | 0.592 | 0.455 | 11.2 / 93.6 |
| 128 | 1k | 303.0 / 291.5 | 183.4 / 179.0 | **0.605** | 0.614 | 0.733 | 10.3 / 99.8 |
| 128 | 8k | 304.2 / 294.9 | 260.6 / 256.3 | **0.857** | 0.869 | 1.067 | 10.8 / 94.5 |
| 128 | 32k | 305.4 / 294.7 | 260.6 / 257.1 | **0.853** | 0.872 | 1.068 | 10.9 / 93.3 |

Médianes par round stables (ex. b=128 8k prod 303.0-305.6 µs, k3v4
260.0-261.0 µs) : la bimodalité b=1 observée en session 45 était un artefact
de premier point (chauffe) ; `min_ms` k3v4 74 µs ≤ prod 123-126 µs.

Census `rocprofv3` (session 56) : candidat b=1 `decode_mfma_sparse<4,false,
true,bf16>` grille 27 blocs (26 splits + 1 fenêtre fusionnée) 36.3 µs +
`reduce_kernel` 5.8 µs ; b=128 grille 1792 blocs (1664 splits + 128 fenêtre)
216.0 µs + reduce 26.6 µs. Prod : b=1 splitk 43.2 + merge 4.5 = 47.7 µs ;
b=128 splitk 216.6 + merge 9.0 = 225.6 µs.

**Résiduel nommé (b=128 KV≥8k, temps GPU pur)** : le noyau fusionné égale le
splitk prod (216.0 vs 216.6 µs) mais notre `reduce_kernel` fp32 sur 14 splits
coûte 26.6 µs contre 9.0 µs pour le merge prod (8 splits) → 242.6 vs 225.6 µs
= **1.075× en temps GPU batch** (le protocole single-call reste à 0.857× car
le chemin Python prod paie ~75 µs de lancement). Piste restante : alléger le
reduce (lecture 14.3 Mo / 8 warps + FWHT à 16 barrières) — non traité ici.

Preuves : `gfx90a-sessions/oct47..oct56-results/` (probe, bench, comm, census
rocprof), `final-pass/` (payloads, scripts, `diag_patch.py`), résultats
synthétiques `results/RESULTS-2026-12-26-final2.txt`. Sessions 46-56 toutes
archivées `done`, aucun job/claim restant ; aucun push, aucune image Harbor,
aucune mutation prod.
