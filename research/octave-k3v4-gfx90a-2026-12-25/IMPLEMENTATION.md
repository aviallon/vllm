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
