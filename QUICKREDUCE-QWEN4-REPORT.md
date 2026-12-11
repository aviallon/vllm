# QuickReduce sur le serving Qwen4-35B-A3B W4A8 (TP=2, MI210/gfx90a)

Réponse en une ligne : **QuickReduce n'est pas utilisé, et l'activer serait une
régression.** Le collectif du groupe `tp:0` est le `CUSTOM` de vLLM
(`cross_device_reduce_1stage`) ; `QUICK_REDUCE` est instancié mais désactivé par
défaut, et même activé il resterait inatteignable aux tailles du modèle sans un
second réglage. Mesuré ce jour sur la même image, à la taille réelle du payload :
**QR INT8 = 20,25 µs/appel contre 5,58 µs pour CUSTOM (×3,6)**, soit **+1,20 ms par
pas de décodage, +10,2 %** — davantage que le coût mesuré de la perte complète du
collectif custom (+0,67 ms, +5,7 %). Le régime sans perte (FP) est moins mauvais
et toujours perdant : 10,21 µs, **+3,2 %**.

Rien n'a été activé, ni en production ni sur un checkpoint. Le wheel servi
(`v0.31.1rc0-05ebd35c43-justai121`) n'a pas été touché.

---

## 1. Le collectif du serving : CUSTOM, pas QuickReduce

### 1.1 La preuve vient du log du serving lui-même

`gpu-test-w4a8-prof-6` (session de profilage du modèle, 2026-12-10,
`/srv/gpu-test-sessions/gpu-test-w4a8-prof-6/session.log:46`) :

```
Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'
out of potential backends: ['FLASHINFER_PCIE_IPC', 'FLASHINFER', 'NCCL_SYMM_MEM',
 'QUICK_REDUCE', 'AITER_CUSTOM', 'CUSTOM', 'SYMM_MEM', 'PYNCCL']
```

`QUICK_REDUCE` figure dans la liste **potentielle** et pas dans la liste
**activée**. Le rapport de profilage (`SERVING-PROFILE.md` §4, worktree
`vllm-w4a8-profile`) confirme par la trace `rocprofv3` que le noyau exécuté est
`vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>`, 81,8 fois par pas à c=1
(82,4 à c=8), à 8,8 µs puis 13,1 µs par appel.

### 1.2 Pourquoi : la valeur par défaut, puis un plancher de taille

La sélection se fait dans `vllm/distributed/device_communicators/cuda_communicator.py` :
`QuickAllReduce` est construit (`:208`, sur `self.cpu_group`) dès que le
all-reduce custom est autorisé sur ROCm et que `VLLM_BATCH_INVARIANT` est faux,
puis n'entre dans la chaîne de dispatch que si `not qr_comm.disabled` (`:371`).
Dans `all_reduce()` l'ordre est **QR → AITER_CUSTOM → CUSTOM → batch-invariant →
SYMM_MEM → PYNCCL** (`:417-470`) : si QR était éligible, il passerait *avant*
CUSTOM.

`quick_all_reduce.py` refuse le chemin pour **deux** raisons indépendantes :

| # | condition (source) | valeur | effet sur Qwen4 |
|---|---|---|---|
| B1 | `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` — défaut `"NONE"` (`envs.py:1707-1711`), et `init_quick_all_reduce` sort en `logger.debug` sur `NONE` (`quick_all_reduce.py:186-191`) | `NONE` | `disabled = True` → absent de la liste de dispatch |
| B2 | `should_quick_allreduce` exige `inp_size >= min_size` (`:353-374`), où `min_size` vient de `_QR_MIN_SIZE[(dtype, world_size)][niveau]` (`:51-62`) sauf override `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB` (`:302-320`) | plancher de table | même activé, le payload est 250-500× sous le plancher |

Le payload réel du modèle : `hidden_size = 2048` (`/srv/models/Qwen4-35B-A3B-W4A8/config.json`),
40 couches, 256 experts, donc **4 096 B à c=1** (1 × 2048 × 2 B) et **32 768 B à
c=8**. Avec `VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16` à `True` par défaut, la
ligne de table lue est `(float16, 2)`

```
_QR_MIN_SIZE[(torch.float16, 2)] = [1 MB, 2 MB, 2 MB, 1 MB, 1 MB]   # FP, INT8, INT6, INT4, INT3
```

soit **1 MiB au meilleur cas** (FP/INT4/INT3) et **2 MiB en INT8** — contre 4 KiB
à c=1. Le plus petit plancher de toute la table vaut 1 MiB : aucune valeur de
quantification ne rend QR atteignable à cette taille. Le plafond
`VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB` n'a jamais été le blocage : sans
réglage il vaut `ops.qr_max_size()` = 2 GiB (`csrc/rocm/quickreduce/custom_quickreduce.cu:88-91`,
vérifié dans le conteneur : `qr_max_size_bytes 2147483648`).

### 1.3 Ce qui n'est PAS un blocage

- **L'architecture.** Le fork porte le correctif `f2879d92d1` « [ROCm] Add gfx90a
  to custom/quick all-reduce allowlists » (12 juin 2026) qui ajoute `gfx90a` à
  `_rocm_arch_available()` (`quick_all_reduce.py:331-341`, liste
  `["gfx90a", "gfx94", "gfx95"]`) et à `platforms/rocm.py:use_custom_allreduce()`.
  `csrc/rocm/quickreduce/base.h` porte les deux correctifs CDNA2 (bit `glc` pour
  MUBUF, registre MODE `0xdc1` pour l'overflow fp16).
- **La présence des noyaux.** `csrc/rocm/quickreduce/{torch_bindings.cpp,custom_quickreduce.cu}`
  sont dans `VLLM_EXT_SRC` du chemin HIP **inconditionnellement**
  (`CMakeLists.txt:373-375`), et `quick_ar = True` à l'import
  (`quick_all_reduce.py:21-26`). Mesuré dans le conteneur servi : `qr_max_size()` répond.
- **La taille du monde / la topologie.** `world_size ∈ {2,4,8}` et, à 2 rangs,
  `fully_connected` n'est pas exigé (`quick_all_reduce.py:161-172`) ; la session a
  rapporté `custom_fully_connected: true` sur la paire allouée.

### 1.4 Le « déjà activé par le passé » — ce qui existait réellement

L'activation existe bien, en variables d'environnement, et elle a servi :

- `aragorn/helmfile/values/vllm-deepseek41.yaml:65,75` — `quickReduceQuantization: "INT8"`,
  `quickReduceMinSizeMb: "0"` (release `vllm-deepseek41` révision 51), rendues par
  `vllm-deepseek41/templates/base-gfx90a.yaml:107-116`.
- `aragorn/vllm-kserve/templates/qwen3-6-35b.yaml:200-204` — `INT8` + `CAST_BF16_TO_FP16=0`
  + `MAX_SIZE=256`, **sans** override de plancher : à cette configuration le
  drapeau est inerte pour les payloads de décodage (voir §1.2), ce qui correspond
  à un « activé » qui ne changeait rien sur le fil — motif identique à celui
  décrit dans `research/deepseek-v41-flash-int4-2026-12-02/quick-reduce-2026-12-07/RAPPORT.md`
  §2, dont les mesures (TP=4, 8×MI210, même famille d'image) donnent
  **c1 36,94 → 40,26 ms (+9,0 %)**, c8 jamais meilleur, et une sortie greedy qui
  change (le codec INT8 n'est pas numériquement neutre).

### 1.5 Un piège d'infrastructure rencontré, qui n'a rien à voir avec QR

La première session de mesure a échoué à *initialiser* `CustomAllreduce` :
`hipErrorInvalidValue` dans `ops.allocate_shared_buffer_and_handle`. Cause,
reproduite en A/B **dans le même pod** : l'image cuit
`ENV HSA_ENABLE_IPC_MODE_LEGACY=1` (`docker/Dockerfile.rocm:404`) et, sur gfx90a,
cette valeur casse `hipIpcGetMemHandle` / `hsa_amd_ipc_memory_create` avec
`INVALID_ARGUMENT`. Les pods de serving exportent `=0` ; un pod de session qui ne
l'exporte pas ne peut pas monter un collectif IPC.

| dans le même pod | `hipIpcGetMemHandle` | `ops.allocate_shared_buffer_and_handle(1 MiB / 8 MiB)` |
|---|---|---|
| `HSA_ENABLE_IPC_MODE_LEGACY=1` (ce que cuit l'image) | FAIL `invalid argument` | FAIL / FAIL |
| `HSA_ENABLE_IPC_MODE_LEGACY=0` (ce qu'exportent les pods de serving) | OK | OK / OK |

Même fait déjà documenté côté infra : `aragorn/kserve-configs/templates/vllm-gfx90a-pd-ipc.yaml:90-104`
(« HSA-IPC root cause, isolé par A/B le 2026-10-14 »). Conséquence pratique : toute
mesure de collectif dans une session `gpu-test` doit poser cette variable, sinon
elle mesure l'absence d'IPC et non le noyau.

---

## 2. Mesure : QR contre CUSTOM aux tailles du modèle

Session `gpu-test-w4a8-qr-7` (2026-12-11 10:57→11:58 UTC, 2× MI210 gfx90a, paire
`0000:43:00.0` + `0000:63:00.0` ; `qr-6`, la reproduction, avait la paire
`0000:03:00.0` + `0000:25:00.0`, deux paires distinctes du même groupe XGMI de
4 cartes — hops=1 au `rocm-smi --showtopo` du nœud), image
`v0.31.1rc0-05ebd35c43-justai121@sha256:649411d4…8f9f9bf`, `vllm 0.31.1rc0+05ebd35c43`,
`torch 2.12.0+rocm10.0.0`, `lock_clocks: false` (fréquences relevées dans le log).

Objet mesuré : les classes du moteur elles-mêmes — `CustomAllreduce` et
`QuickAllReduce` construits sur un groupe gloo exactement comme le fait
`CudaCommunicator` — interrogées par leurs points d'entrée de production :
`CustomAllreduce.custom_all_reduce()` sous `with ca.capture()`, et
`QuickAllReduce.quick_all_reduce()` après `should_quick_allreduce()`. Le chiffre
retenu est **le rejeu d'un graphe CUDA de 82 appels** (le régime du serveur, où
le coût Python/host disparaît) ; le mode *eager* est relevé aussi et vaut ~20-21 µs
pour CUSTOM (copie hôte + dispatch), ce qui explique l'écart avec les 14,4 µs de
trace de la campagne DeepSeek.

Quatre bras, dans un seul pod, dos à dos, ne différant que par l'environnement :

| bras | environnement | `qr_comm.disabled` | `should_quick_allreduce` à 4 KiB / 32 KiB / 80 KiB |
|---|---|---|---|
| A | *(rien)* — le défaut servi | **true** | — (jamais consulté : absent du dispatch) |
| D | `QUANTIZATION=INT8` | false | **false / false / false** |
| B | `INT8` + `MIN_SIZE_BYTES_MB=0` | false | true / true / true |
| C | `FP` + `MIN_SIZE_BYTES_MB=0` | false | true / true / true |

Le bras D est le contrôle qui compte : avec le drapeau seul, le prédicat **sait
dire non** aux trois tailles — le drapeau est inerte, exactement comme le prédit
la table `_QR_MIN_SIZE[(fp16,2)][INT8] = 2 MiB`.

### 2.1 Coût par appel (µs, rejeu de graphe de 82 appels, moyenne des 2 rangs)

| payload | ce qu'il représente | CUSTOM | QR INT8 | QR FP |
|---|---|---|---|---|
| **4 096 B** | c=1 (1 × 2048 × 2) | **5,58** | 20,25 (×3,63) | 10,21 (×1,83) |
| **32 768 B** | c=8 (8 × 2048 × 2) | **7,01** | 20,57 (×2,94) | 10,32 (×1,47) |
| 81 920 B | c=8 de DeepSeek-V4.1 (8 × 5120 × 2) | 10,01 | 21,58 (×2,16) | 11,96 (×1,19) |

Les deux rangs sont d'accord à moins de 0,01 µs près. Une session précédente
(`w4a8-qr-6`, même image, **autre paire de cartes**, 40 min plus tôt) a mesuré les mêmes
grandeurs à 5,90 / 20,42 / 10,29 µs (4 KiB) et 7,05 / 20,46 / 10,38 µs (32 KiB) :
écart ≤ 5 %, aucun signe inversé.

Deux signatures lisibles dans ces nombres :

- **QR a un coût quasi fixe** (20,4 µs de 4 KiB à 33 KiB) : c'est la
  synchronisation, pas les octets. Cohérent avec le noyau :
  `AllReduceTwoshot` est instancié pour *toutes* les tailles de monde
  (`custom_quickreduce.cu:98-140`, aucune instanciation one-shot), et son
  `run()` fait deux phases — écriture par segment + attente de drapeaux, puis
  réécriture de la somme + seconde attente (`quick_reduce_impl.cuh:706-800`).
  À `world_size=2`, CUSTOM fait **une** phase (`cross_device_reduce_1stage`).
- **Le codec INT8 est le plus lent** : sa quantification pèse plus qu'elle
  n'économise à ces tailles (20,4 µs contre 10,3 µs en FP). La ligne
  « INT8 pour les gros buffers » de la table `_QR_MIN_SIZE` (2 MiB à 2 rangs)
  est cohérente avec cette mesure.

### 2.2 Ce que cela coûte dans un pas de décodage

Base : 82 appels d'all-reduce par pas au groupe TP (2 par couche × 40 couches +
queue ; 82,4 à c=8), et les temps de pas du rapport de profilage
(`SERVING-PROFILE.md` §5) — ITL p50 11,770 ms à c=1, 21,283 ms à c=8.

| | c=1 (payload 4 KiB) | c=8 (payload 32 KiB) |
|---|---|---|
| CUSTOM (servi) | 0,458 ms/pas — 3,9 % du pas | 0,577 ms/pas — 2,7 % du pas |
| **QR FP** | 0,837 ms → **+0,379 ms, +3,2 %** | 0,850 ms → **+0,273 ms, +1,3 %** |
| **QR INT8** | 1,661 ms → **+1,203 ms, +10,2 %** | 1,695 ms → **+1,118 ms, +5,3 %** |

Trois recoupements indépendants :

1. **Campagne DeepSeek (TP=4, 8×MI210, 2026-12-07)** : +9,0 % à c=1 pour QR INT8
   — du même ordre que les +10,2 % extrapolés ici (TP=2), sur un modèle 2,5× plus
   large par appel (donc un CUSTOM 2,4× plus cher, 14,4 µs contre 5,9), ce qui
   déplace le coût fixe de QR au même endroit.
2. **A/B `--disable-custom-all-reduce` de la campagne de profilage** : retirer
   CUSTOM coûte **+0,666 ms/pas à c=1 (+5,7 %)** et **+3,226 ms à c=8 (+15,2 %)**.
   Autrement dit : **QR INT8 (+1,20 ms) coûterait plus cher que de n'avoir aucun
   collectif custom du tout** (+0,67 ms), et QR FP (+0,38 ms) mangerait la moitié
   du bénéfice que CUSTOM rapporte.
3. **La trace `rocprofv3`** price le CUSTOM à 8,8 µs/appel (0,717 ms/pas) contre
   5,6-5,9 µs au rejeu de graphe ici : les deux instruments encadrent la même chose,
   et l'écart (latence de dispatch incluse dans la trace) ne change aucun signe.

### 2.3 Justesse

Écart entre les sorties des deux collectifs, même entrée aléatoire bf16 :

| codec | max\|Δ\| à 4 KiB | max\|Δ\| relatif | identique bit à bit |
|---|---|---|---|
| INT8 | 0,0391 | 5,16 (sur valeurs proches de zéro) | non |
| FP | 0,0156 | 0,0074 | non |

Le régime FP est « presque » neutre (0,7 % au pire, sur des valeurs ~2 en bf16,
soit un ou deux ulps) mais **pas bit-identique** : CUSTOM somme en bf16 dans les
registres, QR somme en fp32 puis convertit. Le régime INT8, lui, quantifie — et
la campagne DeepSeek a mesuré que cela suffit à changer une sortie greedy
reproductible 24/24.

---

## 3. Ce que l'activation demanderait, et ce qu'elle changerait

Aucune de ces étapes n'a été exécutée. Elles sont écrites ici pour être
instruites, pas pour être lancées : la mesure du §2 conclut au refus.

### 3.1 Les variables (et rien d'autre)

| variable | valeur nécessaire | à quoi elle sert (source) |
|---|---|---|
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` | `FP` \| `INT8` \| `INT6` \| `INT4` \| `INT3` | sort de l'early-return `NONE` (`envs.py:1707-1711`, `quick_all_reduce.py:186-191`) |
| `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB` | `0` (aucun plancher) | sans lui, la table impose ≥ 1 MiB et le chemin reste inatteignable (`quick_all_reduce.py:247-250, 302-320, 353-374`) |
| `HSA_ENABLE_IPC_MODE_LEGACY` | `0` | **prérequis déjà satisfait en production** ; sans lui, aucun collectif IPC ne s'initialise (§1.5) |

Facultatifs, non bloquants : `…_MAX_SIZE_BYTES_MB` (défaut 2 GiB, jamais atteint),
`…_CAST_BF16_TO_FP16` (défaut `True`), `…_QUANTIZATION_MIN_SIZE_KB` (abaisse le
codec vers FP sous un seuil, sans toucher l'éligibilité).

Il n'y a **ni flag CLI, ni option de `VllmConfig`, ni build option** : la
recherche `rg 'QUICK_REDUCE|quick_reduce'` sur `vllm/` ne rend que `envs.py`,
`quick_all_reduce.py`, `cuda_communicator.py` et `_aiter_ops.py`. Le wheel servi
contient déjà les noyaux : **aucune reconstruction d'image n'est nécessaire**.

### 3.2 Effet sur la chaîne de dispatch

Avec les deux variables, la ligne de log du groupe TP deviendrait
`Using ['QUICK_REDUCE', 'CUSTOM', 'PYNCCL']` et, QR étant **premier** dans
`all_reduce()`, **tous** les all-reduce du groupe TP passeraient par lui (le
`CUSTOM` ne serait plus qu'un repli jamais pris, à ces tailles). C'est exactement
l'état que la campagne DeepSeek a mesuré en révision 51 de `vllm-deepseek41`.

### 3.3 Risques, par ordre de gravité

1. **Régression de latence mesurée**, +10,2 % (INT8) / +3,2 % (FP) à c=1 sur le
   pas de décodage, et perte supérieure au retrait complet du collectif custom.
2. **Perte de neutralité numérique** en INT8 (sortie greedy non reproductible) ;
   en FP, écart d'un ou deux ulps qui suffit à invalider un invariant
   « greedy identique entre deux runs » si c'est lui qui sert de garde.
3. **Point de bascule supplémentaire** : un seul collectif custom à valider
   devient deux, avec un prédicat de taille sensible à la config et un second
   jeu de buffers IPC à dimensionner.
4. **Aucun gain de marge** : ce modèle n'est pas limité par l'all-reduce
   (3,9 % du pas à c=1) ; le poste est déjà payé par CUSTOM.

### 3.4 Ce qui reste vrai de la mémoire de l'opérateur

« 10-15 % gagnés à petit batch par des collectifs custom » est exact — et c'est
**`CUSTOM` qui les encaisse** (A/B `--disable-custom-all-reduce` : +5,7 % à c=1,
+15,2 % à c=8 sur Qwen4). Les campagnes DeepSeek/Qwen3.8/Qwen3.6 ont bien gagné
sur ce poste, mais la mesure du 2026-12-07 puis celle-ci montrent que le second
collectif (`quick_all_reduce`) n'y est pour rien : il est plus lent, à toutes les
tailles testées, sur les deux modèles.

---

## 4. Pièces à conviction

| fichier | contenu |
|---|---|
| `tools/w4a8-quickreduce/evidence-qr-7/session.log` | le run complet dont les chiffres sont cités (identité, A/B IPC, 4 bras, aucun `rc≠0`) — et `evidence-qr-6/`, même protocole, pour la reproduction |
| `tools/w4a8-quickreduce/evidence-qr-{6,7}/qr-{A,B,C,D}-rank{0,1}.jsonl` | chaque mesure, écrite **au fil de l'eau** (état des objets, prédicats, coût eager et graphe, écarts numériques) |
| `tools/w4a8-quickreduce/qr_probe.py` | la sonde, points d'entrée de production uniquement |
| `tools/w4a8-quickreduce/hip_ipc_probe.py` | l'A/B `HSA_ENABLE_IPC_MODE_LEGACY` dans un seul pod |
| `tools/w4a8-quickreduce/make_session.py`, `sessions/w4a8-qr-7.toml` | la spec de session, rendue depuis ces fichiers — les deux sources embarquées ont été vérifiées identiques (AST) à celles du dépôt avant dépôt de la session |
| sur le node | `/srv/gpu-test-sessions/gpu-test-w4a8-qr-{6,7}/` — copie locale dans `evidence-qr-{6,7}/` ci-dessus |

Sessions de la campagne, dans l'ordre : `w4a8-qr-1` (digest d'image tronqué →
`InvalidImageName`), `w4a8-qr-2` (rendez-vous `torch.distributed` incomplet),
`w4a8-qr-3`/`4` (`HSA_ENABLE_IPC_MODE_LEGACY=1` → aucun collectif IPC ne
s'initialise), `w4a8-qr-5` (IPC réglé, faute mémoire GPU dans une capture de
graphe non encadrée par `CustomAllreduce.capture()` — cause inférée, la faute a
disparu en passant par le point d'entrée du moteur), `w4a8-qr-6` puis
`w4a8-qr-7` (les chiffres ci-dessus ; `qr-7` est le run dont la spec correspond
exactement aux sources commitées, `qr-6` la reproduction à 40 min d'écart).
Toutes sont archivées dans `tools/w4a8-quickreduce/queue/done/` et leurs logs
restent sur le node ; aucune n'a touché à la production.

Références citées, relues en lecture seule : `SERVING-PROFILE.md`
(`vllm-w4a8-profile`), `research/deepseek-v41-flash-int4-2026-12-02/quick-reduce-2026-12-07/RAPPORT.md`,
`aragorn/helmfile/values/vllm-deepseek41.yaml`, `aragorn/vllm-kserve/templates/qwen3-6-35b.yaml`,
`aragorn/kserve-configs/templates/vllm-gfx90a-pd-ipc.yaml`.

## Glossaire

- **QuickReduce (QR)** — collectif all-reduce ROCm de vLLM, noyau « two-shot » à
  codec optionnel (`FP`, `INT8`, `INT6`, `INT4`, `INT3`), activé par variables
  d'environnement.
- **CUSTOM** — collectif all-reduce custom de vLLM basé sur des buffers IPC et un
  noyau `cross_device_reduce_1stage` à deux rangs ; c'est le chemin servi.
- **PYNCCL / RCCL** — collectif de référence (NCCL pour ROCm), sans noyau custom.
- **TP** — tensor parallel ; **DP** — data parallel ; **EP** — expert parallel.
- **hipIpc** — `hipIpcGetMemHandle` / `hipIpcOpenMemHandle`, export et
  ouverture de mémoire GPU entre processus (le canal des collectifs custom).
- **W4A8** — poids int4, activations int8 ; **bf16** — brain float 16.
- **gfx90a / MI210** — architecture CDNA2 d'AMD et sa carte Instinct MI210 ;
  **NUMA** — nœud mémoire d'un serveur bi-processeur.
- **HSA** — Heterogeneous System Architecture, la couche d'exécution AMD.
- **Kueue / DRA** — file d'attente de workloads et allocation de périphériques
  du cluster ; **ISVC** — `InferenceService` de KServe.
- **rocprofv3** — profileur de traces de noyaux ROCm.
- **MoE** — mixture of experts.
- **ITL** — inter-token latency.
