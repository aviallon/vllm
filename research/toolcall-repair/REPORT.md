# Réparation des tool calls avec vLLM — état de l'art et ce qui manque chez nous

Périmètre : instance `vllm/qwen4-35b-a3b-w4a8` (image `justai149`, commit
`75ab820b7c`), fork `gfx90a` de vLLM `v0.31.1rc0`, modèle Qwen4-35B-A3B en W4A8.
Toutes les affirmations externes portent l'URL consultée pendant cette session
(2026-12-13) ; les affirmations sur notre arbre portent un chemin et une ligne.
Une affirmation non vérifiée est marquée **NON VÉRIFIÉ**.

## 1. Ce que vLLM offre déjà (et ce que notre instance utilise réellement)

### 1.1 Les interrupteurs du tool calling

- `--enable-auto-tool-choice` est **obligatoire** : « vLLM loads the parser named
  by `--tool-call-parser` only when `--enable-auto-tool-choice` is also set »,
  et sans parseur une requête à `tool_choice` nommé ou `required` renvoie
  HTTP 400. — <https://docs.vllm.ai/en/latest/features/tool_calling/>
- `tool_choice` accepte `auto`, `required` (depuis `vllm>=0.8.3`), `none`, et un
  nom de fonction. — même URL
- `parallel_tool_calls` : « Setting the `parallel_tool_calls` parameter to
  `false` ensures vLLM only returns zero or one tool call per request. Setting
  it to `true` (the default) allows returning more than one tool call per
  request. » — <https://docs.vllm.ai/en/stable/serving/online_serving/>
- Pour Qwen4 la doc donne exactement la ligne d'interrupteurs :
  « Qwen4 uses the Qwen3-Coder XML format. Pair it with `--reasoning-parser
  qwen4` » et « Flags: `--enable-auto-tool-choice --tool-call-parser qwen4
  --reasoning-parser qwen4` ». — <https://docs.vllm.ai/en/latest/features/tool_calling/>
- `--reasoning-parser` alimente un champ séparé ; le tableau des modèles liste
  « Qwen4-35B-A3B | `qwen4` | `json`, `regex` | ✅ tool calling ».
  — <https://docs.vllm.ai/en/latest/features/reasoning_outputs/>

**Chez nous** : la ligne de commande du pod contient
`--enable-auto-tool-choice --tool-call-parser qwen4` et **pas**
`--reasoning-parser`
(`kubectl -n vllm get pod qwen4-… -o json` → `VLLM_ADDITIONAL_ARGS`). Les
conséquences sont mesurées au §4.

### 1.2 Les paliers de contrainte (`--tool-strict-level`)

- Trois valeurs : `auto` (suit `tool_choice` et le champ `strict` de chaque
  outil), `function` (contraint l'enveloppe — balisage et nom de fonction —
  pour toute requête avec des outils), `parameter` (« additionally pin argument
  schemas for every tool, as if every tool had `strict: true` »).
  — <https://docs.vllm.ai/en/latest/features/tool_calling/>
- Table de la doc, colonne « Structural-tag activation » : pour
  `tool_choice="auto"`, le tag n'est activé que « When at least one tool sets
  `strict: true`, or `--tool-strict-level` is `function` or `parameter` ». — même URL
- La doc énonce le mode de défaillance exact qui nous concerne : « Most
  OpenAI-compatible clients and agent frameworks never set `strict` on their
  tools, so with `tool_choice="auto"` the model generates tool calls without any
  grammar and malformed markup can leak into the response. » — même URL
- Interrupteur global : `VLLM_ENFORCE_STRICT_TOOL_CALLING` (défaut `true`) ; à
  `false`, aucun tag structuré n'est attaché. — même URL

**Chez nous**, le mécanisme existe et se lit dans le code :
`vllm/tool_parsers/tool_strict_level.py:9` (`AUTO`, `FUNCTION`, `PARAMETER`),
`vllm/tool_parsers/abstract_tool_parser.py:65`
(`default_tool_strict_level = ToolStrictLevel.AUTO`),
`vllm/parser/abstract_parser.py:506` (`_apply_structural_tag`), et
`vllm/tool_parsers/structural_tag_registry.py:176` :

```python
if (tool_choice == "auto" and strict_level == ToolStrictLevel.AUTO
        and not _any_tool_strict(tools)):
    return None
```

`None` signifie **aucun tag structuré** : notre instance (niveau `auto`, outils
sans `strict`, `tool_choice="auto"`) ne contraint donc rien. C'est un fait de
notre arbre, cohérent avec la table de la doc ci-dessus, et il explique que
notre modèle puisse émettre tantôt `<tool_call><function=…>`, tantôt un
`<function=…>` nu (§4.3).

### 1.3 Le décodage contraint (`structured_outputs`)

- Paramètres acceptés côté requête : `choice`, `regex`, `json`, `grammar`,
  `structural_tag` (« Follow a JSON schema within a set of specified tags within
  the generated text ») ; backend `--structured-outputs-config.backend`,
  `auto` par défaut. — <https://docs.vllm.ai/en/latest/features/structured_outputs/>
- Limite documentée pour le raisonnement : « the fallback boundary detection
  activates constraints after the first reasoning-end prefix. A later
  speculative token that reopens thinking does not defer those constraints. This
  path does not support reopening an unconstrained thinking block after the
  boundary. » — même URL
- Limite documentée pour Qwen + raisonnement : avec `strict` sur les outils,
  vérifier que les bornes du grammaire sont des **tokens** et non du texte
  (`{"type":"token","token":"</think>"}`) : « A text EBNF literal with the same
  spelling can also accept a sequence of ordinary vocabulary tokens. A tool
  invocation can then remain in `reasoning` without producing `tool_calls`. »
  — même URL

**Chez nous** : `StructuredOutputsParams` porte bien `structural_tag`
(`vllm/sampling_params.py:118`) et `structural_tag_model = "qwen_3_coder"`
(`vllm/tool_parsers/qwen4_engine_tool_parser.py:8`), donc le chemin est câblé —
il n'est simplement pas activé au niveau `auto` (§1.2).

**Ce qui a disparu** : `guided_json`, `guided_regex`, `guided_choice`,
`guided_grammar`, `guided_decoding_backend` ne sont plus des champs. Notre arbre
les détecte pour **avertir** au lieu de les laisser passer silencieusement :
`vllm/entrypoints/serve/engine/protocol.py:22` (`_REMOVED_GUIDED_FIELDS`, renvoi
au ticket #53975). Une requête qui utilise encore `guided_json` obtient donc une
sortie **non contrainte**. C'est un piège de migration, pas une fonctionnalité.

### 1.4 Le raisonnement entrelacé avec les tool calls

- vLLM a une page dédiée : « Interleaved thinking allows models to reason
  between tool calls […] ». Modèles supportés : **`kimi_k2`
  (moonshotai/Kimi-K2-Thinking) et `minimax_m2` (MiniMaxAI/MiniMax-M2)**
  uniquement. Qwen3/Qwen4 n'y figurent pas.
  — <https://docs.vllm.ai/en/latest/features/interleaved_thinking/>
- Le parsing des appels se fait dans `content` : la doc de `--reasoning-parser`
  décrit `reasoning` et `content` comme deux champs distincts — pas de recherche
  d'appels dans `reasoning`. **NON VÉRIFIÉ** pour une phrase explicite ; le
  comportement est vérifié dans notre arbre (§4.2).

## 2. Réparation automatique d'un tool call déjà émis : ça n'existe pas

Recherche faite sur <https://docs.vllm.ai/en/latest/features/tool_calling/>,
<https://docs.vllm.ai/en/latest/features/structured_outputs/>,
<https://docs.vllm.ai/en/latest/features/reasoning_outputs/>,
<https://docs.vllm.ai/en/latest/features/interleaved_thinking/> : **aucune boucle
de reprise, aucun réessai, aucun réparateur JSON (`json_repair` ou équivalent),
aucun second parseur de repli**. Ce qui existe à la place :

- **La validation à la frontière, pas la réparation** : la doc énonce que « vLLM
  extracts tool calls from raw text, so arguments may occasionally be malformed
  or violate the function's parameter schema ». —
  <https://docs.vllm.ai/en/latest/features/tool_calling/>
- **La coercition** (upstream, PR #48922) : côté rejeu d'historique,
  `_postprocess_messages` re-parse les `arguments` d'un tool call assistant ; un
  JSON malformé est « coerced to `{}` and a warning is logged », avec deux
  déclencheurs documentés — génération coupée par `max_tokens` en pleine chaîne,
  et arrêt sur EOS avec la chaîne ouverte — et `finish_reason` rapporté
  `tool_calls` alors que la génération était tronquée.
  — <https://github.com/vllm-project/vllm/pull/48922>
- **Le largage silencieux** : pour le parseur `hf`, « a call cut off before its
  closer […] is parsed from the text generated so far; a call that does not parse
  is dropped. » — <https://docs.vllm.ai/en/latest/features/tool_calling/>

**Chez nous**, deux comportements de ce genre ont été mesurés sur l'image
déployée (§4.4) : arguments tronqués rendus `{}` en non-streaming contre JSON
incomplet en streaming pour la même génération.

## 3. Ce qui manque chez nous, avec le levier et son coût

| # | Manque | Levier (mécanisme officiel) | Coût / risque |
|---|---|---|---|
| R1 | `--reasoning-parser qwen4` absent : la chaîne de pensée et `` sont servis dans `content` | ajouter l'interrupteur (la doc le prescrit pour Qwen4) | aucun coût de génération ; les clients qui lisaient le CoT dans `content` doivent lire `reasoning_content` |
| R2 | Aucun tag structuré : balisage d'appel non contraint | `--tool-strict-level function` (enveloppe) puis `parameter` (schémas d'arguments) | compilation du FSM au premier appel (`several seconds of latency` documentés pour le tool calling nommé) ; exige des schémas au format strict (`additionalProperties: false`, tous les champs requis) |
| R3 | Les `arguments` d'un appel ne sont jamais validés contre le schéma quand le niveau reste `auto` | R2 | idem R2 |
| R4 | Appel tronqué (`finish_reason=length`) rendu `{}` en non-streaming | aucun mécanisme vLLM ; c'est un trou de comportement côté parseur (corrigé pour la perte de texte en §4.5, **non** corrigé pour `{}`) | changement de comportement visible côté client |
| R5 | Aucune réparation d'appel halluciné / mauvais nom d'outil | `--tool-strict-level function` borne le nom au tag ; au-delà, validation côté client | hors du périmètre du serveur |
| R6 | `guided_json` silencieusement ignoré | remplacer par `structured_outputs` (`json`/`structural_tag`) | une requête « contrainte » qui ne l'est pas |

Ce qui manque **en plus**, mais qui n'est pas un levier de configuration : un
parseur ne peut pas réparer après coup. La seule stratégie qui tient est
« empêcher à la génération » (R2/R5) puis « valider à la réception » (R6, côté
client : `json.loads` + schéma).

## 4. Mesures sur notre instance (image `justai149`, code identique au commit `75ab820b7c`)

Les captures brutes sont dans `evidence/` (JSON non-streaming et SSE complet).

### 4.1 Par défaut, `reasoning_content` est `null` et le CoT est dans `content`

Requête `a_reason_then_tool` (deux outils, `chat_template_kwargs.thinking=true`) :

```
content       : "Simple: two independent calls.</think>"
reasoning     : null
tool_calls    : [{"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"},
                 {"name": "get_time",    "arguments": "{\"city\": \"Tokyo\"}"}]
```

Le texte de raisonnement **et** le marqueur `` arrivent donc au client dans
`content`, puisque `--reasoning-parser` n'est pas activé. Sur une requête qui
demande une phrase de raisonnement, `content` contient tout le monologue
(mesuré, >1 000 caractères) avant le `` final.

### 4.2 Le parseur ne traite qu'**un** bloc de raisonnement par message

Mesuré sur le code déployé (identique à l'image, exécuté dans le pod) : après un
tool call, un second texte de raisonnement est classé en `content`, jamais en
`reasoning`. Un appel émis **à l'intérieur** du bloc `` referme le raisonnement
implicitement, et le texte qui suit l'appel est du contenu. C'est le seul
comportement cohérent avec le template Qwen4 (un seul emplacement de
raisonnement par message) — et c'est ce que les tests de la correction A
verrouillent.

### 4.3 Le balisage n'est pas contraint (niveau `auto`)

Pour le **même** prompt et le **même** modèle, la sortie brute capturée contient
tantôt `<tool_call><function=get_weather>…`, tantôt un `<function=get_weather>`
nu (sans `<tool_call>`). Le parseur `qwen4` ne reconnaît un appel que dans le
premier cas (`vllm/parser/qwen4.py:38` supprime la transition de repli
`(CONTENT, "FUNC_PREFIX")`). Quand le modèle omet le wrapper, l'appel n'est pas
extrait. Aucune grammaire ne l'en empêche aujourd'hui (R2).

### 4.4 Appel tronqué : `{}` en non-streaming, JSON incomplet en streaming

Génération coupée en pleine valeur de paramètre :

| chemin | `arguments` rendus |
|---|---|
| non-streaming | `{}` |
| streaming | `{"city": "Paris` |

`vllm/parser/qwen3.py:119` (`_qwen3_arg_converter`) passe `partial=False` sur la
sortie complète, et `_qwen3_parse_params` (`vllm/parser/qwen3.py:113`) n'accepte
que les paramètres **fermés** : la valeur émise est jetée, l'appel part avec
zéro argument. Un agent qui valide le schéma appelle alors l'outil sans
argument. C'est le trou R4.

### 4.5 Perte du texte après un tool call (corrigé)

Sans le correctif, pour la même sortie : le non-streaming **perd** le texte émis
après le dernier appel, le streaming le conserve. Avec le correctif, les deux
chemins rendent le même contenu. Détail et preuve : `research/toolcall-repair/`
et le commit associé (§5).

### 4.6 Déterminisme à `temperature=0` : une divergence observée, non reproduite

Un premier relevé de trois requêtes identiques (`temperature: 0.0`, `seed: 42`) a
donné **deux textes de raisonnement différents** pour des appels identiques ; un
second relevé, même charge, donne 3/3 identiques
(`evidence/service_determinism.txt`). La divergence n'est donc pas reproduite et
sa cause n'est pas établie : **NON VÉRIFIÉ**.

Conséquence de méthode, qui vaut dans les deux cas : ne pas comparer deux
réponses issues de deux requêtes distinctes (le texte généré peut différer), mais
deux *parcours de parsing* sur le **même** texte. C'est la méthode utilisée en
§4.4/§4.5.

## 5. Recommandation

1. **Ajouter `--reasoning-parser qwen4`** au déploiement (R1) : c'est la ligne
   que la doc prescrit pour ce modèle, et c'est ce qui sépare enfin le CoT du
   `content`. Prérequis : les clients lisent `reasoning_content`.
2. **Passer `--tool-strict-level function`**, puis `parameter` si les schémas
   d'outils sont au format strict (R2/R3/R5). C'est la seule mesure qui empêche
   un balisage malformé ou des arguments hors schéma *d'exister*, au lieu de les
   réparer après coup.
3. **Valider côté client** (`json.loads`, puis le schéma) tant que R4 n'est pas
   traité : un appel tronqué arrive aujourd'hui en `{}` (non-streaming) et rien
   côté serveur ne le signale autrement que `finish_reason`.
4. **Ne pas attendre une réparation automatique** : elle n'existe pas dans vLLM
   (aucune boucle de reprise dans la doc ni dans les tickets examinés), et les
   comportements existants sont la coercition (§2) ou le largage silencieux.

## Sources consultées

- <https://docs.vllm.ai/en/latest/features/tool_calling/>
- <https://docs.vllm.ai/en/latest/features/structured_outputs/>
- <https://docs.vllm.ai/en/latest/features/reasoning_outputs/>
- <https://docs.vllm.ai/en/latest/features/interleaved_thinking/>
- <https://docs.vllm.ai/en/stable/serving/online_serving/>
- <https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/> (rien sur les structured outputs ; **NON VÉRIFIÉ**)
- <https://github.com/vllm-project/vllm/pull/48922>
- <https://xgrammar.mlc.ai/docs/latest/structural_tag/structural_tag.html> (formats `token`, `triggered_tags`, style `qwen_xml`) — **NON VÉRIFIÉ** dans cette session : URL fournie par une recherche déléguée, non re-fetchée ici.

## 6. Défauts de l'arbre trouvés en chemin (non corrigés, hors périmètre)

1. **`tests/parser` n'est exécuté par aucune étape CI vivante.** Le seul
   `pytest ... parser` du fichier est dans un bloc commenté
   (`.buildkite/test_areas/misc.yaml:817`), et l'étape vivante qui *dépend* de
   `tests/parser` (`.buildkite/test_areas/misc.yaml:820`, « Multimodal +
   Config ») ne le lance pas. Le guide `tests/AGENTS.md` demande explicitement
   de vérifier ce point (« Make sure CI runs it »).
2. **Cette suite ne collecte même pas.** `tests/parser/engine/test_replay.py` et
   `test_delegating_replay.py` lèvent à l'import :
   `RuntimeError: Engine parsers in registered_adapters have no test builder in
   trace_builder._BUILDERS: ErgoParser (config.name='ergo'), Qwen4Parser
   (config.name='qwen4')`. Reproduit sur le code **non modifié** de l'image
   (`tests/parser/engine/test_replay.py:117`). Conséquence : les nouveaux tests
   du parseur `qwen4` ont été vérifiés hors CI, contre le code de l'image
   déployée tournant dans le pod (voir `evidence/README.md`).
3. **`tests/parser/test_abstract_parser.py::…::test_auto_with_lark_grammar`
   échoue à l'identique avant et après ce travail** (donc pré-existant :
   vraisemblablement une dérive de version xgrammar dans l'image).
