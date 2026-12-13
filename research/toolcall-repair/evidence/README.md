# Evidence — parsing Qwen4 reasoning + tool calls

Tout a été capturé pendant cette session (2026-12-13) contre l'instance déployée
`vllm/qwen4-35b-a3b-w4a8` (image `justai149`, commit `75ab820b7c`), dont le
`site-packages/vllm` est **octet pour octet** identique à ce commit (empreintes
sha256 comparées fichier par fichier pour `parser/`, `tool_parsers/` et
`reasoning/`).

| fichier | ce qu'il prouve |
|---|---|
| `service_a_reason_then_tool.json` | réponse `/v1/chat/completions` (non-streaming) : `reasoning_content` absent, CoT **et** `` dans `content`, deux `tool_calls` corrects. §4.1 du rapport. |
| `service_a_reason_then_tool.sse.txt` | les octets SSE de la même requête, pour lire les deltas sans passer par un client. |
| `service_b_text_after_call.json` | même défaut sur une requête qui demande une phrase après l'appel. |
| `service_raw_model_text.json` | texte **brut** du modèle (`/v1/completions`, prompt rendu par le tokenizer du pod, ids passés tels quels) : montre que le modèle émet aussi bien `<tool_call><function=…>` qu'un `<function=…>` **nu**, donc qu'aucune grammaire ne contraint le balisage (§4.3). Contient le prompt rendu et le texte de chaque cas. |
| `service_determinism.txt` | trois requêtes identiques à `temperature=0, seed=42`, sorties identiques (le relevé opposé, non reproduit, est décrit en §4.6). |
| `parser_shapes_deployed_code.json` | les cinq formes (raisonnement → appel, texte après appel, appel dans le raisonnement, appels entrelacés, sans raisonnement) passées dans le **code déployé** exécuté dans le pod (`PYTHONPATH` = site-packages de l'image), chemins non-streaming et streaming. Montre la perte du texte après un appel en non-streaming, et `{}` pour un appel tronqué. |
| `parser_shapes_with_fix.json` | les mêmes formes avec les deux fichiers corrigés, non-streaming et streaming alignés. |

## Comment rejouer

Le pod porte l'image et `pytest`, le poste de travail non :

```
tools/repro-parser/run_parser_tests.sh            # tests du parseur, code de l'image
VLLM_SRC=patch tools/repro-parser/run_parser_tests.sh   # avec les correctifs
tools/repro-parser/in_pod_shapes.py                # les cinq formes -> JSON
tools/repro-parser/in_pod_raw.py                   # texte brut du modèle
tools/repro-parser/probe_shapes.py                 # non-streaming vs streaming sur le service
```

`run_parser_tests.sh` copie `tests/parser/engine` dans le pod et remplace
`parser_engine.py` / `abstract_parser.py` dans une **copie** de `vllm` sous
`/tmp` (jamais dans l'image) ; `VLLM_SRC=image` rejoue le code non corrigé.

## Preuve de bout en bout en attente de la file GPU

`tools/toolcall-repro/gpu-test/` porte une session Kueue (`gpu-test`, namespace
`microbench`, 2 GPU **pinnés numaNode=1** par un sélecteur CEL, la prod tenant
numa0) qui sert l'image `justai149` avec `--tool-call-parser qwen4
--reasoning-parser qwen4`, les deux fichiers corrigés superposés à
`site-packages`, et sonde les cinq formes. Elle a demandé deux tentatives : la première (`parser-proof-1`) est morte en
trois secondes, parce que le harnais indente le corps de session de 14 colonnes
et qu'un terminateur de heredoc indenté casse le script — le payload voyage
maintenant en **un seul tar.gz base64** dans une affectation shell, sans
heredoc. `ttl_seconds_after_finished` garde le journal d'un run qui échoue.

Déposer / relire :

```
cd tools/toolcall-repro/gpu-test
python3 make_session.py <nom>                 # spec dans specs/<nom>.toml
KUBECONFIG=~/.kube/aragorn-16443.yaml ./gpu-test-session.sh submit specs/<nom>.toml
KUBECONFIG=~/.kube/aragorn-16443.yaml ./gpu-test-session.sh logs <nom>
KUBECONFIG=~/.kube/aragorn-16443.yaml ./gpu-test-session.sh fetch <nom>
KUBECONFIG=~/.kube/aragorn-16443.yaml ./gpu-test-session.sh done <nom>
```

`--no-overlay` rejoue la même session avec le parseur **de l'image**, comme
témoin du défaut. La sonde écrit `/results/report.json` et compte comme
violation tout marqueur de contrôle dans `reasoning_content` ou `content`, et
tout `arguments` qui n'est pas du JSON.
