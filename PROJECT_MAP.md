# PROJECT_MAP — AgentAutopsy (carte vivante, en français simple)

## 1. But du projet
Un agent IA fait une tâche en plusieurs étapes (appels d'outils, puis une réponse).
Parfois il échoue. AgentAutopsy lit l'historique de l'agent (la "trace") et dit :
a-t-il échoué ? à quelle étape ? avec quel type d'erreur ?

## 2. Dictionnaire des mots du projet
| Mot | Sens simple | Où dans le code |
|---|---|---|
| Trace | le "journal de bord" complet d'un run d'agent | `trace.py` → `Trace` |
| Step | une ligne du journal : un appel d'outil ou la réponse finale | `trace.py` → `Step` |
| Labels | la "feuille de correction" (vraie erreur, vraie étape). Interdite aux détecteurs | `trace.py` → `Labels` |
| Agent | un faux employé (support, research, analyst) avec ses outils | `agents/*.py` |
| Brain | le "cerveau" qui choisit l'action suivante : règles Python ou LLM (Groq) | `brains.py` |
| Injector | un saboteur qui casse l'agent exprès, à une étape connue | `inject.py` → `INJECTORS` |
| Failure type | le nom de l'erreur (loop, premature_answer, wrong_tool…) | `trace.py` → `FailureType` |
| Detector | une règle qui lit la trace et cherche une erreur | `detect.py` → `DETECTORS` |
| Diagnosis | le verdict d'un détecteur : échec ? type ? étape ? | `detect.py` → `Diagnosis` |
| Score | la note du détecteur (precision, recall, step accuracy) | `evaluate.py` → `score` |

## 3. Fichiers et rôle de chacun
| Fichier | Rôle exact |
|---|---|
| `src/agentautopsy/trace.py` | définit la forme d'une trace (Step, Labels, Trace) |
| `src/agentautopsy/agents/base.py` | classe commune des agents (Task, Action, outils) |
| `src/agentautopsy/agents/support.py` | agent 1 : client, commande, remboursement |
| `src/agentautopsy/agents/research.py` | agent 2 : cherche et lit des documents |
| `src/agentautopsy/agents/analyst.py` | agent 3 : requêtes sur des tables de données |
| `src/agentautopsy/brains.py` | les 2 cerveaux : `ScriptedBrain` et `LLMBrain` |
| `src/agentautopsy/llm.py` | petit client Groq avec retries (jamais de clé affichée) |
| `src/agentautopsy/inject.py` | les 6 saboteurs (un par type d'erreur) |
| `src/agentautopsy/runner.py` | fait tourner UN agent sur UNE tâche → une `Trace` |
| `src/agentautopsy/generate.py` | crée le dataset (`data/traces_v0.jsonl`, 600 traces) |
| `src/agentautopsy/detect.py` | les détecteurs à règles : `detect_loop`, `detect_premature_answer` |
| `src/agentautopsy/evaluate.py` | note les détecteurs ; SEUL fichier qui lit `labels` |
| `tests/test_dataset.py` | tests du dataset (traces propres = toujours réussies) |
| `tests/test_detect.py` | tests des détecteurs et du score |
| `tests/test_llm.py` | tests du client LLM avec de faux Groq (pas de réseau) |

## 4. Qui appelle qui (trajet de la donnée)
**A. Fabriquer les données**
1. `generate.main()` choisit un agent (`AGENTS`) et, parfois, un saboteur (`INJECTORS`).
2. `runner.run_episode()` boucle : `brain(agent, task, steps)` propose une action.
3. Si un saboteur existe, `injector.mutate()` casse l'action et écrit les `Labels`.
4. `runner.execute()` lance l'outil → un `Step`. À la fin → une `Trace`.
5. `generate` écrit toutes les traces dans `data/traces_v0.jsonl`.

**B. Diagnostiquer et noter**
1. `evaluate.load_traces()` lit le fichier `.jsonl` → liste de `Trace`.
2. Pour chaque trace, `detect.diagnose()` essaie les `DETECTORS` dans l'ordre
   (`detect_loop` puis `detect_premature_answer`). Le premier qui trouve gagne → `Diagnosis`.
3. `evaluate.score()` compare le `Diagnosis` aux `Labels` → precision, recall, step accuracy.
