# IntelliRouter — thesis submission snapshot

SLM–LLM collaborative agent systems for cost and latency optimisation.

This independent repository is a curated snapshot of the submitted research, not a fork or a copy of the development history. Source revision: `753a558b50d27c3b910dba470ff0d901f3165002`. All stored results are historical observations. **Do not rerun the experiment notebooks to verify the thesis.** Notebook outputs are preserved; a first-cell execution guard is added, and hardcoded AWS endpoint assignments are replaced with environment-configurable defaults. Frozen Python code, data, model bundles and analytical results are preserved byte-for-byte (subject to exact manifest hash verification).

## Start here (no GPU or API credentials required)

1. Read `notebooks/38_final_consolidated_analysis.ipynb` in GitHub or VS Code without executing it.
2. Review `results/stage38_final_consolidated_analysis/balanced_v1_r1_r3/primary_policy_summary.csv` and `figures/`.
3. Run `python verify_submission.py` to check preserved file hashes and record counts. This only reads files and uses Python's standard library.

## Repository guide

| Purpose | Location |
|---|---|
| Benchmark scenario data / prompts | `maseval_data/`, `prompt_templates/`; upstream references in `UPSTREAMS.json` |
| Core routing and training | `intellirouter/`, `baselines/`, `routing/` |
| Data capture | Notebooks 14, 17, 24, 25; preparation scripts at repository root |
| Prepared data | `training_data/macs/combined/prepared_v3_2_travel_mortgage_repeat3/` (4,171 rows, 40 development scenarios, 240 trials); earlier prepared bundles and hash-linked inputs |
| Training and ablations | Notebooks 26–32; corresponding `results/training/` and `results/training_figures/` |
| Frozen model bundles | Notebook 34; `results/training/stage34_final_freeze_regret_repeat3_v2/` |
| Deployment and integration | Notebooks 33, 35, 36a |
| End-to-end evaluation | Notebooks 37, 37d, 37c; accepted markers, compact routing traces and evaluation metrics |
| Final figures/tables | Notebook 38; `results/stage38_final_consolidated_analysis/balanced_v1_r1_r3/`; `results/thesis_figures/` |

## Experimental protocol and result interpretation

Primary cohort: 20 held-out scenarios across Travel and Mortgage, 10 policies, three repetitions (600 slots; 587 scored, 13 confirmed output-limit cases). Fixed baseline R1 is historical; R2/R3 are contemporaneous. All primary runs used a 1,024-token output cap. Eight supplementary R2/R3 recoveries used a 2,048-token cap and are kept separate (the recovery-adjusted analysis has 595 scored slots). Output-limit cases receive zero completion-adjusted quality, with raw quality left null. API cost is agent cloud API cost only, not GPU or evaluator/simulator cost. The 20 scenarios were used to compare/select variants; results are exploratory, not independent post-selection confirmation. See the analysis manifest for full limitations.

F19 (graph-only regression, 1,537 parameters) is the efficiency-focused variant. C26 (trigger + history + graph classification, 7,777 parameters) is the quality-focused variant. Exact model metadata and thresholds are in `model_specifications.csv` and the frozen report.

## Optional future execution — not needed to assess the thesis

Use a disposable clone and a separate output directory/campaign; do not overwrite preserved experiments. Python 3.12, the original dependency environment, an OpenAI-compatible Ollama SLM endpoint, OpenAI and Google API access are required for full live experiments. The two third-party repositories are pinned submodules. Run `git submodule update --init` (or `python setup_upstreams.py` to also verify their commit IDs); they are not copied from a potentially dirty workstation. `requirements-recorded.txt` records the known direct dependency versions but is not a complete environment lock. If the original `uv.lock`/project environment is available, use that instead after checking private paths and credentials. Install MASEval in editable mode from its pinned checkout and required extras according to its own README/pyproject (e.g. `uv pip install -e ./MASEval`). For optional future execution, `python prepare_pinned_macs_data.py` restructures pinned MACS data locally, checks archived Travel inputs against it, and copies archived evaluator templates. This avoids the upstream loader's default download from a moving main branch. Exact identity of all originally downloaded Mortgage files has not been independently established. This setup is not required to review or validate archived results. Model weights for external LLM/SLM/embedding backends are not redistributed. Use environment variables `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `AWS_SLM_URL` and a secured endpoint (prefer SSH tunnelling). The notebook execution guard requires explicit `INTELLIROUTER_ALLOW_EXECUTION=1`; do not enable it in the submission snapshot itself. Some archived notebooks reference historical development assets omitted from this curated release; they are evidence, not a promise of exact replay. New runs may produce different results.

## Provenance, licences and privacy

`SUBMISSION_INVENTORY.csv` records each selected file's hash, selection reason, and any notebook-only transformation. Accepted evaluation artifacts are retained with their original acceptance markers; nonaccepted attempts are represented only by summary records. The original IntelliRouter development `tests/` directory is excluded; the offline submission verifier is retained. Temporary caches, patch backups, full diagnostic trace archives and obsolete model checkpoints are excluded. Preparation provenance is retained through the original source hash references. The source repo remains private.

MACS and MASEval attribution and license links are in `THIRD_PARTY_NOTICES.md`. MACS data is CC BY 4.0; preserve attribution and identify changes. Upstream projects are credited and pinned in `UPSTREAMS.json` and `.gitmodules`; they are retrieved as submodules rather than republished as embedded repositories. Review the dataset redistribution permissions and any institutional restrictions before making this repository public. The local data and logs may include synthetic user details; review them before distribution. No new open-source licence is assigned to the author's own code without the author's approval.
