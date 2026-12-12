# IntelliRouter — Training and Experimental Record

**Baseline:** `projeshMondal/IntelliRouter05`, `main`, 61st commit `e6b5b1803e359599af6094b661ba886f5c7524f3` (5 Dec 2026). Architecture is in [ARCHITECTURE.md](ARCHITECTURE.md); current data status and next steps are in [DEVELOPMENT_STATE.md](DEVELOPMENT_STATE.md).

## 1. Dataset progression

Travel-only initial generation and repeat-2 data supported early MLP capacity tests. Combined travel+mortgage first cohort had 2,523 rows; expanded R2 has 3,028 rows. R3 has 4,171 prepared rows, 240 trials, 40 scenario groups. The held-out 20 scenarios are untouched by these offline training experiments. See R3 manifest for authoritative IDs and hashes. Distinguish original 2,523 combined cohort, expanded 3,028 R2 cohort, and new 4,171 R3 cohort in every results table.

## 2. Learning problem

Input: separate 384-dimensional trigger and history embeddings, and 9/10 graph features depending on experiment. Target is continuous signed judge gap (LLM minus SLM) in [-1,1]. No domain, scenario, trial, actual selected backend, judge score, actual output length, GSR, actual latency or cost should enter learned feature arrays. Domain and primary backend can be used for subgroup evaluation. Current model estimates gap, not a calibrated confidence probability or independent absolute quality values.

## 3. Architecture and capacity

Keras model with separate branch Dense/ReLU layers, fusion by concatenation, shared Dense/ReLU with dropout after first shared layer, one tanh output. AdamW optimizer, MSE loss, MAE/RMSE metrics. R2 reference configuration from Notebook 22: seed 42, dropout 0.2, learning rate 0.001, weight decay 0.0001, max epochs 100, patience 10, batch size 32, inner fraction 0.25. Reconfirm config equality with the referenced M4 run when adapting.

| Capacity | Trigger and history branch units (each) | Graph branch units | Shared units |
|---|---|---|---|
| Small | 16, 8 | 8, 8 | 16, 8 |
| Medium (reference) | 32, 16 | 16, 16 | 32, 16 |
| Large | 64, 32 | 16, 16 | 64, 32 |

`intellirouter/training/combined_cv_repeat2.py` defines these capacity presets. E2=G9/unweighted, E3=G10/unweighted, E4=G9/scenario-balanced, E5=G10/scenario-balanced. E2 medium is the existing stage-1 reference. Training code includes historical small/medium/large runs; do not label capacity differences as feature ablations. The full model is not selected simply because it has more inputs.

## 4. Leakage-safe training and evaluation

The manifest assigns domain-qualified scenario groups and exact-input hash leakage components to five fixed outer folds. All repetitions and primary modes for a scenario remain together. For each outer fold:

1. Hold out the designated outer validation scenarios entirely. Split only outer training groups into inner training and inner validation (`GroupShuffleSplit`, seed 42, 25% groups for inner validation).
2. Fit preprocessing on inner training only. Train MLP, monitor inner validation loss, stop after patience 10; choose epoch index of minimum validation loss. Inner curves diagnose overfitting, not outer OOF quality.
3. Reset seed/model; refit preprocessing on all outer training data. Reinitialize model and train for the selected number of epochs. Do not tune on outer validation labels.
4. Predict all outer validation rows once. Save model, preprocessor, best epoch, histories, indices, signatures and OOF prediction files. Fit ridge/mean baseline within outer training, not all samples.
5. Combine five outer predictions in canonical sample order, validate uniqueness and coverage. Report MAE, RMSE, R², Pearson/Spearman, signed bias, scenario-macro metrics, per-domain and fold metrics.

Graph inputs are scaled with StandardScaler fit on training partition only; constant columns masked to zero. G9 is G10 minus `recent_execution_errors_last_5`. F2/F6+ log1p structural counts before scaling. PCA (centered, unwhitened) fits trigger and history independently on training subset; do not fit once globally, and account for changed network parameter count. Scenario balanced weight per row = N/(number of scenarios × rows for that scenario), normalized to mean 1 in applicable training subset; weights not used as input. Use same validation metric definitions when comparing weighted models (weighted training loss vs unweighted baseline loss is not directly identical).

## 5. Stage 1: branch ablation (M1–M5)

| Model | Trigger | History | Graph | Interpretation |
|---|---|---|---|---|
| M1 | Yes | No | No | Prompt/trigger-only learned baseline |
| M2 | Yes | Yes | No | Adds branch-aware history |
| M3 | Yes | No | Yes | Tests graph without semantic history |
| M4 | Yes | Yes | Yes | Full three-branch predictor |
| M5 | No | No | Yes | Graph-only diagnostic |

Branch toggles use comparable architecture rather than arbitrary independent networks; input and parameter counts naturally differ. Ridge is regularized linear regression using enabled inputs, not a neural network; mean is fold training mean predictor. Preserve both references.

### Committed expanded R2 results (3,028 rows, G9)

| Model | MAE | RMSE | R² | Scenario macro MAE |
|---|---:|---:|---:|---:|
| Mean | 0.23179 | 0.29793 | -0.00418 | 0.21165 |
| Ridge M1 | 0.20827 | 0.27470 | 0.14627 | 0.19417 |
| Ridge M2 | 0.20902 | 0.27629 | 0.13638 | 0.19867 |
| Ridge M3 | 0.21400 | 0.28120 | 0.10540 | 0.19584 |
| Ridge M4 | 0.21491 | 0.28118 | 0.10557 | 0.20139 |
| Ridge M5 | 0.23886 | 0.31505 | -0.12292 | 0.20773 |
| MLP M1 | 0.20917 | 0.28333 | 0.09184 | 0.19195 |
| MLP M2 | **0.19615** | **0.27062** | **0.17143** | **0.18260** |
| MLP M3 | 0.20753 | 0.28831 | 0.05961 | 0.18618 |
| MLP M4 | 0.20719 | 0.28070 | 0.10860 | 0.19125 |
| MLP M5 | 0.21151 | 0.28482 | 0.08225 | 0.19278 |

Source: `results/training_figures/combined_mlp_gap_combined_medium_E2_g9_unweighted_ablation_stage1_seed42_expanded_v1/old_new_full_cohort_regression.csv` (`expanded_3028`). M2 best combined MAE/RMSE/R²/macro MAE among these MLPs. M4 beats mean but not M2. M5 nonlinear model is useful relative to mean/ridge M5, not proof graph enhances M2. Original 2,523-cohort MLP M4 MAE 0.20250, R² 0.16137; M2 MAE 0.20708; M5 0.20473. Changed cohort distribution makes direct full-cohort comparison insufficient to isolate data expansion benefit. Use `matched_original_2523_regression.csv` for matched R2 comparisons.

## 6. Stage 2: feature engineering (F0–F11)

All numbers below are the **same expanded R2 3,028 cohort**, not R3. F0 reuses E2 M4 (G9). F1 adds tenth graph feature; F2 adds log1p; F3–F5 reduce semantic dimensions independently using PCA, without log; F6 combines PCA64 and log; F7 adds scenario balancing. F8–F11 widen graph branch while retaining PCA64 + log.

| Variant | Semantic dims per branch | Graph / transform | Graph hidden units | Weighting | Params | MAE | R² |
|---|---:|---|---|---|---:|---:|---:|
| F0 | 384 | G9 raw | 16,16 | Unweighted | — | 0.20719 | 0.10860 |
| M2 reference | 384 | No graph | — | Unweighted | — | **0.19615** | **0.17143** |
| F1 | 384 | G10 raw | 16,16 | Unweighted | 28,257 | 0.20792 | 0.09613 |
| F2 | 384 | G10 log | 16,16 | Unweighted | 28,257 | **0.20342** | **0.14353** |
| F3 | 128 | G10 raw | 16,16 | Unweighted | 11,873 | 0.21994 | 0.00288 |
| F4 | 64 | G10 raw | 16,16 | Unweighted | 7,777 | 0.21614 | 0.03495 |
| F5 | 32 | G10 raw | 16,16 | Unweighted | 5,729 | 0.21401 | 0.04339 |
| F6 | 64 | G10 log | 16,16 | Unweighted | 7,777 | 0.20447 | 0.13364 |
| F7 | 64 | G10 log | 16,16 | Balanced | 7,777 | 0.20603 | 0.10618 |
| F8 | 64 | G10 log | 32,16 | Unweighted | 8,209 | 0.20483 | 0.13522 |
| F9 | 64 | G10 log | 32,16 | Balanced | 8,209 | 0.21622 | 0.06592 |
| F10 | 64 | G10 log | 32,32 | Unweighted | 9,249 | 0.20344 | 0.13826 |
| F11 | 64 | G10 log | 32,32 | Balanced | 9,249 | 0.20405 | 0.11939 |

Bold F2 is best by MAE/R² among F1–F11, M2 is the stronger external reference. Sources: `results/training_figures/stage2_features_medium_seed42_expanded_v1/{model_summary,architecture_summary}.csv`; Notebook 22 config and `feature_cv_repeat2.py`.

Deductions: adding tenth raw graph feature did not improve combined M4 MAE versus G9; log1p is modestly helpful. PCA alone reduces parameter count but worsens OOF error. F6 demonstrates that combined log + PCA can approach F2 with ~72.5% fewer parameters; no consistent gain from weighting or widening graph branch (F10 slightly better than F6 but close to F2). M2 still leads. These are descriptive comparisons under one fixed seed/cohort, not proof of statistical significance. The earlier user's conclusion: no meaningful benefit from widening graph branch. Do not interpret 64:64:10 as final fused width; F6/F7 actual fusion is 16+16+16=48, F10/F11 16+16+32=64. 64 each refers to PCA input dimensions; graph input 10.

## 7. Stage 3: graph dimensionality and cosine (Notebook 23)

G9 removes `recent_execution_errors_last_5`; G10 retains all ten structural columns. G11 adds signed cosine between original trigger and history vectors. Formula t·h/(||t|| ||h||); undefined for empty history or near-zero norms, encoded 0; history count disambiguates. Compute from original common embedding space before PCA, preserve signed [-1,1], StandardScaler fitted within training split. G11 M3/M5 implicitly receive history-derived semantic signal via cosine even when history branch is absent; not pure structural graph-only ablation.

| MLP | G9 MAE | G10 MAE | G11 MAE | G9 R² | G10 R² | G11 R² |
|---|---:|---:|---:|---:|---:|---:|
| M3 | 0.20753 | 0.20866 | 0.20092 | 0.05961 | 0.07295 | 0.13240 |
| M4 | 0.20719 | 0.20792 | 0.21669 | 0.10860 | 0.09613 | 0.04350 |
| M5 | 0.21151 | 0.20928 | 0.20707 | 0.08225 | 0.09790 | 0.10082 |

Source: `results/training/cosine_branch_ablation_medium_g10_g11_seed42_expanded_v1/model_summary.csv`. G9 better for M4 by row MAE/R², G10 better for graph-only M5, M3 mixed (G9 slightly better MAE, G10 better RMSE/R²). G10 M4 scenario macro MAE 0.18855 vs G9 0.19125, so not universal G9 dominance. G11 improves M3/M5 on some metrics but worsens M4; user explicitly decided not to proceed with G11. Keep G9 reference and evaluate G10 on R3. Do not claim the added error feature is universally useless: domain variation has changed.

## 8. Retrospective routing evaluation terminology

- OOF (out-of-fold) prediction = prediction on a row by a model not trained on that row's scenario group. OOF MAE is average absolute error over these predictions; no in-sample substitution.
- Mean baseline = outer-training mean target. Ridge = L2-regularized regression. M4 = full branches; not an additional routing policy.
- Predicted gap threshold: route SLM if predicted gap is within chosen tolerance; LLM otherwise. Actual gap is used only to assess retrospective selection. Tolerances used in experiments include 0 and 0.05. Inspect `route_stats` for actual critical-error and eligibility logic; do not assume every tolerance allows a critical error.
- Oracle tolerance = retrospective ideal reference using realized label/eligibility information; not deployable, not actual workflow success. Threshold sweeps fixing actual eligibility at 0.05 and changing predicted threshold are descriptive trade-offs, not independently validated calibration.
- Retrospective routing = choose between scores/telemetry already collected on observed paired input, not rerun full mixed workflow. Shadow response would change later state if selected; therefore cannot claim realized GSR/cost/latency improvement from this table.
- Report selected quality, positive quality loss vs LLM/reference, critical-error rates, SLM offload, measured per-inference cost/latency and coverage with explicit assumptions. For live evaluation use actual trajectory outcome, total time and cost. Measure local routing overhead separately.

## 9. Proposed R3 experiment design (not executed)

Keep prepared arrays raw, fixed folds and source hashes. Create `combined_cv_repeat3.py` / `ablation_cv_repeat3.py` or equivalent parameterized adapters rather than overwriting R2 contract. Suggested Notebook 26: R3 combined training + branch ablations, with exact reproducible run paths (e.g. `...repeat3...`). User should approve final naming/experiment scope if needed; these are proposed, not existing files.

Phase A: reproduce medium E2 M4 and M1–M5 with G9; repeat M3/M4/M5 for G10 on identical folds; mean and ridge controls. Avoid repeating M1/M2 for each graph dimension as they have no graph branch. Preserve R2 predictions for matched-cohort comparison. Report all 4,171 new OOF rows and original 3,028 matched rows; R3 extra rows in validation scenarios must remain held out for that fold. Also report 1,143 new-only rows as descriptive diagnostics. Use scenario-level macro, domain subgroups and paired scenario deltas; rows within a scenario are not independent. Larger N does not imply more scenario diversity.

Phase B only if needed: test F2 and F6 (or selected other configurations), then tune threshold with development-only data and select final model with quality/offload/critical-error trade-offs. Compare additional seeds or scenario bootstrap intervals if practical; no need to exhaust large grids when thesis timeline is constrained.

Phase C: final fit with all 40 training scenarios and justified fixed training settings; save model and fitted preprocessing, enforce feature ordering and input dimensions, run local inference parity tests. Integrate a pre-dispatch model selection policy. Run held-out scenarios only after decision policy and settings are frozen.

## 10. Result paths and reproducibility anchors

```text
results/training/
  mlp_gap_combined_medium_E2_g9_unweighted_full_seed42_expanded_v1/
  mlp_gap_combined_medium_E2_g9_unweighted_ablation_stage1_seed42_expanded_v1/
  mlp_gap_combined_medium_E2_g9_unweighted_ablation_stage1_seed42_expanded_v1_report/
  stage2_features_medium_seed42_expanded_v1/
  cosine_branch_ablation_medium_g10_g11_seed42_expanded_v1/
results/training_figures/
  combined_mlp_gap_combined_medium_E2_g9_unweighted_ablation_stage1_seed42_expanded_v1/
  stage2_features_medium_seed42_expanded_v1/
  cosine_branch_ablation_medium_g10_g11_seed42_expanded_v1/
training_data/macs/combined/prepared_v3_2_travel_mortgage_repeat3/
```

Check individual run manifests for complete software versions, model configuration, fitted preprocessing, artifact hashes and OOF identities before reusing an old prediction. Graph feature column names/order and metadata alignment are canonical in preparation manifest; use exact names not positional assumptions. Do not cite the R2 performance table as an R3 training result. This document summarizes selected committed CSVs and source, not fresh training execution or an exhaustive reproduction of all routing metrics.
