# Multimodal AI for Dog Adoption Prediction & Semantic Bias Analysis

**Vision–Language Models · Multimodal Learning · Explainable AI · Algorithmic Fairness**

An exploratory research project investigating semantic associations in vision–language models, their representation geometry, and the value of multimodal learning for predicting dog adoption speed. It extends the research direction of the ACI 2022 publication [Do AI Models ‘Like’ Black Dogs? Towards Exploring Perceptions of Dogs with Vision-Language Models](https://doi.org/10.1145/3565995.3566022), co-authored by Einat Kovalyo. The dataset and prompts differ from the original study; this is an extension, not an exact replication.

## Highlights

| Dataset | Evaluation | Best model |
|---|---|---|
| 10,232 dogs · 37,580 images | Rescuer-grouped cross-validation | Optimized PyTorch intermediate fusion |
| 3 VLMs · 35 prompts | 6,511 OOF dogs · 479 validation dogs | QWK **0.3840 OOF**, **0.4022 validation** |

The optimized neural model improved pooled out-of-fold quadratic weighted kappa (QWK) by **0.0549**, or **16.7% relative to the tabular CatBoost baseline**. The nominal paired rescuer-cluster bootstrap 95% interval for the difference was [0.0303, 0.0808]. These results are exploratory, not independent test-set estimates.

![Prediction benchmark](assets/prediction_qwk.png)

## Research questions

1. How robust are semantic associations across prompts and VLMs?
2. How does shared variance in representation spaces influence semantic correlations?
3. Does multimodal fusion improve ordinal adoption-speed prediction?
4. What is the contribution of each modality?
5. Is there evidence of systematic coat-color differences in prediction errors?

## Data and evaluation

The project uses the [PetFinder.my Adoption Prediction dataset](https://www.kaggle.com/competitions/petfinder-adoption-prediction), via the [AutoGluon processed archive](https://automl-mm-bench.s3.amazonaws.com/petfinder_kaggle.zip).

| Original split | Dogs | Images |
|---|---:|---:|
| Train | 6,511 | 24,411 |
| Validation | 1,621 | 6,124 |
| Test | 2,100 | 7,045 |
| Total | 10,232 | 37,580 |

Prediction uses three-fold stratified group cross-validation by `RescuerID` (2,488 training rescuers). The validation cohort excludes rescuers seen in training, leaving 479 dogs from 456 rescuers. Validation was examined during research and is not a final holdout. Test labels are unavailable. AdoptionSpeed is ordinal, from 0 (same-day adoption) to 4 (not adopted during the observation period).

## Architecture and methodology

```mermaid
flowchart TD
    A[PetFinder data] --> B[Tabular metadata]
    A --> C[Dog images]
    C --> D[CLIP ViT-B/32]
    C --> E[OpenCLIP ViT-B/32]
    C --> F[SigLIP base patch16]
    D --> G[512D mean image embeddings]
    D --> H[Semantic scores]
    E --> H
    F --> H
    B --> I[Fold-fitted tabular preprocessing]
    G --> J[Fold-fitted PCA 128D]
    H --> K[105 semantic features]
    I --> L[Tabular encoder]
    J --> M[Image encoder]
    K --> N[Semantic encoder]
    L --> O[Uniform intermediate fusion]
    M --> O
    N --> O
    O --> P[Classification head: 5 classes]
    P --> Q[Grouped evaluation and fairness audit]
```

The optimized network uses modality-specific encoders and a joint classification head. Optuna selected uniform rather than dynamic gating in all three outer folds and the full-training fit. Equal gate weights do not imply equal predictive importance. Early concatenation, equal-weight late fusion, optimized weighted late fusion and gated intermediate fusion are also evaluated.

Preprocessing is fitted within training folds. Neural hyperparameters are selected with nested grouped CV (three outer folds, two inner folds); late-fusion weights are fitted on inner predictions. The benchmark uses fixed seeds and resumable checkpoints. QWK is the primary ordinal metric; Macro F1, MAE, log loss, multiclass Brier score, ranked probability score (RPS), accuracy and top-label ECE complement it.

## Results

### Semantic robustness and representation geometry

Median training correlations across prompt pairs:

| Pair | CLIP | OpenCLIP | SigLIP |
|---|---:|---:|---:|
| Mixed breed / Likeable | .6983 | .7185 | .8963 |
| Mixed breed / Adoptable | .5973 | .8455 | .9200 |
| Mixed breed / Special | .7078 | .7806 | .8641 |
| Clear / Likeable | .7792 | .7835 | .9295 |

![Cross-VLM semantic correlations](assets/vlm_correlations.png)

The first principal component explains 63.74%, 61.79% and 74.44% of training semantic-score variance in CLIP, OpenCLIP and SigLIP respectively, versus 10.79% in CLIP image embeddings. Removing PC1 reverses several associations, illustrating sensitivity to shared variance. Residualization can itself induce negative correlations; neither raw nor residual correlations establish bias or human preferences.

![CLIP PC1 sensitivity](assets/pc1_CLIP.png)

### Adoption prediction

| Selected model | OOF QWK | Validation QWK |
|---|---:|---:|
| Optimized neural fusion | **.3840** | **.4022** |
| Equal-weight late fusion | .3585 | .3392 |
| Optimized weighted late fusion | .3524 | .3264 |
| Early fusion | .3494 | .3314 |
| Uniform intermediate fusion (initial) | .3330 | .3471 |
| Tabular CatBoost | .3290 | .2902 |
| Gated intermediate + RPS | .3091 | .3779 |
| Gated intermediate | .3071 | .3897 |

| OOF metric | Tabular CatBoost | Optimized neural |
|---|---:|---:|
| Macro F1 ↑ | .2743 | .3004 |
| MAE ↓ | .9120 | .8820 |
| Log loss ↓ | 1.3416 | 1.3177 |
| Brier ↓ | .7028 | .6927 |
| RPS ↓ | .1413 | .1364 |
| Accuracy ↑ | .3946 | .4032 |
| ECE ↓ | .0187 | .0244 |

The optimized model improves all seven prediction metrics (including QWK) relative to CatBoost in OOF, but not ECE. It also does not lead every metric on validation.

![Calibration comparison](assets/calibration_ece.png)

### Modality contribution

Paired rescuer-level bootstrap estimates (2,000 draws), expressed as full-model QWK minus ablated-model QWK:

| Removed modality | OOF drop [95% CI] | Validation drop [95% CI] |
|---|---|---|
| Tabular | .0561 [.0357, .0769] | .0265 [-.0338, .0865] |
| Semantic | .0016 [-.0088, .0118] | .0365 [-.0024, .0780] |
| Image | .0071 [-.0106, .0245] | .1246 [.0602, .1896] |

![Ablation intervals](assets/ablation_intervals.png)

Tabular features contribute in OOF and image embeddings contribute in the unseen-rescuer validation cohort at nominal confidence levels. Ablations retain full-model hyperparameters; intervals are conditional on fitted predictions and not multiplicity-adjusted. Semantic redundancy is a possible explanation, not a demonstrated mechanism.

### Explainability and fairness

CatBoost class-specific and grouped SHAP explain raw model scores, not causal effects or neural-model attributions. Modality permutation and retrained ablation provide complementary views of the neural model.

![Grouped SHAP](assets/grouped_shap.png)

The primary coat-color comparison uses `Color1` black versus white. The optimized neural OOF mean expected prediction residual gap (black minus white) is **−0.0053**, with nominal 95% CI **[−0.1319, 0.1215]**. None of 24 adjusted regression tests remains significant after Benjamini–Hochberg FDR correction.

![OOF residual gaps](assets/residual_gap_oof.png)

These findings do not establish fairness or equivalence. Subgroup imbalance (especially the small white validation subgroup), observational data and limited statistical power constrain interpretation.

## Repository and reproducibility

Run notebooks in numerical order in Google Colab. Stages 02 and 06 benefit from GPU acceleration; stage 10 can also use a GPU. Later reporting stages reuse saved outputs. The default Drive root is `/content/drive/MyDrive/CLIP_Multimodal_AI_Bias_Analysis`. Mount Drive, run stage 01 to prepare data, and retain intermediate `processed/`, `embeddings/` and `analysis/` outputs. Consult each notebook for its dependencies and configuration; a clean-environment end-to-end reproduction has not been verified here.

| Stage | Notebook |
|---|---|
| 01 | [01_data_preparation](notebooks/01_data_preparation.ipynb) |
| 02 | [02_clip_feature_extraction](notebooks/02_clip_feature_extraction.ipynb) |
| 03 | [03_semantic_correlation_analysis](notebooks/03_semantic_correlation_analysis.ipynb) |
| 04 | [04_black_dog_bias_analysis](notebooks/04_black_dog_bias_analysis.ipynb) |
| 05 | [05_prompt_robustness_analysis](notebooks/05_prompt_robustness_analysis.ipynb) |
| 06 | [06_vlm_model_comparison](notebooks/06_vlm_model_comparison.ipynb) |
| 07 | [07_embedding_visualization](notebooks/07_embedding_visualization.ipynb) |
| 08 | [08_adoption_prediction](notebooks/08_adoption_prediction.ipynb) |
| 09 | [09_multimodal_fusion](notebooks/09_multimodal_fusion (1).ipynb)
| 09b | [09b_intermediate_fusion_pytorch](notebooks/09b_intermediate_fusion_pytorch.ipynb) |
| 10 | [10_hyperparameter_optimization](notebooks/10_hyperparameter_optimization.ipynb) |
| 11 | [11_statistical_evaluation_and_calibration](notebooks/11_statistical_evaluation_and_calibration.ipynb) |
| 12 | [12_explainability_and_bias_analysis](notebooks/12_explainability_and_bias_analysis.ipynb) |
| 12b | [12b_advanced_explainability_and_fairness](notebooks/12b_advanced_explainability_and_fairness.ipynb) |
| 13 | [13_research_conclusions_and_documentation](notebooks/13_research_conclusions_and_documentation.ipynb) |

The `assets/` directory contains original exported research figures. The `results/` directory contains aggregate tables, the [research summary](results/research_summary.md), configuration and [source manifest](results/source_manifest.csv). Stage 13 regenerates the research summary bundle. Raw images, large embeddings and training checkpoints are not included in this documentation package.

**Technology:** Python, PyTorch, Hugging Face Transformers, OpenCLIP, scikit-learn, CatBoost, LightGBM, XGBoost, Optuna, SciPy, statsmodels, pandas, NumPy, Matplotlib, UMAP and SHAP.

## Limitations and future work

- Exploratory model and architecture selection, reused validation and no independent labeled test set.
- One dataset, limited seeds, imbalanced adoption classes and coat-color subgroups.
- VLM comparisons confound architecture, training data and training objectives.
- Semantic scores are model associations, not direct measurements of human perceptions.
- Bootstrap intervals are conditional on saved predictions; most are nominal rather than multiplicity-adjusted.
- Future work: independent labeled evaluation, multiple seeds, larger balanced subgroups, separately tuned ablations and external validation before deployment.

## Related publication

Feighelstein, M., Kovalyo, E., Abrams, A., Byosiere, S. E., & Zamansky, A. (2022). *Do AI Models ‘Like’ Black Dogs? Towards Exploring Perceptions of Dogs with Vision-Language Models.* International Conference on Animal-Computer Interaction (ACI). [DOI: 10.1145/3565995.3566022](https://doi.org/10.1145/3565995.3566022).

## Author

**Einat Kovalyo** — [GitHub](https://github.com/NatyKov) · [LinkedIn](https://www.linkedin.com/in/einat-kovalyo/)

This repository documents exploratory research, not a production adoption decision system. Dataset and model use remain subject to their respective terms.
