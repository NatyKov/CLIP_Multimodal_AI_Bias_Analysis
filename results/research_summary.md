# Research conclusions — CLIP Multimodal AI Bias Analysis

## Background and methodology

Extension of the ACI 2022 dog-perception study (DOI: 10.1145/3565995.3566022) using PetFinder data, CLIP, OpenCLIP and SigLIP; prompt sensitivity, representation geometry, grouped prediction, fusion, nested optimization, calibration and fairness auditing.

Dataset: 10,232 dogs and 37,580 images. Prediction cohort: 6,511 training dogs and 479 unseen-rescuer validation dogs.

## RQ1–RQ2: Semantic representations

Prompt- and model-specific correlation ranges and PC1 sensitivity are provided in the exported tables. Associations describe model scores; the original dataset and prompt bank differ, so this is not an exact replication.

## RQ3: Prediction

Optimized neural fusion achieved pooled OOF QWK 0.3840, versus 0.3290 for tabular CatBoost (absolute difference 0.0549; relative change 16.7%). Validation QWK was 0.4022.

Paired nominal 95% cluster bootstrap intervals:

- Neural - Late: 0.0255 [0.0049, 0.0459].

- Neural - Matched_equal: 0.0255 [0.0049, 0.0459].

- Neural - Tabular: 0.0549 [0.0303, 0.0808].

- Neural - Weighted: 0.0316 [0.0121, 0.0518].

## RQ4: Modality contribution

- oof, remove Image: QWK drop 0.0071 [-0.0106, 0.0245].

- oof, remove Semantic: QWK drop 0.0016 [-0.0088, 0.0118].

- oof, remove Tabular: QWK drop 0.0561 [0.0357, 0.0769].

- validation, remove Image: QWK drop 0.1246 [0.0602, 0.1896].

- validation, remove Semantic: QWK drop 0.0365 [-0.0024, 0.0780].

- validation, remove Tabular: QWK drop 0.0265 [-0.0338, 0.0865].

Ablation uses fixed hyperparameters; SHAP explains CatBoost raw scores. Gate summaries describe selected configurations, not causal feature importance.

## RQ5: Fairness

Neural OOF expected residual gap (black minus white): -0.0053 [-0.1319, 0.1215]. Adjusted regression tests with BH q < .05: 0 of 24.

Failure to reject a difference does not establish fairness or equivalence.

## Contributions

Cross-VLM and prompt sensitivity analysis; representation geometry; comparison of early, intermediate and late fusion; nested grouped optimization; paired uncertainty estimates; explainability and coat-color residual auditing.

## Limitations

Exploratory model selection, reused validation, no independent labeled test set, imbalanced adoption classes and coat-color subgroups, one dataset and limited seeds, observational associations, conditional bootstrap, nominal intervals outside the regression FDR family, fixed ablation hyperparameters, and possible shared variance in semantic scores.

## Future work

Independent labeled evaluation, multiple seeds, larger balanced subgroups, separately tuned ablations, and external validation before deployment.
