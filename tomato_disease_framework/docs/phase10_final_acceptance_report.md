# Phase 10 Final — Consolidated Acceptance Report

## 1. Executive summary and final verdict

**Final verdict: CONDITIONAL PASS.**

The recorded evidence supports the Phase 10 knowledge-base and recommendation-policy implementation, the software safety checks, compatibility of the existing Phase 3 checkpoint with the EfficientNet-B0 model, and a limited real-image Grad-CAM evaluation on a balanced sample of official test images.

This verdict is conditional because the project has not established independent scientific verification of its packaged sources, field generalization, validated severity or progression ground truth, disease-lesion masks, or lesion localization by Grad-CAM. A live Gemini API request was not performed. The software results and the recorded Colab image evaluation must not be interpreted as evidence for those unverified capabilities.

This document records the consolidated evidence from the project history. The tests and external evaluations described below are historical results; they were not rerun to create this report.

## 2. Project scope and pipeline

The project is a controlled PlantVillage software prototype for tomato-leaf classification and explanation. Its intended implemented flow is:

> Tomato leaf image → image quality assessment → EfficientNet-B0 prediction → Grad-CAM visualization → structured VLM explanation → application-owned recommendation policy → structured output

The classifier prediction is a model output, not a confirmed diagnosis. The VLM does not replace the classifier or own the recommendation decision. Management recommendations are withheld when the application policy finds that the available evidence or guidance is ineligible.

The project also includes a separate experimental EfficientNet-B0 with Dynamic Self-Attention classifier path. It is not the baseline model used for the recorded Phase 8 Grad-CAM and Phase 9 evaluation.

## 3. Phase 10A — Knowledge-base source audit

The Phase 10A audit reviewed nine candidate disease-information sources. Its audit totals were:

| Audit classification | Count |
|---|---:|
| Fully verified | 0 |
| Partially supported by retrieved content | 6 |
| Unverified | 3 |
| Contradicted | 0 |

These are classifications of the audit's claim-level review, **not production source-verification statuses**. All nine sources in the packaged knowledge base remain `unverified`; verification dates and methods are empty. The review was tool-assisted comparison of retrieved page content with selected claims, not independent scientific corroboration or completed human domain-expert verification.

Individual source limitations recorded in the source audit:

1. **TNAU bacterial spot:** Retrieved text supported the reviewed organism association, leaf and fruit symptoms, and spread claims. Taxonomy and cited references still require independent review.
2. **TNAU early blight:** The reviewed organism, symptom, and spread claims matched retrieved text. Complete-source review and independent verification remain pending.
3. **TNAU late blight:** The page was readable only after TLS certificate verification was disabled. The expired certificate prevents authenticated publisher and response-integrity verification; the source remains unverified.
4. **University of Minnesota Extension leaf mold:** HTTP 403 prevented access to page content. Its claims remain unchecked and the source remains unverified.
5. **TNAU Septoria leaf spot:** The reviewed organism, symptom, and spread claims matched retrieved text. Taxonomy and references remain unchecked.
6. **TNAU spider mites — `tnau_tomato_red_spider_mite`:** Retrieved text used genus-level *Tetranychus* wording. It did not establish the specific species or show that individual PlantVillage images represent two-spotted spider mites. The TLS hostname-validation issue also prevented authenticated publisher verification; the source remains unverified.
7. **UF/IFAS target spot — `uf_ifas_target_spot_tomato`:** Retrieved text supported the reviewed organism and symptoms, but the publication is Florida-focused and notes symptom overlap. It does not establish Tamil Nadu-specific prevalence or applicability.
8. **TNAU tomato leaf curl/TYLCV:** The page discussed symptoms and a vector but used TLCV terminology. It does not establish that the PlantVillage TYLCV class has that specific identity.
9. **Utah State University TMV/ToMV — `usu_tobacco_tomato_mosaic_virus`:** The page discusses both viruses together. Shared symptoms and transmission routes cannot be uniquely attributed to ToMV.

The Phase 10A audit preserved these source IDs: `tnau_tomato_red_spider_mite`, `uf_ifas_target_spot_tomato`, and `usu_tobacco_tomato_mosaic_virus`. Partial claim support does not mean a source is verified for production use, and no source was promoted to `verified`.

The packaged knowledge base has 10 class records, 9 candidate disease sources, 9 background claims, and 9 symptom claims. Its production source statuses remain unverified, and it has no management guidance. Consequently, the current packaged knowledge base withholds management recommendations.

The audit findings are documented in [`knowledge_base/source_audit.md`](../knowledge_base/source_audit.md); the packaged records are in [`knowledge_base/tomato_diseases.json`](../knowledge_base/tomato_diseases.json).

## 4. Phase 10B — VLM safety validation and lexical-guard limitations

The structured VLM is limited to observations, a summary, and claims. It cannot populate or override the application-owned structured recommendation field. Attempts to provide or replace that field are rejected by the structured-output validation path.

Lexical checks in [`vlm/schema.py`](../vlm/schema.py) examine free-text observations, summary, and claim fields for common explicit actionable instructions. The associated tests cover actionable-language rejection and safe limitation statements across those fields, while preserving definitive disease-confirmation checks. Relevant tests are in [`tests/test_vlm_explanation.py`](../tests/test_vlm_explanation.py).

Lexical checks are safeguards, **not a guarantee** against every indirect recommendation, paraphrase, or semantically equivalent instruction. They do not establish that every possible VLM response is free from advice.

## 5. Phase 10C — Recommendation-policy integration and regression tests

Recommendation eligibility and the final structured recommendation are application-owned. The policy flow is:

1. Obtain the classifier prediction.
2. Look up the predicted class exactly in the knowledge base; do not silently substitute another record.
3. Validate source references and source status.
4. Evaluate evidence sufficiency and contradictions.
5. Check whether management guidance is present and eligible.
6. Construct an eligible recommendation locally in the application, not from VLM output.
7. Validate the structured result and recommendation provenance.
8. Keep VLM output limited to observations, summary, and claims.
9. Reject VLM attempts to supply or override the recommendation field.

Unknown or unsupported classes, unverified sources, insufficient or contradictory evidence, invalid references, and missing or empty management guidance fail closed. With the currently packaged records, recommendations are withheld.

Regression tests in [`tests/test_knowledge_base.py`](../tests/test_knowledge_base.py) cover a verified source with empty management guidance being withheld and a missing management-guidance field failing closed. These tests use synthetic verified fixtures to exercise policy behavior; they do not verify the scientific validity of any packaged source. No production policy or packaged knowledge-base JSON was changed in Phase 10C.

## 6. Phase 10D — README and reproducibility corrections

The root [`README.md`](../README.md) was corrected to describe the actual project state and Phase 1–13 roadmap; distinguish implemented, experimental, audited, planned, and unestablished work; accurately describe the knowledge base and recommendation policy; and clarify VLM safety and lexical-guard limitations.

The README also documents the observed environments and limitations:

- **Local Windows / VS Code:** Python 3.13.7 and PyTorch 2.12.0+cpu were observed. CUDA was unavailable. The PlantVillage dataset was not available locally. The Phase 3 checkpoint was later confirmed present in the current Windows workspace at `results/phase3/efficientnet_b0_baseline/best_checkpoint.pt`, but it is excluded from Git.
- **Google Colab:** Python 3.13.18 and PyTorch 2.14.1+cpu were observed. CUDA was unavailable in the observed runtime. GPU execution was not verified in either environment, and the Colab runtime is not asserted to be the original training environment.

These are observed environments, not pinned or guaranteed reproducible environments. The dependency manifest mostly uses minimum-version ranges, which can resolve to different package versions. The `.gitignore` excludes checkpoint files (`*.pt`, `*.pth`, and `*.ckpt`), `data/raw/`, `data/processed/`, and untracked files under `results/`. A fresh clone therefore does not include the dataset or trained checkpoint; Phase 5 and Phase 8 reproduction may also require ignored result artifacts and dataset images. Exact public download locations and stable checksums have not been established.

The verified Colab dataset root documented in the README is:

```text
/content/drive/.shortcut-targets-by-id/1TqpwmwVmWbDv2rn_DsNCh1aVjB1QZwca/PlantVillage/plantvillage dataset/color
```

The Colab checkpoint location is:

```text
/content/drive/MyDrive/UROP_Plant_Disease/results/phase3/efficientnet_b0_baseline/best_checkpoint.pt
```

These are user-managed external artifacts, not repository-distributed data or checkpoint files. Output paths in Colab examples are user-selected locations. The README uses the `tomato-disease-framework` clone directory consistently and distinguishes Bash-only environment-variable syntax from its PowerShell equivalent. It also clarifies that the Streamlit dependency does not mean a Streamlit application exists.

The README correction commit is:

```text
7ce3242ea15bc277e70ec1779dbaa6d57898d67e
```

The supplied project history reports that this correction was pushed and synchronized to Colab; that remote synchronization was not independently checked while preparing this report.

## 7. Consolidated automated test results

The previously recorded full-suite command was:

```text
python -m pytest tests -q
```

Recorded result:

| Passed | Deselected | Failed | Skipped |
|---:|---:|---:|---:|
| 134 | 1 | 0 | 0 |

The deselected test is the credential-dependent Gemini integration smoke test excluded by the repository's pytest marker configuration. These are historical test results; the full suite was not rerun to create this report.

## 8. VLM and Gemini backend software tests

The recorded combined VLM and Gemini backend software-test result was **84 passed**. The offline backend tests exercise error handling such as missing credentials, malformed or refused responses, schema violations, safe errors, and bounded retries. The VLM tests exercise structured-output and lexical-safety behavior.

These software tests do not establish that a live Gemini API request succeeded. The 84-test result is historical and was not rerun to create this report.

## 9. Phase 3 checkpoint compatibility verification

The Phase 3 EfficientNet-B0 checkpoint was available in the Windows development workspace at:

```text
results/phase3/efficientnet_b0_baseline/best_checkpoint.pt
```

It is ignored by Git and is not included in GitHub or a fresh clone. The recorded local acceptance audit loaded the existing checkpoint's `model_state_dict` into the existing EfficientNet-B0 baseline on CPU. This verifies model/checkpoint compatibility in that local check; it does not retrain the classifier or verify predictions on the unavailable local PlantVillage images.

A separate recorded no-network composition check used synthetic input and a fake backend. It is software integration evidence only, not real-image validation or an external-backend check.

## 10. Real-image Grad-CAM verification

The recorded Colab run used the existing checkpoint, the official Phase 2 test split, existing test preprocessing, and real PlantVillage test images. Its recorded inputs and output directory were:

```text
Checkpoint:
/content/drive/MyDrive/UROP_Plant_Disease/results/phase3/efficientnet_b0_baseline/best_checkpoint.pt

Official test split:
/content/tomato-disease-framework/tomato_disease_framework/data/splits/test.csv

Output directory:
/content/drive/MyDrive/UROP_Plant_Disease/results/phase10_final/gradcam_evaluation
```

Recorded results:

- **Balanced sample:** 50 official test images, with 5 images per class across 10 classes.
- **Correct predictions:** 50 of 50.
- **Sample accuracy:** 1.0000 on this balanced 50-image sample only; this is not full-test-set accuracy.
- **Generated heatmaps:** 50 PNG visualizations.
- **Outputs:** a CSV with one row per image and a machine-readable JSON summary were generated.
- **Qualitative visual inspection:** five representative heatmaps were reported as visually inspected. This is qualitative review, not a localization metric or independent scientific validation.

The image evaluation, the automated software tests, the qualitative review, and live API testing are distinct evidence types. The sample accuracy must not be generalized to the full test split or to field performance. Heatmap overlays do not establish lesion segmentation, and the reported visual inspection does not prove disease-specific localization or scientific validity.

## 11. Gemini live API status

**NOT PERFORMED — live Gemini API integration not verified.**

The credential-dependent integration smoke test was deselected from the recorded full test suite. No live Gemini API request, billing event, or external image transmission is claimed. The software's offline backend error-handling tests do not change this status.

## 12. Knowledge-base and recommendation status

The packaged knowledge base contains:

- 10 class records.
- 9 candidate disease sources.
- 9 background claims and 9 symptom claims.
- 9 sources whose production verification status remains `unverified`.
- Empty verification dates and methods.
- Empty management guidance.

Because management guidance is empty and source verification is incomplete, the application-owned policy withholds recommendations. Partial claim support in the Phase 10A audit does not mean production verification. Synthetic fixtures in policy tests demonstrate policy mechanics only; they do not establish that the packaged sources or management recommendations are scientifically validated.

## 13. Scientific limitations and outstanding work

The project remains a controlled PlantVillage software prototype. The following are not established:

- Field performance or real-world farmer-field generalization.
- Validated severity targets or longitudinal progression ground truth.
- PlantVillage segmented images as validated disease-lesion masks.
- Grad-CAM as lesion segmentation or proof of disease-specific localization.
- Independent scientific verification of all packaged disease sources.
- Validated management recommendations.
- Live Gemini API integration.

**Not implemented:** Score-CAM, a working Streamlit application, and augmented reality (AR). The Streamlit dependency does not constitute an implemented application. The repository's U-Net model and segmentation trainer remain placeholders; their presence does not establish segmentation capability.

Outstanding evidence for stronger scientific or deployment claims includes independent source/domain-expert review, validated target labels for severity and progression, appropriate localization ground truth and evaluation, field data and field validation, and—if live service integration is claimed—a separately authorized and recorded Gemini API test. None of these should be inferred from the current software tests or balanced Grad-CAM sample.

## 14. Final acceptance decision and conditions

**CONDITIONAL PASS** is the final acceptance decision. The recorded evidence supports the software recommendation-policy behavior, offline VLM/backend checks, local Phase 3 checkpoint compatibility, and the limited Colab Grad-CAM evaluation described above.

The conditional status is based on the following boundaries:

1. The source audit is not independent scientific verification; all nine production sources remain unverified.
2. Recommendations remain withheld because management guidance is empty.
3. The 134-test suite and 84 VLM/backend-test results are historical software-test results, not scientific validation.
4. The 50-image Grad-CAM result is a balanced-sample result, not a full-test-set or field-performance result.
5. Five visually inspected heatmaps provide qualitative evidence only and do not establish lesion localization.
6. Gemini live API integration was **NOT PERFORMED**.
7. Severity/progression, validated lesion masks, and field generalization are not established; Score-CAM, Streamlit, and AR are not implemented.

Phase 10 may be closed at this conditional software-acceptance level. Any stronger claims about scientific validity, management efficacy, disease localization, field readiness, or live Gemini operation require their own evidence and must not be inferred from this report.
