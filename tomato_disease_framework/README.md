# Explainable Vision-Language and Augmented Reality Framework for Early Plant Disease Detection

This repository contains an experimental tomato-leaf classification and explanation pipeline evaluated on the controlled PlantVillage dataset. Implemented work includes Phase 3 EfficientNet-B0 classifiers, Phase 8 Grad-CAM, Phase 9 structured vision-language explanations, and Phase 10 knowledge-base retrieval with an application-owned, fail-closed recommendation policy. The project also includes dataset/split documentation and feasibility audits. These results do not establish field performance or real-world generalization.

## Scope

- Level 1 only
- Controlled PlantVillage tomato subset
- No implemented augmented-reality (AR) experience or field deployment
- Disease severity, temporal progression, and disease-lesion ground truth are not established
- Dataset checks, software tests, and source audits document evidence and limitations; they do not establish scientific validity

## Project structure

- `data/`: dataset storage, processed data, split files, and dataset reports
- `models/`: classifier model definitions; the U-Net file is a placeholder
- `preprocessing/`: transforms, image quality checks, and preprocessing utilities
- `training/`: classifier training scripts; the segmentation trainer is a placeholder
- `evaluation/`: metrics and evaluation logic
- `explainability/`: Grad-CAM implementation; Score-CAM is not implemented
- `vlm/`: VLM explanation templates and prompts
- `knowledge_base/`: disease records, source audit, and fail-closed retrieval policy
- `app/`: Streamlit research interface and local inference integration
- `results/`: experiment outputs and reports; many run artifacts and checkpoints are ignored by Git
- `configs/`: configuration files
- `scripts/`: operational scripts
- `tests/`: validation tests

## Phase roadmap (Phases 1–13)

Status below describes the current implementation and evidence; it does not
establish scientific validation or field readiness.

1. **Dataset inspection — completed:** PlantVillage tomato data were audited
   and documented. The dataset itself is externally hosted, not included in
   the repository.
2. **Splits and preprocessing — completed:** official train, validation, and
   test CSV splits and the corresponding preprocessing pipeline are available.
3. **EfficientNet-B0 baseline — implemented:** the 10-class baseline and
   trained checkpoint are used by the downstream evaluation pipeline. The
   checkpoint is a Git-ignored external artifact.
4. **Dynamic Self-Attention classifier — experimental:** a separate
   EfficientNet-B0 attention model and training/evaluation code are present.
   Its results do not establish field generalization.
5. **Model evaluation and comparison — implemented tooling:** evaluation and
   comparison code is available; saved experiment results may be Git-ignored
   and need to be supplied separately.
6. **Segmentation feasibility — audited:** verified disease-lesion masks have
   not been established. The U-Net model and segmentation trainer are
   placeholders; lesion-segmentation training is not justified.
7. **Severity and progression feasibility — audited:** validated severity
   targets and longitudinal progression ground truth have not been established.
8. **Grad-CAM — implemented:** class-conditioned attribution is available.
   It is not lesion segmentation; Score-CAM is not implemented.
9. **Structured VLM explanation — implemented, experimental:** schema
   validation and the Gemini backend are available. Explanations require
   human review; the live API requires credentials and external service access.
10. **Knowledge base and recommendation policy — implemented, fail-closed:**
    all 9 packaged disease sources remain unverified and management guidance
    is empty, so recommendations are withheld.
11. **Streamlit application — implemented:** the app provides Home, Analyze
    Leaf, Disease Library, About, and Research Dashboard sections. Analyze
    Leaf runs the local classifier and Grad-CAM only when explicitly requested
    and requires the Phase 3 checkpoint.
12. **Research dashboard and evaluation — implemented:** the Streamlit
    dashboard presents validated dataset, full-test Phase 3 baseline,
    sample-only Phase 8 Grad-CAM, and Phase 10A knowledge-source audit
    artifacts when those reports are available. It is read-only and does not
    load the image dataset or model. The evaluation remains limited to
    controlled PlantVillage data; the Grad-CAM sample is not a full-test
    evaluation.
13. **Documentation and project report — ongoing:** current documentation
    records implemented work, audit outcomes, and limitations.

AR is not implemented. PlantVillage results do not establish farmer-field
performance, severity assessment, longitudinal progression, or
real-world generalization.

## Run the Streamlit application

From the repository root, install the project dependencies if needed and
start the local application:

```powershell
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Streamlit opens the site at `http://localhost:8501`. The Home page can be
viewed without the model checkpoint. Analyze Leaf loads the local model only
when analysis is requested and requires
`results/phase3/efficientnet_b0_baseline/best_checkpoint.pt`; that checkpoint
is not included in a fresh clone. This command runs the application locally;
it does not publish it to the internet.

### Deploy on Streamlit Community Cloud

Create a Community Cloud app for this repository using branch `main` and
`app/streamlit_app.py` as the entry point. The dashboard and other pages work
without the model checkpoint. The Analyze Leaf page reports a setup message
and does not run inference when the checkpoint is unavailable.

The trained checkpoint is Git-ignored and must not be added to the public
repository. For Community Cloud, host it in a private HTTPS artifact store.
In the deployed app's **Settings → Secrets**, configure:

```toml
TDF_CHECKPOINT_URL = "https://your-private-artifact-host/path/to/best_checkpoint.pt"
TDF_CHECKPOINT_SHA256 = "64-character-sha256-digest"
TDF_CHECKPOINT_TOKEN = "optional-bearer-token"
```

`TDF_CHECKPOINT_URL` and `TDF_CHECKPOINT_SHA256` are required for an external
artifact; the token is optional for stores that use a signed URL. The app
rejects non-HTTPS URLs and redirects to HTTP, verifies the downloaded file
against the configured digest, and caches it only in the runtime's temporary
directory. The configured URL, digest, and token are read from Streamlit
secrets or environment variables and must not be committed. Calculate the
digest locally without printing or uploading the checkpoint:

```powershell
Get-FileHash "results\phase3\efficientnet_b0_baseline\best_checkpoint.pt" -Algorithm SHA256
```

For a runtime where the checkpoint is already provisioned as a file, set
`TDF_CHECKPOINT_PATH` to its absolute path (or a path relative to the project
root). No Gemini API key or external VLM service is required by the deployed
application.

## Environment

Python and PyTorch are used, with a configurable device selection:

- `cuda` if available
- otherwise `cpu`

### Observed environments and reproducibility

The following are observed environments, not pinned or guaranteed
reproducible environments:

- **Local Windows / VS Code:** Python 3.13.7 and PyTorch 2.12.0+cpu. CUDA was
  unavailable. The PlantVillage dataset is not available locally. The Phase 3
  checkpoint is present in the current workspace at
  `results/phase3/efficientnet_b0_baseline/best_checkpoint.pt`, but `.gitignore`
  excludes it from Git.
- **Google Colab:** Python 3.13.18 and PyTorch 2.14.1+cpu. CUDA was
  unavailable in the observed runtime. The dataset and Phase 3 checkpoint
  paths listed below were confirmed accessible there.

GPU execution was not verified in either observed environment. The Colab
environment is not asserted to be the original training environment.
`requirements.txt` mostly specifies minimum package versions, so installing
it at different times can resolve to different versions; the observed package
versions above are not dependency pins.

### External data, checkpoints, and experiment outputs

The dataset and trained checkpoint are user-managed artifacts and are not
included in a fresh clone. In the observed Colab setup, the PlantVillage
dataset root was:

```text
/content/drive/.shortcut-targets-by-id/1TqpwmwVmWbDv2rn_DsNCh1aVjB1QZwca/PlantVillage/plantvillage dataset/color
```

The Phase 3 EfficientNet-B0 checkpoint was confirmed accessible at:

```text
/content/drive/MyDrive/UROP_Plant_Disease/results/phase3/efficientnet_b0_baseline/best_checkpoint.pt
```

These are Drive locations, not public download links. `.gitignore` excludes
checkpoint files (`*.pt`, `*.pth`, and `*.ckpt`), `data/raw/`,
`data/processed/`, and untracked files under `results/`; explicitly tracked
reports may still be present. Consequently, a fresh clone does not contain
the dataset or trained checkpoint. Phase 5 and Phase 8
reproduction may also require additional ignored result artifacts and dataset
images. Their exact external locations and stable checksums have not been
established, so full reproduction from the repository alone is not claimed.
The output folders in the Colab examples below are placeholders; replace
`YOUR_OUTPUT_FOLDER` with a folder you choose in your mounted Drive.

## Phase 8: Grad-CAM demonstration

Run the demonstration from the repository root so Python resolves the project
packages as modules:

```bash
python -m evaluation.visualize_gradcam \
  --dataset-root "/path/to/PlantVillage/tomato" \
  --checkpoint "results/phase3/efficientnet_b0_baseline/best_checkpoint.pt" \
  --output "results/phase8/gradcam_example.png"
```

The dataset root must be the parent directory referenced by paths in
`data/splits/test.csv`. The script uses that official test split and the
Phase 3 resize, tensor conversion, and ImageNet normalization; it does not
create a new split or train a model. The checkpoint is not expected to be
versioned with the repository. Paths can be supplied explicitly as above, or
the dataset root can be provided through the configured `TDF_DATASET_ROOT`
environment variable. The output path can point to a mounted Google Drive.

In Colab, mount Drive and run the module from the cloned repository root. Use
the default repository directory name consistently. On a first-time checkout:

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content
!git clone https://github.com/parnikaaa06/tomato-disease-framework.git
%cd /content/tomato-disease-framework
```

For an existing checkout, pull updates and return to that same directory:

```python
%cd /content/tomato-disease-framework
!git pull
```

```bash
!python -m evaluation.visualize_gradcam \
  --dataset-root "/content/drive/.shortcut-targets-by-id/1TqpwmwVmWbDv2rn_DsNCh1aVjB1QZwca/PlantVillage/plantvillage dataset/color" \
  --checkpoint "/content/drive/MyDrive/UROP_Plant_Disease/results/phase3/efficientnet_b0_baseline/best_checkpoint.pt" \
  --output "/content/drive/MyDrive/YOUR_OUTPUT_FOLDER/phase8/gradcam_example.png"
```

Grad-CAM visualizes model sensitivity for the selected class; its heatmap is
not a lesion segmentation mask or evidence of disease localization.

### Balanced-sample evaluation

To create Grad-CAM visualizations and per-image evaluation metadata for the
official Phase 2 test split, run from the repository root:

```bash
python -m evaluation.evaluate_gradcam \
  --dataset-root "/path/to/PlantVillage/tomato" \
  --checkpoint "results/phase3/efficientnet_b0_baseline/best_checkpoint.pt" \
  --output-dir "results/phase8/gradcam_evaluation"
```

`--config` defaults to `configs/phase3_baseline.yaml`; `--dataset-root`
defaults to the configured environment variable (`TDF_DATASET_ROOT`);
`--output-dir` defaults to `results/phase8/gradcam_evaluation`; and
`--samples-per-class` defaults to 5. The `--checkpoint` argument is required
because the Phase 3 checkpoint may be stored outside GitHub. The deterministic
sample uses the Phase 3 configured seed unless the sampling helper is called
directly with another seed. The command requires the official test CSV to
contain exactly 2,725 rows and all 10 configured classes; it never samples
from training or validation data.

The output directory contains one original/heatmap/overlay PNG per selected
image, `gradcam_evaluation.csv` with the image paths, true/predicted classes,
correctness, and visualization path, and `gradcam_evaluation_summary.json`
with the balanced sample counts, correct predictions, accuracy, and input
artifact paths. Reported accuracy applies only to this balanced sample, not
the complete test set. Grad-CAM heatmaps do not validate lesion segmentation.

## Phase 9: structured Gemini vision explanations

The provider-neutral orchestrator can be explicitly given a Gemini backend.
The Phase 3 classifier remains the source of the predicted class and
uncalibrated softmax score; the VLM is prompted for visual observations and
evidence-linked explanation claims. It cannot populate or override the
separate structured recommendation field; that decision belongs to the
application-owned Phase 10 policy, which remains fail-closed. Free-text fields
also undergo lexical checks for recommendation-like language. These checks are
safeguards, not semantic guarantees, and may not catch every indirect
recommendation. With the current knowledge base, the application withholds
management recommendations. Human review remains necessary: schema-valid model
output is not proof that a natural-language claim is factually correct.

### Install and configure

Install the project dependencies, including Google's official `google-genai`
SDK (`>=2.12.1,<3.0.0`):

```bash
python -m pip install -r requirements.txt
```

Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
Keep it out of source files, notebooks, YAML, Git, and logs. The backend reads
`GEMINI_API_KEY` and uses `GEMINI_MODEL` when set; the default model identifier
is `gemini-3.6-flash` (availability can change). For a local PowerShell
session, set values without writing them to the repository:

```powershell
$secureKey = Read-Host "Gemini API key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
Remove-Variable secureKey
$env:GEMINI_MODEL = "gemini-3.6-flash"
```

In Colab, save the key under **Secrets** (for example, `GEMINI_API_KEY`) and
load it into the runtime environment without printing it:

```python
import os
from google.colab import userdata

os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
os.environ["GEMINI_MODEL"] = "gemini-3.6-flash"
```

### Offline tests and opt-in API smoke test

The default test run is offline and excludes the separately marked real-API
smoke test:

```bash
python -m pytest -v
```

To deliberately send one request with synthetic images and verify the live
Gemini structured-output configuration, set the key and opt-in flag, then run
the following **Bash** command (the environment-variable assignment is
Bash-specific, not PowerShell):

```bash
RUN_GEMINI_INTEGRATION=1 python -m pytest -o addopts= \
  -m gemini_integration -q tests/test_gemini_integration.py
```

In PowerShell, use:

```powershell
$env:RUN_GEMINI_INTEGRATION = "1"
python -m pytest -o "addopts=" -m gemini_integration -q tests/test_gemini_integration.py
```

In Colab, after loading the key from Secrets as above:

```python
os.environ["RUN_GEMINI_INTEGRATION"] = "1"
```

```bash
!python -m pytest -o addopts= -m gemini_integration -q tests/test_gemini_integration.py
```

This smoke test consumes Gemini quota and may incur charges. The configured
backend uses a 20-second Google SDK HTTP timeout by default, overridable with
`GEMINI_TIMEOUT_MS` (1–60,000 milliseconds). The SDK's own
retry count is set to one attempt (no SDK-level retry); the application makes
at most two attempts by default, with one 0.5-second backoff. Thus the default
configured timeout budget is about 40.5 seconds across two attempts, plus
connection and processing overhead. `GeminiBackend(max_attempts=3)` can
explicitly permit three application attempts (about 61.5 seconds at the
default timeout). These are approximate budgets, not hard wall-clock
deadlines: the SDK timeout applies to HTTP operations and upstream behavior
can add latency. Only transient network/timeouts and HTTP 408, 425, 429, 500,
502, 503, and 504 are retried. Authentication, permission, malformed-request,
and response-schema errors are not retried. Quotas, pricing,
supported model identifiers, and availability depend on the Google account
and can change; check current Google AI Studio/API terms and billing before
use.

### One-image Phase 9 experiment

Run a single real image listed in the official Phase 2 test CSV through the
existing Phase 3 EfficientNet-B0 checkpoint, Phase 8 Grad-CAM, and Phase 9
Gemini backend. From Colab, mount Drive, clone/pull the project, load
`GEMINI_API_KEY` from Colab Secrets as shown above, and set `GEMINI_MODEL` if
you want a non-default model. Then run from the repository root:

```bash
!python -m evaluation.run_phase9_experiment \
  --config configs/phase3_baseline.yaml \
  --dataset-root "/content/drive/.shortcut-targets-by-id/1TqpwmwVmWbDv2rn_DsNCh1aVjB1QZwca/PlantVillage/plantvillage dataset/color" \
  --checkpoint "/content/drive/MyDrive/UROP_Plant_Disease/results/phase3/efficientnet_b0_baseline/best_checkpoint.pt" \
  --output-dir "/content/drive/MyDrive/YOUR_OUTPUT_FOLDER/phase9/single_image" \
  --row-index 0
```

`--row-index` is a zero-based row index in the configured official `test.csv`
and defaults to `0`. Instead, `--image-path` may name a path present in that
CSV (relative paths are resolved from `--dataset-root`). The two selectors
cannot be used together. The command rejects an image not listed in the
official test split. It saves one Grad-CAM visualization and a JSON result
with the split row/image identity, checkpoint/model identity, true class,
prediction, explicitly uncalibrated softmax score, and locally validated
explanation. If Gemini or local explanation validation fails, the visualization
and a failure-status JSON are still saved; no explanation is fabricated and
the command exits with a nonzero status.

This is a single-image demonstration, not evidence of disease severity,
progression, lesion segmentation, or field reliability. The original image
and Grad-CAM heatmap are sent to Google for inference.

For an application call, load the existing Phase 3 model and checkpoint,
prepare `input_tensor` with Phase 3 test transforms, and retain the original
PIL image. Then inject the backend explicitly:

```python
from vlm.explanation import generate_structured_explanation
from vlm.gemini_backend import GeminiBackend

backend = GeminiBackend()
try:
    result = generate_structured_explanation(
        model, input_tensor, original_image, class_names, backend
    )
finally:
    backend.close()
```

The original image and a grayscale Grad-CAM heatmap, plus classifier context,
are sent to Google's cloud service for inference. Do not send images unless
you have permission and accept the provider's applicable data handling terms.
The heatmap is attribution evidence, not a lesion mask. Outputs are not
validated against disease-specific ground truth and do not establish field
reliability. Structured management recommendations remain withheld; lexical
checks do not guarantee that free text contains no indirect advice. Review
every explanation before use.

## Phase 10: knowledge-grounded recommendations

`knowledge_base/tomato_diseases.json` now provides deterministic exact-class
records for the ten PlantVillage tomato labels. The file contains 10 class
records, 9 candidate disease sources, and associated background and symptom
claims. **All 9 packaged sources remain `unverified`; their verification
metadata is empty, and management guidance is empty for every class.
Consequently, management recommendations are currently withheld.**

The Phase 10A audit classified 6 candidate sources as partially supported and
3 as unverified based on its claim/content review. Partial claim support is an
audit assessment, not production verification: it does not change any source's
`unverified` status or authorize recommendations.

Retrieval uses the Phase 3 classifier's predicted class as an exact lookup key;
it does not substitute another record and does not treat the prediction as a
confirmed diagnosis. The application-owned policy can emit only management
statements stored in the local knowledge base that are explicitly marked as
sufficient, cite sources explicitly marked verified after a curator's manual
content review, and carry full source provenance. A URL or valid JSON alone
does not establish verification. Missing, unverified, irrelevant, insufficient,
or contradictory evidence produces an explicit withholding result. Healthy
class predictions never produce disease-treatment guidance. Gemini has no
access to or authority over recommendation records or policy decisions.

If verified guidance is added later, it must remain general educational
information—not a diagnosis or individualized treatment instruction. This
policy does not support pesticide-specific advice, dosage, concentrations, or
application rates. Any future source entries need human review for source
authority, relevance, current applicability, and consistency; model/schema
validation is not evidence verification.

Run the local retrieval and recommendation policy tests, with no network or
Gemini API access:

```bash
python -m pytest tests/test_knowledge_base.py tests/test_vlm_explanation.py -q
python -m pytest -q
```

## Important notes

- Do not add PlantVillage images to version control.
- Model results are from the controlled PlantVillage dataset only; field performance and real-world generalization remain unestablished.
- Grad-CAM is a model-attribution visualization, not a lesion segmentation mask or validated disease localization method.
- Disease severity, temporal progression, and AR functionality are not established or implemented.
