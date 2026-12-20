"""Reusable local inference integration for the Phase 3 tomato baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import pickle
import threading
from typing import Any
import zipfile

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
import yaml

from evaluation.evaluate_gradcam import validate_test_split
from evaluation.visualize_gradcam import load_checkpoint, resolve_device
from explainability.gradcam import generate_gradcam
from knowledge_base.retrieval import build_recommendations, load_knowledge_base
from models.efficientnet_baseline import build_efficientnet_b0
from preprocessing.dataset import read_split_csv
from preprocessing.transforms import build_transforms
from scripts.config_loader import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InferenceError(RuntimeError):
    """Base error for safe, user-presentable inference failures."""


class InferenceSetupError(InferenceError):
    """Raised when configuration, class mapping, or model setup fails."""


class InvalidImageError(InferenceError):
    """Raised when an uploaded image cannot be decoded as an RGB image."""


class InferenceExecutionError(InferenceError):
    """Raised when local prediction, Grad-CAM, or policy evaluation fails."""


@dataclass(frozen=True)
class InferenceResult:
    """Classifier output and evidence for display by a frontend."""

    original_image: Image.Image
    predicted_class: str
    predicted_class_index: int
    softmax_score: float
    class_scores: dict[str, float]
    gradcam_heatmap: torch.Tensor
    recommendations: dict[str, Any]
    score_semantics: str = "uncalibrated_softmax_score"


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative project paths from the repository, not the CWD."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def load_class_names(
    test_split_path: str | Path,
    configured_class_count: int = 10,
) -> tuple[str, ...]:
    """Read and validate the alphabetical class mapping from the official split."""
    path = resolve_project_path(test_split_path)
    try:
        rows = read_split_csv(path)
        class_names = validate_test_split(rows, configured_class_count)
    except (OSError, ValueError, TypeError) as error:
        raise InferenceSetupError(
            f"Could not validate the official test class mapping at {path}."
        ) from error
    return tuple(class_names)


def _decode_image(source: bytes | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        try:
            return source.copy().convert("RGB")
        except (OSError, ValueError) as error:
            raise InvalidImageError("The supplied image could not be converted to RGB.") from error

    if not isinstance(source, bytes) or not source:
        raise InvalidImageError("Provide a non-empty image upload or a Pillow image.")

    try:
        with Image.open(BytesIO(source)) as opened_image:
            opened_image.load()
            return opened_image.convert("RGB")
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise InvalidImageError(
            "The uploaded file is not a supported, readable image."
        ) from error


class InferenceEngine:
    """Run local Phase 3 classification, Grad-CAM, and policy lookup."""

    def __init__(
        self,
        model: nn.Module,
        class_names: Sequence[str],
        transform: Any,
        device: torch.device,
        knowledge_base: Mapping[str, Any],
    ) -> None:
        names = tuple(class_names)
        if (
            len(names) != 10
            or any(not isinstance(name, str) or not name for name in names)
            or names != tuple(sorted(set(names)))
        ):
            raise ValueError(
                "class_names must be the ten unique, alphabetically sorted labels."
            )
        self.model = model
        self.model.eval()
        self.class_names = names
        self.transform = transform
        self.device = device
        self.knowledge_base = knowledge_base
        self._inference_lock = threading.RLock()

    def predict(self, source: bytes | Image.Image) -> InferenceResult:
        """Predict one uploaded image and return local evidence and policy output."""
        original_image = _decode_image(source)

        try:
            transformed = self.transform(original_image)
            if (
                not isinstance(transformed, torch.Tensor)
                or transformed.ndim != 3
                or transformed.shape[0] != 3
            ):
                raise InferenceExecutionError(
                    "The inference transform did not produce a three-channel image tensor."
                )
            input_tensor = transformed.unsqueeze(0).to(self.device)

            with self._inference_lock:
                self.model.eval()
                with torch.no_grad():
                    logits = self.model(input_tensor)

                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 2
                    or logits.shape != (1, len(self.class_names))
                    or not torch.isfinite(logits).all()
                ):
                    raise InferenceExecutionError(
                        "The model returned invalid logits for the configured class map."
                    )

                probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
                predicted_index = int(probabilities.argmax().item())
                predicted_class = self.class_names[predicted_index]
                class_scores = {
                    class_name: float(probabilities[index].item())
                    for index, class_name in enumerate(self.class_names)
                }

                features = getattr(self.model, "features", None)
                if not isinstance(features, nn.Sequential) or len(features) == 0:
                    raise InferenceExecutionError(
                        "The configured model does not expose EfficientNet feature layers."
                    )

                heatmap, heatmap_class_index = generate_gradcam(
                    model=self.model,
                    input_tensor=input_tensor,
                    target_layer=features[-1],
                    class_idx=predicted_index,
                )
                if (
                    heatmap_class_index != predicted_index
                    or heatmap.ndim != 2
                    or not torch.isfinite(heatmap).all()
                ):
                    raise InferenceExecutionError(
                        "Grad-CAM returned invalid evidence for the predicted class."
                    )

                recommendations = build_recommendations(
                    predicted_class,
                    self.knowledge_base,
                )

            return InferenceResult(
                original_image=original_image,
                predicted_class=predicted_class,
                predicted_class_index=predicted_index,
                softmax_score=class_scores[predicted_class],
                class_scores=class_scores,
                gradcam_heatmap=heatmap.detach().cpu().contiguous(),
                recommendations=recommendations,
            )
        except InferenceError:
            raise
        except Exception as error:
            raise InferenceExecutionError(
                "Local image inference could not be completed."
            ) from error


def load_inference_engine(
    config_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
) -> InferenceEngine:
    """Load the configured Phase 3 model and return a reusable inference engine."""
    resolved_config = resolve_project_path(
        config_path or PROJECT_ROOT / "configs" / "phase3_baseline.yaml"
    )
    try:
        config = load_config(str(resolved_config))
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise InferenceSetupError(
            f"Could not load inference configuration at {resolved_config}."
        ) from error

    experiment = config.get("experiment")
    data_config = config.get("data")
    runtime_config = config.get("runtime", {})
    if not isinstance(experiment, Mapping) or not isinstance(data_config, Mapping):
        raise InferenceSetupError("The baseline configuration is missing required sections.")
    if not isinstance(runtime_config, dict):
        raise InferenceSetupError("The runtime configuration must be a mapping.")

    class_count = experiment.get("class_count")
    image_size = experiment.get("image_size")
    split_files = data_config.get("split_files")
    if (
        isinstance(class_count, bool)
        or class_count != 10
        or isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or image_size <= 0
        or not isinstance(split_files, Mapping)
        or not isinstance(split_files.get("test"), str)
    ):
        raise InferenceSetupError("The baseline model or test split configuration is invalid.")

    class_names = load_class_names(split_files["test"], class_count)
    if checkpoint_path is None:
        output_dir = experiment.get("output_dir")
        if not isinstance(output_dir, str) or not output_dir:
            raise InferenceSetupError("The baseline checkpoint output directory is invalid.")
        configured_checkpoint = Path(output_dir) / "best_checkpoint.pt"
    else:
        configured_checkpoint = checkpoint_path
    resolved_checkpoint = resolve_project_path(configured_checkpoint)

    try:
        device = resolve_device(runtime_config)
        model = build_efficientnet_b0(
            num_classes=class_count,
            pretrained=False,
        ).to(device)
        load_checkpoint(model, resolved_checkpoint, device)
        model.eval()
        knowledge_base = load_knowledge_base(
            PROJECT_ROOT / "knowledge_base" / "tomato_diseases.json"
        )
        transform = build_transforms(image_size)["test"]
    except (
        EOFError,
        KeyError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        raise InferenceSetupError(
            f"Could not initialize the Phase 3 inference model from "
            f"{resolved_checkpoint}."
        ) from error

    return InferenceEngine(
        model=model,
        class_names=class_names,
        transform=transform,
        device=device,
        knowledge_base=knowledge_base,
    )
