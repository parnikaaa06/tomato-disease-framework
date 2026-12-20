from __future__ import annotations

import pickle
import zipfile

import pytest
import torch
from PIL import Image
from torch import nn

import app.inference as inference
from knowledge_base.retrieval import load_knowledge_base
from preprocessing.transforms import build_transforms


CLASS_NAMES = tuple(f"Tomato___class_{index:02d}" for index in range(10))


class TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4, 10)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.features(image))
        return self.classifier(self.pool(features).flatten(1))


class FailingClassifier(TinyClassifier):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("internal detail")


def make_engine(model: nn.Module | None = None) -> inference.InferenceEngine:
    return inference.InferenceEngine(
        model=model or TinyClassifier(),
        class_names=CLASS_NAMES,
        transform=build_transforms(224)["test"],
        device=torch.device("cpu"),
        knowledge_base=load_knowledge_base(),
    )


def make_test_rows() -> list[dict[str, str]]:
    names = [f"class_{index:02d}" for index in range(10)]
    return [
        {
            "image_path": f"{names[index % 10]}/image_{index}.jpg",
            "class_name": names[index % 10],
        }
        for index in range(2725)
    ]


def test_decode_accepts_image_bytes_and_pillow_image_as_rgb():
    source = Image.new("RGBA", (18, 12), color=(30, 60, 90, 255))
    from io import BytesIO

    buffer = BytesIO()
    source.save(buffer, format="PNG")

    decoded_bytes = inference._decode_image(buffer.getvalue())
    decoded_image = inference._decode_image(source)

    assert decoded_bytes.mode == "RGB"
    assert decoded_image.mode == "RGB"
    assert decoded_bytes.size == (18, 12)


def test_invalid_image_bytes_raise_a_safe_error():
    with pytest.raises(inference.InvalidImageError, match="supported, readable image"):
        make_engine().predict(b"not an image")


def test_prediction_uses_test_transform_shape_and_returns_frontend_result():
    torch.manual_seed(7)
    engine = make_engine()
    source = Image.new("RGB", (37, 21), color=(90, 120, 45))
    observed_shapes: list[tuple[int, ...]] = []
    original_forward = engine.model.forward

    def capture_shape(image: torch.Tensor) -> torch.Tensor:
        observed_shapes.append(tuple(image.shape))
        return original_forward(image)

    engine.model.forward = capture_shape
    result = engine.predict(source)

    assert observed_shapes
    assert all(shape == (1, 3, 224, 224) for shape in observed_shapes)
    assert isinstance(result, inference.InferenceResult)
    assert result.original_image.mode == "RGB"
    assert result.original_image.size == source.size
    assert result.predicted_class == CLASS_NAMES[result.predicted_class_index]
    assert 0 <= result.predicted_class_index < 10
    assert result.score_semantics == "uncalibrated_softmax_score"
    assert set(result.class_scores) == set(CLASS_NAMES)
    assert sum(result.class_scores.values()) == pytest.approx(1.0)
    assert result.softmax_score == result.class_scores[result.predicted_class]
    assert result.gradcam_heatmap.shape == (224, 224)
    assert torch.isfinite(result.gradcam_heatmap).all()
    assert result.recommendations["items"] == []
    assert result.recommendations["status"].startswith("withheld_")


def test_class_mapping_is_alphabetical_and_requires_ten_official_classes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    monkeypatch.setattr(inference, "read_split_csv", lambda _path: make_test_rows())

    class_names = inference.load_class_names(tmp_path / "test.csv")

    assert class_names == tuple(sorted(class_names))
    assert len(class_names) == 10

    with pytest.raises(inference.InferenceSetupError, match="official test class mapping"):
        inference.load_class_names(tmp_path / "test.csv", configured_class_count=9)

    invalid_rows = make_test_rows()
    invalid_rows[0]["class_name"] = "class_10"
    monkeypatch.setattr(inference, "read_split_csv", lambda _path: invalid_rows)
    with pytest.raises(inference.InferenceSetupError, match="official test class mapping"):
        inference.load_class_names(tmp_path / "test.csv")


def test_class_mapping_resolves_official_split_outside_repository_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    monkeypatch.chdir(tmp_path)

    class_names = inference.load_class_names("data/splits/test.csv")

    assert class_names == tuple(sorted({
        "Tomato___Bacterial_spot",
        "Tomato___Early_blight",
        "Tomato___healthy",
        "Tomato___Late_blight",
        "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato___Target_Spot",
        "Tomato___Tomato_mosaic_virus",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    }))


def test_loader_resolves_paths_and_disables_pretrained_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text("test", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    calls: dict[str, object] = {}
    config = {
        "experiment": {
            "class_count": 10,
            "image_size": 224,
            "output_dir": str(tmp_path / "output"),
        },
        "data": {"split_files": {"test": str(tmp_path / "test.csv")}},
        "runtime": {"device": "cpu"},
    }

    class FakeModel(TinyClassifier):
        def to(self, device: torch.device) -> FakeModel:
            calls["model_device"] = device
            return self

    monkeypatch.setattr(inference, "load_config", lambda _path: config)
    monkeypatch.setattr(inference, "read_split_csv", lambda _path: make_test_rows())
    monkeypatch.setattr(inference, "resolve_device", lambda _config: torch.device("cpu"))

    def build_model(*, num_classes: int, pretrained: bool) -> FakeModel:
        calls["factory_args"] = (num_classes, pretrained)
        return FakeModel()

    def load_checkpoint(model, path, device) -> None:
        calls["checkpoint"] = (path, device, model)

    monkeypatch.setattr(inference, "build_efficientnet_b0", build_model)
    monkeypatch.setattr(inference, "load_checkpoint", load_checkpoint)
    monkeypatch.setattr(inference, "load_knowledge_base", lambda _path: {})

    engine = inference.load_inference_engine(config_path, checkpoint_path)

    assert calls["factory_args"] == (10, False)
    checkpoint_call = calls["checkpoint"]
    assert isinstance(checkpoint_call, tuple)
    assert checkpoint_call[0] == checkpoint_path.resolve()
    assert engine.class_names == tuple(sorted(engine.class_names))


@pytest.mark.parametrize("checkpoint_state", [None, {"state_dict": {}}])
def test_loader_reports_missing_or_incompatible_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    checkpoint_state,
):
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text("test", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    if checkpoint_state is not None:
        torch.save(checkpoint_state, checkpoint_path)
    config = {
        "experiment": {
            "class_count": 10,
            "image_size": 224,
            "output_dir": str(tmp_path / "output"),
        },
        "data": {"split_files": {"test": str(tmp_path / "test.csv")}},
        "runtime": {"device": "cpu"},
    }

    monkeypatch.setattr(inference, "load_config", lambda _path: config)
    monkeypatch.setattr(inference, "read_split_csv", lambda _path: make_test_rows())
    monkeypatch.setattr(inference, "resolve_device", lambda _config: torch.device("cpu"))
    monkeypatch.setattr(
        inference,
        "build_efficientnet_b0",
        lambda **_kwargs: TinyClassifier(),
    )
    monkeypatch.setattr(inference, "load_knowledge_base", lambda _path: {})

    with pytest.raises(inference.InferenceSetupError, match="Could not initialize"):
        inference.load_inference_engine(config_path, checkpoint_path)


@pytest.mark.parametrize(
    "checkpoint_error",
    [
        pickle.UnpicklingError("invalid pickle data"),
        EOFError("truncated checkpoint"),
        zipfile.BadZipFile("invalid checkpoint archive"),
    ],
)
def test_loader_wraps_checkpoint_deserialization_errors_and_preserves_cause(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    checkpoint_error: Exception,
):
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text("test", encoding="utf-8")
    config = {
        "experiment": {
            "class_count": 10,
            "image_size": 224,
            "output_dir": str(tmp_path / "output"),
        },
        "data": {"split_files": {"test": str(tmp_path / "test.csv")}},
        "runtime": {"device": "cpu"},
    }

    def fail_loading_checkpoint(_model, _path, _device) -> None:
        raise checkpoint_error

    monkeypatch.setattr(inference, "load_config", lambda _path: config)
    monkeypatch.setattr(inference, "read_split_csv", lambda _path: make_test_rows())
    monkeypatch.setattr(inference, "resolve_device", lambda _config: torch.device("cpu"))
    monkeypatch.setattr(
        inference,
        "build_efficientnet_b0",
        lambda **_kwargs: TinyClassifier(),
    )
    monkeypatch.setattr(inference, "load_checkpoint", fail_loading_checkpoint)

    with pytest.raises(
        inference.InferenceSetupError,
        match="Could not initialize the Phase 3 inference model",
    ) as error:
        inference.load_inference_engine(config_path, tmp_path / "checkpoint.pt")

    assert error.value.__cause__ is checkpoint_error


def test_unexpected_model_error_is_wrapped_without_exposing_details():
    with pytest.raises(
        inference.InferenceExecutionError,
        match="Local image inference could not be completed",
    ) as error:
        make_engine(FailingClassifier()).predict(Image.new("RGB", (16, 16)))

    assert "internal detail" not in str(error.value)
