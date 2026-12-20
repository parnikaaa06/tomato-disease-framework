from __future__ import annotations

import builtins
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image
import pytest
import streamlit as st
import torch
from streamlit.testing.v1 import AppTest

import app.inference as inference


APP_PATH = Path(__file__).parents[1] / "app" / "streamlit_app.py"
EXPECTED_RECOMMENDATIONS = {
    "status": "withheld_no_verified_source",
    "basis_class": "Tomato___Early_blight",
    "withheld_reason": "no_verified_source",
    "items": [
        {
            "statement": "Test-only policy output",
            "sources": [],
        }
    ],
}


@dataclass
class FakeResult:
    original_image: Image.Image
    predicted_class: str
    softmax_score: float
    class_scores: dict[str, float]
    gradcam_heatmap: torch.Tensor
    recommendations: dict[str, object]


class FakeEngine:
    def __init__(self) -> None:
        self.images: list[Image.Image] = []

    def predict(self, image: Image.Image) -> FakeResult:
        self.images.append(image)
        return FakeResult(
            original_image=image,
            predicted_class="Tomato___Early_blight",
            softmax_score=0.7123,
            class_scores={
                class_name: 0.1 for class_name in _class_names()
            },
            gradcam_heatmap=torch.zeros((224, 224)),
            recommendations=EXPECTED_RECOMMENDATIONS,
        )


def _class_names() -> tuple[str, ...]:
    from app.streamlit_app import TOMATO_CLASSES

    return TOMATO_CLASSES


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (40, 30), color=color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def clear_streamlit_resource_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def _open_analyze_page() -> AppTest:
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Analyze Leaf").run()
    return app


def test_analyze_page_does_not_load_model_until_explicit_button(
    monkeypatch: pytest.MonkeyPatch,
):
    loader_calls: list[bool] = []
    engine = FakeEngine()
    monkeypatch.setattr(
        inference,
        "load_inference_engine",
        lambda: loader_calls.append(True) or engine,
    )

    app = _open_analyze_page()
    assert not loader_calls

    app.file_uploader[0].upload("leaf.png", _png_bytes((30, 80, 40)), "image/png").run()
    assert not loader_calls
    assert len(app.image) == 1

    app.button[0].click().run()

    assert len(loader_calls) == 1
    assert len(engine.images) == 1
    assert engine.images[0].mode == "RGB"
    assert app.metric[0].label == "Uncalibrated softmax score"
    assert app.metric[0].value == "0.7123"
    assert any("not a lesion segmentation mask" in item.value for item in app.caption)
    assert json.loads(app.json[0].value) == EXPECTED_RECOMMENDATIONS
    score_table = next(
        item.value for item in app.markdown if "| Class |" in item.value
    )
    assert all(class_name in score_table for class_name in _class_names())
    assert len(app.image) == 3


def test_new_upload_invalidates_previous_analysis(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = FakeEngine()
    monkeypatch.setattr(inference, "load_inference_engine", lambda: engine)
    app = _open_analyze_page()
    app.file_uploader[0].upload("first.png", _png_bytes((30, 80, 40)), "image/png").run()
    app.button[0].click().run()
    assert len(app.metric) == 1

    app.file_uploader[0].upload("second.png", _png_bytes((100, 20, 40)), "image/png").run()

    assert len(engine.images) == 1
    assert len(app.metric) == 0
    assert len(app.json) == 0
    assert len(app.image) == 1


def test_invalid_upload_is_reported_without_loading_engine(
    monkeypatch: pytest.MonkeyPatch,
):
    loader_calls: list[bool] = []
    monkeypatch.setattr(
        inference,
        "load_inference_engine",
        lambda: loader_calls.append(True),
    )
    app = _open_analyze_page()
    app.file_uploader[0].upload("broken.jpg", b"not an image", "image/jpeg").run()

    assert not loader_calls
    assert any("Could not read this image" in error.value for error in app.error)


def test_setup_error_is_shown_clearly(
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_loader():
        raise inference.InferenceSetupError("checkpoint not found")

    monkeypatch.setattr(inference, "load_inference_engine", fail_loader)
    app = _open_analyze_page()
    app.file_uploader[0].upload("leaf.jpg", _png_bytes((30, 80, 40)), "image/jpeg").run()
    app.button[0].click().run()

    assert any("local model could not be initialized" in error.value for error in app.error)
    assert any("checkpoint not found" in caption.value for caption in app.caption)


def test_streamlit_script_adds_repository_root_to_import_path(
    monkeypatch: pytest.MonkeyPatch,
):
    repository_root = APP_PATH.parents[1].resolve()
    monkeypatch.setattr(
        sys,
        "path",
        [
            entry
            for entry in sys.path
            if Path(entry or ".").resolve() != repository_root
        ],
    )

    app = AppTest.from_file(str(APP_PATH)).run()

    assert str(repository_root) in sys.path
    assert not app.exception


def test_inference_import_failure_is_handled_without_unbound_exception(
    monkeypatch: pytest.MonkeyPatch,
):
    app = _open_analyze_page()
    app.file_uploader[0].upload(
        "leaf.png",
        _png_bytes((30, 80, 40)),
        "image/png",
    ).run()
    original_import = builtins.__import__

    def fail_inference_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "app.inference":
            raise ModuleNotFoundError("No module named 'app'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fail_inference_import)
    app.button[0].click().run()

    assert any("Local inference components or dependencies are unavailable" in item.value for item in app.error)
    assert not app.exception
