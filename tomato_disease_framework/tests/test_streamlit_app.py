from __future__ import annotations

import builtins
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import sys

from PIL import Image
import pytest
import streamlit as st
import torch
from streamlit.testing.v1 import AppTest

import app.checkpoint_source as checkpoint_source
import app.inference as inference
from app.streamlit_app import COMMON_NAMES, _common_name, _recommendation_message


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
    def __init__(
        self,
        recommendations: dict[str, object] | None = None,
    ) -> None:
        self.images: list[Image.Image] = []
        self.recommendations = recommendations or EXPECTED_RECOMMENDATIONS

    def predict(self, image: Image.Image) -> FakeResult:
        self.images.append(image)
        class_scores = {
            class_name: (1 - 0.7123) / (len(_class_names()) - 1)
            for class_name in _class_names()
        }
        class_scores["Tomato___Early_blight"] = 0.7123
        return FakeResult(
            original_image=image,
            predicted_class="Tomato___Early_blight",
            softmax_score=0.7123,
            class_scores=class_scores,
            gradcam_heatmap=torch.zeros((224, 224)),
            recommendations=self.recommendations,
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
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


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
        lambda **_kwargs: loader_calls.append(True) or engine,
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
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Possible match" in rendered
    assert "Early blight" in rendered
    assert "71.2% (uncalibrated)" in rendered
    assert "not calibrated probabilities" in rendered
    assert "They do not identify or measure disease lesions." in rendered
    assert "Management advice is not available yet" in rendered
    assert (
        "Our current research database does not contain verified management guidance "
        "for this result. We do not want to suggest an unverified treatment."
    ) in rendered
    assert len(app.json) == 0
    assert "withheld_no_verified_source" not in rendered
    assert "no_verified_source" not in rendered
    assert all(class_id not in rendered for class_id in _class_names())
    score_table = next(
        item.value for item in app.markdown if 'class="score-panel"' in item.value
    )
    assert all(_common_name(class_name) in score_table for class_name in _class_names())
    assert "width:71.23%" in score_table
    assert "71.2%" in score_table
    assert len(app.image) == 3


def test_new_upload_invalidates_previous_analysis(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = FakeEngine()
    monkeypatch.setattr(inference, "load_inference_engine", lambda **_kwargs: engine)
    app = _open_analyze_page()
    app.file_uploader[0].upload("first.png", _png_bytes((30, 80, 40)), "image/png").run()
    app.button[0].click().run()
    assert any("Your leaf analysis" in item.value for item in app.markdown)

    app.file_uploader[0].upload("second.png", _png_bytes((100, 20, 40)), "image/png").run()

    assert len(engine.images) == 1
    assert not any("Your leaf analysis" in item.value for item in app.markdown)
    assert len(app.json) == 0
    assert len(app.image) == 1


def test_invalid_upload_is_reported_without_loading_engine(
    monkeypatch: pytest.MonkeyPatch,
):
    loader_calls: list[bool] = []
    monkeypatch.setattr(
        inference,
        "load_inference_engine",
        lambda **_kwargs: loader_calls.append(True),
    )
    app = _open_analyze_page()
    app.file_uploader[0].upload("broken.jpg", b"not an image", "image/jpeg").run()

    assert not loader_calls
    assert any("couldn’t open that photo" in warning.value for warning in app.warning)


def test_setup_error_is_shown_clearly(
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_loader(**_kwargs):
        raise inference.InferenceSetupError("checkpoint not found")

    monkeypatch.setattr(inference, "load_inference_engine", fail_loader)
    app = _open_analyze_page()
    app.file_uploader[0].upload("leaf.jpg", _png_bytes((30, 80, 40)), "image/jpeg").run()
    app.button[0].click().run()

    assert any("local Phase 3 model could not be loaded" in error.value for error in app.error)
    assert not any("checkpoint not found" in caption.value for caption in app.caption)


def test_missing_deployment_checkpoint_shows_setup_message_without_loading_model(
    monkeypatch: pytest.MonkeyPatch,
):
    loader_calls: list[bool] = []

    def missing_checkpoint(*_args, **_kwargs):
        raise checkpoint_source.CheckpointSourceError("private artifact unavailable")

    monkeypatch.setattr(
        checkpoint_source,
        "resolve_checkpoint_path",
        missing_checkpoint,
    )
    monkeypatch.setattr(
        inference,
        "load_inference_engine",
        lambda **_kwargs: loader_calls.append(True),
    )
    app = _open_analyze_page()
    app.file_uploader[0].upload("leaf.jpg", _png_bytes((30, 80, 40)), "image/jpeg").run()
    app.button[0].click().run()

    assert any("model checkpoint is not available" in error.value for error in app.error)
    assert not loader_calls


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

    assert any("local analysis components are unavailable" in item.value.lower() for item in app.error)
    assert not app.exception


def test_home_shows_botanical_hero_and_cta_navigates_to_analysis():
    app = AppTest.from_file(str(APP_PATH)).run()

    page_markup = "\n".join(item.value for item in app.markdown)
    assert "hero-art" in page_markup
    assert "A clearer first look at tomato leaf health." in page_markup
    assert "not a confirmed diagnosis" in page_markup
    assert len(app.button) == 1

    app.button[0].click().run()

    assert app.radio[0].value == "Analyze Leaf"
    assert len(app.file_uploader) == 1


def test_disease_library_renders_only_project_records_with_source_caveat():
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Disease Library").run()

    page_markup = "\n".join(item.value for item in app.markdown)

    assert all(_common_name(class_name) in page_markup for class_name in _class_names())
    assert "category names only" in page_markup
    assert "Research information under review" in page_markup
    assert all(class_name not in page_markup for class_name in _class_names())


def test_common_name_mapping_never_exposes_internal_class_identifiers():
    assert all(_common_name(class_id) == display_name for class_id, display_name in COMMON_NAMES.items())
    assert _common_name("unexpected_internal_identifier") == "Other project category"


def test_available_policy_items_are_rendered_without_changing_their_text(
    monkeypatch: pytest.MonkeyPatch,
):
    guidance = "Use the verified source's exact educational wording."
    recommendation_result = {
        "status": "available_verified_source",
        "basis_class": "Tomato___Early_blight",
        "withheld_reason": "",
        "items": [
            {
                "statement": guidance,
                "sources": [
                    {
                        "title": "Verified source title",
                        "organization": "Research Extension",
                        "verification_status": "verified",
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr(
        inference,
        "load_inference_engine",
        lambda **_kwargs: FakeEngine(recommendations=recommendation_result),
    )
    app = _open_analyze_page()
    app.file_uploader[0].upload("leaf.png", _png_bytes((30, 80, 40)), "image/png").run()
    app.button[0].click().run()

    rendered = "\n".join(
        [item.value for item in app.markdown]
        + [item.value for item in app.caption]
    )

    assert guidance in rendered
    assert "Verified source title" in rendered
    assert "Research Extension" in rendered
    assert "available_verified_source" not in rendered
    assert len(app.json) == 0


@pytest.mark.parametrize(
    ("reason", "expected_heading"),
    [
        ("no_verified_source", "Management advice is not available yet"),
        ("no_matching_record", "Management advice is not available yet"),
        ("no_sufficient_relevant_guidance", "Management advice is not available yet"),
        ("contradictory_evidence", "Management advice is being withheld"),
        ("restricted_guidance", "Management advice is not available"),
        ("healthy_class", "No management advice is shown for this result"),
    ],
)
def test_withheld_policy_reasons_have_plain_language_explanations(
    reason: str,
    expected_heading: str,
):
    heading, explanation, available = _recommendation_message(
        "withheld_no_verified_source",
        reason,
    )

    assert heading == expected_heading
    assert explanation
    assert available is False


def test_about_page_preserves_method_roles_and_evidence_limitations():
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("About").run()

    page_markup = "\n".join(item.value for item in app.markdown)

    assert "Image classification" in page_markup
    assert "Grad-CAM" in page_markup
    assert "Structured VLM explanations" in page_markup
    assert "not call Gemini or an external API" in page_markup
    assert "field generalization has not been demonstrated" in page_markup
    assert "future work" in page_markup


@pytest.mark.parametrize(
    ("section", "heading"),
    [
        ("Home", "A clearer first look at tomato leaf health."),
        ("Analyze Leaf", "Analyze a tomato leaf"),
        ("Disease Library", "Tomato disease library"),
        ("Research Dashboard", "Research Dashboard"),
        ("About", "About this research"),
    ],
)
def test_all_navigation_sections_render(section: str, heading: str):
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value(section).run(timeout=20)

    page_markup = "\n".join(item.value for item in app.markdown)
    assert heading in page_markup
    assert len(app.divider) == 0


def test_navigation_has_no_separator_after_page_switching():
    app = AppTest.from_file(str(APP_PATH)).run()
    assert len(app.divider) == 0

    for section in ("Analyze Leaf", "Disease Library", "About", "Home"):
        app.radio[0].set_value(section).run()
        assert len(app.divider) == 0
        assert not app.exception


def test_native_streamlit_header_is_hidden_without_removing_app_navigation():
    app = AppTest.from_file(str(APP_PATH)).run()
    theme_css = next(
        item.value for item in app.markdown if "[data-testid=\"stHeader\"]" in item.value
    )

    assert '[data-testid="stHeader"] { display: none !important; }' in theme_css
    assert len(app.radio) == 1
    assert app.radio[0].value == "Home"


def test_research_dashboard_is_read_only_and_shows_verified_sample_scope(
    monkeypatch: pytest.MonkeyPatch,
):
    loader_calls: list[bool] = []

    def unexpected_model_load():
        loader_calls.append(True)
        raise AssertionError("dashboard must not load the inference model")

    monkeypatch.setattr(inference, "load_inference_engine", unexpected_model_load)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Research Dashboard").run(timeout=20)

    page_markup = "\n".join(item.value for item in app.markdown)
    info_messages = "\n".join(item.value for item in app.info)

    assert not app.exception
    assert not loader_calls
    assert "Research Dashboard" in page_markup
    assert 'class="research-bar-row"' in page_markup
    assert "Tomato yellow leaf curl virus" in page_markup
    assert "5,357" in page_markup
    assert "Balanced 50-image research sample — not full-test evaluation." in info_messages
    assert "not a localization metric or independent validation" in "\n".join(
        item.value for item in app.caption
    )
    assert any("Verified management guidance is not available." in item.value for item in app.markdown)
    assert not any(class_id in page_markup for class_id in _class_names())
