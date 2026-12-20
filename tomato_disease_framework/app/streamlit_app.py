"""Streamlit homepage and navigation for the tomato disease research project."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import streamlit as st
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


PROJECT_TITLE = (
    "An Explainable Vision-Language and Augmented Reality Framework for "
    "Early Plant Disease Detection, Progression Assessment and Decision Support"
)

SECTIONS = ("Home", "Analyze Leaf", "Disease Library", "About")

TOMATO_CLASSES = (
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
)


def _apply_research_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --paper: #f7f6f0;
            --ink: #292e2a;
            --muted: #59645b;
            --botanical: #526b50;
            --rule: #d9ddd3;
        }
        .stApp {
            background: var(--paper);
            color: var(--ink);
        }
        [data-testid="stHeader"] {
            background: rgba(247, 246, 240, 0.96);
        }
        [data-testid="stMain"] .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        h1, h2, h3, p, li, label {
            color: var(--ink);
        }
        .project-eyebrow {
            color: var(--botanical);
            font-size: 0.78rem;
            font-weight: 650;
            letter-spacing: 0.12em;
            margin-bottom: 0.5rem;
            text-transform: uppercase;
        }
        .project-lede {
            color: var(--muted);
            font-size: 1.12rem;
            line-height: 1.7;
            max-width: 780px;
        }
        hr {
            border-color: var(--rule);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_home() -> None:
    st.markdown('<div class="project-eyebrow">University research project</div>', unsafe_allow_html=True)
    st.title(PROJECT_TITLE)
    st.markdown(
        """
        <p class="project-lede">
        This project explores an explainable approach to tomato leaf disease
        classification and decision support. The current research software is
        an experimental image-classification and explanation pipeline, evaluated
        on controlled PlantVillage images.
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.subheader("Research purpose")
    st.write(
        "The broader aim is to investigate how visual classification, model "
        "attribution, and structured explanations could support early plant "
        "disease assessment. The interface is being developed in stages; this "
        "homepage does not perform image analysis."
    )
    st.subheader("Current scope")
    st.write(
        "The implemented classification work focuses on tomato leaf images "
        "from the controlled PlantVillage dataset. Results from this setting "
        "do not establish performance in farms or other real-world conditions."
    )
    st.caption("Use the navigation above to explore the project sections.")


def _render_analyze_leaf() -> None:
    st.markdown('<div class="project-eyebrow">Research workflow</div>', unsafe_allow_html=True)
    st.title("Analyze Leaf")
    st.write(
        "Upload a tomato leaf image to run the local Phase 3 classifier and "
        "view its model-attribution heatmap."
    )
    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        key="leaf_image_upload",
    )
    uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    upload_digest = sha256(uploaded_bytes).hexdigest() if uploaded_bytes else None

    if st.session_state.get("_analysis_upload_digest") != upload_digest:
        st.session_state.pop("analysis_result", None)
        st.session_state["_analysis_upload_digest"] = upload_digest

    preview_image = None
    if uploaded_bytes:
        try:
            with Image.open(BytesIO(uploaded_bytes)) as uploaded_image:
                if uploaded_image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Choose a JPG, JPEG, or PNG image.")
                uploaded_image.load()
                preview_image = uploaded_image.convert("RGB")
            st.image(
                preview_image,
                caption="Uploaded image",
            )
        except (
            Image.DecompressionBombError,
            OSError,
            ValueError,
        ) as error:
            st.error(f"Could not read this image: {error}")

    st.caption(
        "Analysis runs only after you select the button. Images are processed locally "
        "and are not sent to an external service."
    )
    analyze_clicked = st.button(
        "Analyze image",
        type="primary",
        disabled=preview_image is None,
        key="analyze_leaf_button",
    )

    if analyze_clicked and preview_image is not None and upload_digest is not None:
        st.session_state.pop("analysis_result", None)
        try:
            from app.inference import (
                InferenceError,
                InferenceSetupError,
            )
        except (ImportError, OSError) as error:
            st.error("Local inference components or dependencies are unavailable.")
            st.caption(str(error))
        else:
            try:
                engine = _get_inference_engine()
                st.session_state["analysis_result"] = engine.predict(preview_image)
            except InferenceSetupError as error:
                st.error(
                    "The local model could not be initialized. Check the Phase 3 "
                    "checkpoint and configuration."
                )
                st.caption(str(error))
            except InferenceError as error:
                st.error("Local image analysis could not be completed.")
                st.caption(str(error))
            except (ImportError, OSError) as error:
                st.error("Local inference dependencies or model files are unavailable.")
                st.caption(str(error))

    result = st.session_state.get("analysis_result")
    if result is not None and upload_digest is not None:
        _render_analysis_result(result)


@st.cache_resource(show_spinner="Loading the local Phase 3 model...")
def _get_inference_engine():
    from app.inference import load_inference_engine

    return load_inference_engine()


def _render_analysis_result(result) -> None:
    st.divider()
    st.subheader("Prediction")
    st.write(f"**Predicted class:** `{result.predicted_class}`")
    st.metric(
        "Uncalibrated softmax score",
        f"{result.softmax_score:.4f}",
    )
    st.caption(
        "This softmax score is uncalibrated and should not be interpreted as "
        "calibrated confidence."
    )

    st.markdown("**Class-score breakdown**")
    score_rows = [
        f"| `{class_name}` | {score:.4f} |"
        for class_name, score in result.class_scores.items()
    ]
    st.markdown(
        "| Class | Uncalibrated softmax score |\n"
        "| --- | ---: |\n"
        + "\n".join(score_rows)
    )

    original_column, heatmap_column = st.columns(2)
    with original_column:
        st.image(
            result.original_image,
            caption="Original image",
        )
    with heatmap_column:
        st.image(
            result.gradcam_heatmap.detach().cpu().numpy(),
            caption="Grad-CAM attribution",
            clamp=True,
        )
    st.caption(
        "Grad-CAM is a model-attribution visualization, not a lesion segmentation mask."
    )

    st.subheader("Recommendation policy")
    st.json(result.recommendations, expanded=True)


def _render_disease_library() -> None:
    st.markdown('<div class="project-eyebrow">Model label reference</div>', unsafe_allow_html=True)
    st.title("Disease Library")
    st.write(
        "The entries below are the ten tomato class labels used by the project. "
        "They identify model categories and should not be read as a diagnosis."
    )

    left, right = st.columns(2)
    midpoint = (len(TOMATO_CLASSES) + 1) // 2
    with left:
        for class_name in TOMATO_CLASSES[:midpoint]:
            st.markdown(f"- `{class_name}`")
    with right:
        for class_name in TOMATO_CLASSES[midpoint:]:
            st.markdown(f"- `{class_name}`")

    st.divider()
    st.caption(
        "Source verification and disease-specific guidance remain under review. "
        "No treatment recommendations are provided."
    )


def _render_about() -> None:
    st.markdown('<div class="project-eyebrow">Methods and limitations</div>', unsafe_allow_html=True)
    st.title("About")
    st.subheader("Project objectives")
    st.write(
        "The research objective is to explore explainable vision-language and "
        "augmented-reality approaches for plant disease detection and decision "
        "support. These are project aims; the current application does not "
        "implement an augmented-reality experience or validated progression assessment."
    )
    st.subheader("Current methodology")
    st.write(
        "The implemented experimental pipeline includes an EfficientNet-B0 "
        "tomato classifier, class-conditioned Grad-CAM attribution, and "
        "structured vision-language explanation tooling. Recommendations use "
        "a local fail-closed policy; the packaged disease sources are not yet "
        "verified, so disease-specific guidance is withheld."
    )
    st.subheader("Limitations")
    st.markdown(
        """
        - Evaluation uses controlled PlantVillage images; field generalization has not been demonstrated.
        - Validated severity targets and longitudinal progression ground truth are not established.
        - Validated lesion masks have not been established.
        - Grad-CAM is a visual attribution method, not a lesion segmentation mask.
        - Structured explanations are experimental and require human review.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Tomato Disease Research",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _apply_research_theme()

    selected_section = st.radio(
        "Project navigation",
        SECTIONS,
        horizontal=True,
        label_visibility="collapsed",
        key="project_section",
    )
    st.divider()

    page_renderers = {
        "Home": _render_home,
        "Analyze Leaf": _render_analyze_leaf,
        "Disease Library": _render_disease_library,
        "About": _render_about,
    }
    page_renderers[selected_section]()


if __name__ == "__main__":
    main()
