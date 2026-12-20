"""Public-facing Streamlit interface for the tomato disease research project."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import html
from io import BytesIO
from pathlib import Path
import sys
from typing import Any

import streamlit as st
from PIL import Image
from streamlit.errors import StreamlitSecretNotFoundError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROJECT_TITLE = (
    "An Explainable Vision-Language and Augmented Reality Framework for "
    "Early Plant Disease Detection, Progression Assessment and Decision Support"
)

SECTIONS = (
    "Home",
    "Analyze Leaf",
    "Disease Library",
    "Research Dashboard",
    "About",
)
NAVIGATION_ICONS = {
    "Home": "⌂",
    "Analyze Leaf": "◉",
    "Disease Library": "▤",
    "Research Dashboard": "▥",
    "About": "ⓘ",
}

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

COMMON_NAMES = {
    "Tomato___Bacterial_spot": "Bacterial spot",
    "Tomato___Early_blight": "Early blight",
    "Tomato___healthy": "Healthy",
    "Tomato___Late_blight": "Late blight",
    "Tomato___Leaf_Mold": "Leaf mold",
    "Tomato___Septoria_leaf_spot": "Septoria leaf spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider mites",
    "Tomato___Target_Spot": "Target spot",
    "Tomato___Tomato_mosaic_virus": "Tomato mosaic virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato yellow leaf curl virus",
}


def _common_name(class_id: str) -> str:
    """Return a user-facing category label without exposing internal identifiers."""
    known_name = COMMON_NAMES.get(class_id)
    if known_name is not None:
        return known_name
    return "Other project category"


def _apply_research_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --forest: #174D36;
            --tomato: #E45B45;
            --gold: #F2B84B;
            --leaf: #E8F1DF;
            --cream: #FFF8ED;
            --charcoal: #29352E;
            --muted: #65756B;
            --line: #DCE5D8;
            --white: #FFFFFF;
        }
        html, body, [class*="css"] {
            font-family: "Aptos", "Segoe UI", sans-serif;
        }
        .stApp {
            background:
                radial-gradient(ellipse at 2% 5%, rgba(232, 241, 223, .76), transparent 30rem),
                var(--cream);
            color: var(--charcoal);
        }
        [data-testid="stHeader"] { display: none !important; }
        [data-testid="stMain"] .block-container {
            max-width: 1240px;
            padding: .8rem 2rem 3.5rem;
        }
        #MainMenu, [data-testid="stMainMenu"], [data-testid="stDeployButton"] {
            display: none !important;
        }
        h1, h2, h3, p, li, label { color: var(--charcoal); }
        .brand-row {
            align-items: center;
            display: flex;
            gap: .7rem;
            min-height: 3rem;
        }
        .brand-mark {
            align-items: center;
            background: var(--forest);
            border-radius: 12px;
            color: white;
            display: inline-flex;
            font-size: 1.15rem;
            height: 38px;
            justify-content: center;
            width: 38px;
        }
        .brand-name {
            color: var(--forest);
            font-size: 1.02rem;
            font-weight: 780;
            letter-spacing: -.025em;
        }
        .brand-subtitle {
            color: var(--muted);
            font-size: .72rem;
            margin-top: .08rem;
        }
        [data-testid="stRadio"] { margin-top: .1rem; }
        [data-testid="stRadio"] [role="radiogroup"] {
            align-items: center;
            flex-wrap: wrap;
            gap: .36rem;
            justify-content: flex-end;
        }
        [data-testid="stRadio"] [role="radiogroup"] label {
            background: rgba(255, 255, 255, .76);
            border: 1px solid var(--line);
            border-radius: 999px;
            margin: 0;
            padding: .37rem .78rem;
            transition: background-color .18s ease, border-color .18s ease, transform .18s ease;
        }
        [data-testid="stRadio"] [role="radiogroup"] label:hover {
            border-color: #9EB69D;
            transform: translateY(-1px);
        }
        [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
            background: var(--forest);
            border-color: var(--forest);
            box-shadow: 0 4px 12px rgba(23, 77, 54, .12);
        }
        [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {
            color: white;
        }
        [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
            display: none;
        }
        [data-testid="stRadio"] [role="radiogroup"] label p {
            color: var(--forest);
            font-size: .83rem;
            font-weight: 680;
            margin: 0;
            white-space: nowrap;
        }
        [data-testid="stBaseButton-primary"] {
            background: var(--tomato);
            border: 1px solid var(--tomato);
            border-radius: 999px;
            box-shadow: 0 5px 14px rgba(181, 69, 51, .16);
            color: white;
            font-weight: 720;
            min-height: 2.8rem;
            transition: background-color .18s ease, box-shadow .18s ease, transform .18s ease;
        }
        [data-testid="stBaseButton-primary"]:hover {
            background: #CF4E3A;
            border-color: #CF4E3A;
            box-shadow: 0 8px 18px rgba(181, 69, 51, .2);
            color: white;
            transform: translateY(-1px);
        }
        [data-testid="stFileUploader"] {
            background: #FAFCF8;
            border: 1px dashed #98B096;
            border-radius: 16px;
            padding: .6rem;
        }
        [data-testid="stImage"] img {
            border: 1px solid rgba(23, 77, 54, .12);
            border-radius: 16px;
            max-width: 100%;
        }
        .eyebrow {
            color: var(--forest);
            font-size: .72rem;
            font-weight: 780;
            letter-spacing: .13em;
            margin-bottom: .48rem;
            text-transform: uppercase;
        }
        .page-title {
            color: var(--forest);
            font-size: clamp(1.9rem, 3.4vw, 2.8rem);
            font-weight: 760;
            letter-spacing: -.045em;
            line-height: 1.08;
            margin: .15rem 0 .65rem;
        }
        .page-intro {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.65;
            margin: 0 0 1.35rem;
            max-width: 800px;
        }
        .hero-shell {
            background: linear-gradient(125deg, #F1F6ED 0%, #FFF8ED 68%, #FFF2E5 100%);
            border: 1px solid #DCE7D8;
            border-radius: 26px;
            box-shadow: 0 12px 30px rgba(35, 67, 45, .07);
            overflow: hidden;
            padding: clamp(1.1rem, 3vw, 2rem);
        }
        .hero-copy { padding: .35rem .2rem .25rem 0; }
        .hero-title {
            color: var(--forest);
            font-size: clamp(2.15rem, 4vw, 3.5rem);
            font-weight: 770;
            letter-spacing: -.055em;
            line-height: 1.02;
            margin: .55rem 0 .85rem;
            max-width: 620px;
        }
        .hero-description {
            color: #53665A;
            font-size: 1.02rem;
            line-height: 1.65;
            margin: 0 0 .95rem;
            max-width: 590px;
        }
        .hero-project {
            border-left: 3px solid var(--gold);
            color: var(--muted);
            font-size: .78rem;
            line-height: 1.5;
            margin: .8rem 0 1.05rem;
            padding-left: .7rem;
        }
        .hero-art {
            align-items: center;
            background: #E6F0DF;
            border: 1px solid #D4E3CC;
            border-radius: 22px;
            display: flex;
            justify-content: center;
            min-height: 285px;
            overflow: hidden;
            padding: .5rem;
            position: relative;
        }
        .hero-art svg { height: auto; max-height: 315px; max-width: 100%; width: 100%; }
        .section-heading {
            color: var(--forest);
            font-size: clamp(1.35rem, 2vw, 1.75rem);
            font-weight: 740;
            letter-spacing: -.025em;
            line-height: 1.2;
            margin: .3rem 0 .4rem;
        }
        .section-copy {
            color: var(--muted);
            font-size: .92rem;
            line-height: 1.6;
            margin: 0 0 .9rem;
        }
        .feature-card, .info-card, .library-card {
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 18px;
            box-shadow: 0 6px 18px rgba(31, 63, 45, .045);
            height: 100%;
            transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
        }
        .feature-card:hover, .info-card:hover, .library-card:hover {
            border-color: #B5C9B2;
            box-shadow: 0 12px 24px rgba(31, 63, 45, .09);
            transform: translateY(-2px);
        }
        .feature-card {
            border-top: 4px solid var(--forest);
            min-height: 165px;
            padding: 1rem 1.05rem;
        }
        .feature-card.tomato { background: #FFF5F0; border-top-color: var(--tomato); }
        .feature-card.gold { background: #FFFAF0; border-top-color: var(--gold); }
        .feature-card.leaf { background: #F6FAF3; border-top-color: #7FA275; }
        .feature-card.forest { background: #F3F7F1; border-top-color: var(--forest); }
        .feature-number {
            color: var(--tomato);
            font-size: .69rem;
            font-weight: 800;
            letter-spacing: .1em;
            margin-bottom: .55rem;
            text-transform: uppercase;
        }
        .feature-card h3, .info-card h3 {
            color: var(--charcoal);
            font-size: 1.02rem;
            line-height: 1.25;
            margin: 0 0 .42rem;
        }
        .feature-card p, .info-card p {
            color: var(--muted);
            font-size: .86rem;
            line-height: 1.55;
            margin: 0;
        }
        .surface {
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 20px;
            box-shadow: 0 8px 22px rgba(31, 63, 45, .05);
            padding: 1.1rem 1.2rem;
        }
        .upload-title {
            color: var(--forest);
            font-size: 1.12rem;
            font-weight: 730;
            margin: 0 0 .35rem;
        }
        .upload-copy, .muted-copy {
            color: var(--muted);
            font-size: .86rem;
            line-height: 1.55;
        }
        .preview-placeholder {
            align-items: center;
            background: #F5F8F2;
            border: 1px dashed #BDD0B9;
            border-radius: 16px;
            color: var(--muted);
            display: flex;
            justify-content: center;
            min-height: 220px;
            padding: 1rem;
            text-align: center;
        }
        .analysis-result { animation: rise-in .35s ease-out both; }
        @keyframes rise-in {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .match-card {
            background: linear-gradient(110deg, #EEF5E9 0%, #FFF8ED 100%);
            border: 1px solid #D5E3D0;
            border-left: 5px solid var(--tomato);
            border-radius: 20px;
            margin: .35rem 0 .85rem;
            padding: 1.1rem 1.2rem;
        }
        .match-label {
            color: #A54837;
            font-size: .71rem;
            font-weight: 800;
            letter-spacing: .11em;
            text-transform: uppercase;
        }
        .match-name {
            color: var(--forest);
            font-size: clamp(1.45rem, 2.6vw, 2rem);
            font-weight: 760;
            letter-spacing: -.035em;
            line-height: 1.15;
            margin: .3rem 0 .45rem;
        }
        .match-copy {
            color: #526459;
            font-size: .92rem;
            line-height: 1.55;
            margin: 0;
        }
        .caution-note {
            background: #FFF6E5;
            border: 1px solid #F0DDAF;
            border-radius: 13px;
            color: #624E28;
            font-size: .84rem;
            line-height: 1.5;
            margin: .65rem 0 1.2rem;
            padding: .75rem .9rem;
        }
        .research-table-wrap {
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 13px;
            margin: .5rem 0 1rem;
            overflow-x: auto;
        }
        .research-table {
            border-collapse: collapse;
            color: var(--charcoal);
            font-size: .84rem;
            min-width: 620px;
            width: 100%;
        }
        .research-table th, .research-table td {
            border-bottom: 1px solid #E8EEE5;
            padding: .62rem .7rem;
            text-align: left;
        }
        .research-table thead th {
            background: var(--leaf);
            color: var(--forest);
            font-weight: 720;
        }
        .research-table tbody tr:nth-child(even) { background: #FAFCF8; }
        .research-table tbody th {
            background: var(--leaf);
            color: var(--forest);
            font-weight: 680;
        }
        .research-bars {
            display: grid;
            gap: .38rem;
            margin: .55rem 0 1rem;
        }
        .research-bar-row {
            align-items: center;
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 12px;
            display: grid;
            gap: .7rem;
            grid-template-columns: minmax(170px, 1.05fr) minmax(100px, 2fr) 4.2rem;
            padding: .48rem .7rem;
        }
        .research-bar-label {
            color: var(--charcoal);
            font-size: .82rem;
            line-height: 1.3;
        }
        .research-bar-track {
            background: #EEF3EA;
            border-radius: 99px;
            height: 11px;
            overflow: hidden;
        }
        .research-bar-fill {
            border-radius: inherit;
            display: block;
            height: 100%;
        }
        .research-bar-value {
            color: var(--forest);
            font-size: .8rem;
            font-variant-numeric: tabular-nums;
            font-weight: 700;
            text-align: right;
        }
        .matrix-table { min-width: 1120px; table-layout: fixed; }
        .matrix-table th, .matrix-table td {
            min-width: 78px;
            text-align: center;
        }
        .matrix-table th:first-child {
            left: 0;
            min-width: 200px;
            position: sticky;
            text-align: left;
            z-index: 1;
        }
        .panel-title {
            color: var(--forest);
            font-size: 1.08rem;
            font-weight: 740;
            margin: .2rem 0 .28rem;
        }
        .score-explanation {
            color: var(--muted);
            font-size: .86rem;
            line-height: 1.55;
            margin-bottom: .75rem;
        }
        .score-panel {
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: .6rem 1rem;
        }
        .score-row {
            align-items: center;
            border-bottom: 1px solid #EEF1EB;
            display: grid;
            gap: .8rem;
            grid-template-columns: minmax(150px, 1.2fr) minmax(90px, 2fr) 58px;
            padding: .54rem 0;
        }
        .score-row:last-child { border-bottom: 0; }
        .score-name {
            color: var(--charcoal);
            font-size: .82rem;
            line-height: 1.25;
            overflow-wrap: anywhere;
        }
        .score-track {
            background: #EDF2E9;
            border-radius: 999px;
            height: 9px;
            overflow: hidden;
        }
        .score-fill {
            background: #4F8162;
            border-radius: 999px;
            height: 100%;
        }
        .score-fill.is-predicted { background: var(--tomato); }
        .score-value {
            color: var(--forest);
            font-size: .81rem;
            font-variant-numeric: tabular-nums;
            font-weight: 720;
            text-align: right;
        }
        .image-panel-title {
            color: var(--forest);
            font-size: .95rem;
            font-weight: 730;
            margin-bottom: .65rem;
        }
        .attribution-note {
            background: #F0F5EC;
            border-radius: 12px;
            color: #526459;
            font-size: .83rem;
            line-height: 1.55;
            margin: .65rem 0 1.1rem;
            padding: .75rem .9rem;
        }
        .policy-withheld {
            background: #FFF8E9;
            border: 1px solid #F0DDAF;
            border-left: 4px solid var(--gold);
            border-radius: 18px;
            padding: 1rem 1.1rem;
        }
        .policy-available {
            background: #F2F7EF;
            border: 1px solid #D4E3CE;
            border-left: 4px solid #65936B;
            border-radius: 18px;
            padding: 1rem 1.1rem;
        }
        .policy-card-title {
            color: var(--forest);
            font-size: 1.03rem;
            font-weight: 740;
            margin: 0 0 .38rem;
        }
        .policy-copy {
            color: #5B6250;
            font-size: .87rem;
            line-height: 1.55;
            margin: 0;
        }
        .recommendation-item {
            background: var(--white);
            border: 1px solid #DFE8DA;
            border-radius: 15px;
            margin-top: .65rem;
            padding: .85rem 1rem;
        }
        .library-card {
            border-top: 4px solid var(--forest);
            margin-bottom: .9rem;
            padding: 1rem 1.05rem;
        }
        .library-card.tomato { border-top-color: var(--tomato); }
        .library-card.gold { border-top-color: var(--gold); }
        .library-card h3 {
            color: var(--forest);
            font-size: 1rem;
            line-height: 1.28;
            margin: .55rem 0 .45rem;
        }
        .library-status {
            background: #FFF4DB;
            border-radius: 999px;
            color: #73551E;
            display: inline-block;
            font-size: .68rem;
            font-weight: 740;
            padding: .26rem .55rem;
        }
        .library-copy {
            color: var(--muted);
            font-size: .82rem;
            line-height: 1.5;
            margin: 0;
        }
        .info-card {
            border-left: 4px solid var(--forest);
            min-height: 145px;
            padding: 1rem 1.1rem;
        }
        .info-card.tomato { border-left-color: var(--tomato); }
        .info-card.gold { border-left-color: var(--gold); }
        .info-card.leaf { border-left-color: #7FA275; }
        .info-status {
            color: #A54837;
            font-size: .68rem;
            font-weight: 790;
            letter-spacing: .09em;
            margin-bottom: .5rem;
            text-transform: uppercase;
        }
        .limitation-panel {
            background: #F5F2E8;
            border: 1px solid #E8DFC8;
            border-radius: 18px;
            padding: 1rem 1.2rem;
        }
        .limitation-panel li {
            color: #526057;
            font-size: .88rem;
            line-height: 1.55;
            margin: .32rem 0;
        }
        hr { border-color: var(--line); margin: 1.2rem 0; }
        @media (max-width: 760px) {
            [data-testid="stMain"] .block-container { padding: .55rem 1rem 2.5rem; }
            [data-testid="stRadio"] [role="radiogroup"] { justify-content: flex-start; }
            [data-testid="stRadio"] [role="radiogroup"] label { padding: .32rem .58rem; }
            .hero-art { min-height: 220px; }
            .score-row {
                gap: .5rem;
                grid-template-columns: minmax(110px, 1.2fr) minmax(50px, 1fr) 48px;
            }
        }
        @media (max-width: 640px) {
            .research-bar-row {
                gap: .25rem .55rem;
                grid-template-columns: minmax(0, 1fr) 4.2rem;
                padding: .5rem .62rem;
            }
            .research-bar-track { grid-column: 1 / -1; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *:before, *:after {
                animation-duration: .01ms !important;
                scroll-behavior: auto !important;
                transition-duration: .01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


BOTANICAL_ILLUSTRATION = """
<svg viewBox="0 0 560 390" role="img" aria-label="Illustration of a tomato plant">
  <circle cx="414" cy="93" r="63" fill="#F2B84B" opacity=".58"/>
  <path d="M94 331H470" stroke="#174D36" stroke-width="3" stroke-linecap="round" opacity=".25"/>
  <path d="M282 325C277 270 292 211 277 151C272 127 262 108 249 89"
        fill="none" stroke="#174D36" stroke-width="10" stroke-linecap="round"/>
  <path d="M281 272C234 248 199 246 162 251M282 219C330 197 370 196 408 204M274 169C233 147 207 126 191 98"
        fill="none" stroke="#174D36" stroke-width="6" stroke-linecap="round"/>
  <path d="M160 252C120 222 104 185 108 151C144 158 173 182 181 217C176 233 169 244 160 252Z"
        fill="#5F9160"/>
  <path d="M178 219C179 181 196 148 228 129C239 164 232 197 207 222C196 224 186 223 178 219Z"
        fill="#83A96E"/>
  <path d="M407 204C438 175 476 166 511 174C498 208 470 230 435 234C423 226 414 216 407 204Z"
        fill="#6F9C63"/>
  <path d="M344 200C349 164 371 137 405 124C408 161 394 191 364 210C356 208 349 205 344 200Z"
        fill="#91B77D"/>
  <path d="M248 90C218 64 207 33 215 5C247 22 266 48 267 79C261 84 255 88 248 90Z"
        fill="#6F9C63"/>
  <path d="M180 217L128 168M203 211L222 150M431 215L488 187M363 198L390 143M251 77L229 31"
        fill="none" stroke="#174D36" stroke-width="2.5" stroke-linecap="round" opacity=".55"/>
  <path d="M231 250C231 226 249 209 273 209C297 209 315 226 315 250V277H231V250Z"
        fill="#E45B45"/>
  <path d="M262 211L273 195L284 211M273 196L257 202M273 196L290 202"
        fill="none" stroke="#174D36" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M366 177C366 157 381 143 401 143C421 143 436 157 436 177V199H366V177Z"
        fill="#E45B45"/>
  <path d="M393 145L401 133L410 145M401 133L389 138M401 133L414 138"
        fill="none" stroke="#174D36" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M114 306C142 286 169 285 194 297C176 321 149 330 121 322Z"
        fill="#D9E7CF"/>
  <path d="M377 307C403 285 432 284 458 296C440 320 413 330 385 322Z"
        fill="#D9E7CF"/>
</svg>
"""


def _navigate_to_analyze() -> None:
    st.session_state["project_section"] = "Analyze Leaf"


def _render_home() -> None:
    with st.container(border=True):
        hero_copy, hero_art = st.columns([1.15, .85], gap="large")
        with hero_copy:
            st.markdown(
                '<div class="hero-copy">'
                '<div class="eyebrow">Tomato plant science · UROP research</div>'
                '<h1 class="hero-title">A clearer first look at tomato leaf health.</h1>'
                '<p class="hero-description">Upload a tomato-leaf photo to see which '
                'project category a research model matches most closely, along with a '
                'visualization of what influenced its result.</p>'
                '<p class="hero-project">An experimental research tool — not a confirmed '
                'diagnosis. Current evaluation uses controlled PlantVillage images.</p>'
                f'<p class="hero-project">{html.escape(PROJECT_TITLE)}</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Start a leaf analysis",
                key="home_analyze_cta",
                type="primary",
                on_click=_navigate_to_analyze,
            )
        with hero_art:
            st.markdown(
                f'<div class="hero-art">{BOTANICAL_ILLUSTRATION}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<h2 class="section-heading">What you can explore</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">A guided introduction to the research workflow, '
        'with each result presented alongside its limits.</p>',
        unsafe_allow_html=True,
    )
    features = (
        ("01 · Image classification", "Possible category match", "The model compares a photo with ten tomato-leaf categories.", "leaf"),
        ("02 · Visual explanation", "See what influenced the result", "A Grad-CAM view highlights image regions used by the model; it is not a lesion outline.", "tomato"),
        ("03 · Disease information", "Browse project labels", "Read the class names and see where information is still under source review.", "gold"),
        ("04 · Research decision support", "Advice only when evidence allows", "The local policy withholds guidance when verified evidence is not available.", "forest"),
    )
    columns = st.columns(4, gap="medium")
    for column, (number, title, description, tone) in zip(columns, features):
        with column:
            st.markdown(
                f'<article class="feature-card {tone}">'
                f'<div class="feature-number">{number}</div>'
                f'<h3>{title}</h3><p>{description}</p>'
                '</article>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="caution-note">AI-assisted research results can be wrong. '
        'They are not a substitute for expert assessment of a plant.</div>',
        unsafe_allow_html=True,
    )


def _render_analyze_leaf() -> None:
    st.markdown('<div class="eyebrow">Guided image analysis</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Analyze a tomato leaf</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-intro">Add a clear photo, check the preview, then choose Analyze. '
        'Your image is processed by the app’s local model and is not saved to disk by this app.</p>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        upload_column, preview_column = st.columns([1, 1], gap="large")
        with upload_column:
            st.markdown('<div class="upload-title">Upload a photo of your tomato leaf.</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="upload-copy">Choose a JPG, JPEG, or PNG image. A single leaf '
                'with clear focus is easiest to review. The image stays in memory while '
                'this page is open.</p>',
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Choose a leaf photo",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=False,
                key="leaf_image_upload",
                label_visibility="collapsed",
            )

        uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
        upload_digest = sha256(uploaded_bytes).hexdigest() if uploaded_bytes else None
        if st.session_state.get("_analysis_upload_digest") != upload_digest:
            st.session_state.pop("analysis_result", None)
            st.session_state["_analysis_upload_digest"] = upload_digest

        preview_image = None
        image_error = False
        with preview_column:
            st.markdown('<div class="upload-title">Photo preview</div>', unsafe_allow_html=True)
            if uploaded_bytes:
                try:
                    with Image.open(BytesIO(uploaded_bytes)) as uploaded_image:
                        if uploaded_image.format not in {"JPEG", "PNG"}:
                            raise ValueError("Unsupported image format")
                        uploaded_image.load()
                        preview_image = uploaded_image.convert("RGB")
                    st.image(preview_image, caption="Your uploaded leaf")
                except (Image.DecompressionBombError, OSError, ValueError):
                    image_error = True
                    st.warning("We couldn’t open that photo. Try a clear JPG, JPEG, or PNG image.")
            else:
                st.markdown(
                    '<div class="preview-placeholder">Your image will appear here before analysis.</div>',
                    unsafe_allow_html=True,
                )

        analyze_clicked = st.button(
            "Analyze leaf image",
            type="primary",
            disabled=preview_image is None,
            key="analyze_leaf_button",
        )
        if not uploaded_bytes:
            st.caption("Supported formats: JPG, JPEG, PNG.")
        if image_error:
            st.caption("The upload was not analyzed. Please select a different image.")

    if analyze_clicked and preview_image is not None and upload_digest is not None:
        st.session_state.pop("analysis_result", None)
        try:
            from app.checkpoint_source import CheckpointSourceError
            from app.inference import InferenceError, InferenceSetupError
        except (ImportError, OSError):
            st.error("The local analysis components are unavailable. Please try again later.")
        else:
            try:
                with st.spinner("Looking at the leaf image…"):
                    engine = _get_inference_engine()
                    st.session_state["analysis_result"] = engine.predict(preview_image)
            except CheckpointSourceError:
                st.error(
                    "The Phase 3 model checkpoint is not available to this deployment. "
                    "Configure a secure checkpoint path or HTTPS artifact in Streamlit "
                    "secrets; no analysis was completed."
                )
            except InferenceSetupError:
                st.error(
                    "The local Phase 3 model could not be loaded. Check the checkpoint, "
                    "configuration, and official class-split files; no analysis was completed."
                )
            except InferenceError:
                st.error(
                    "We couldn’t complete the analysis for this photo. Try another "
                    "clear leaf image."
                )
            except (ImportError, OSError):
                st.error(
                    "A local analysis dependency or model file is unavailable. "
                    "Please try again later."
                )

    result = st.session_state.get("analysis_result")
    if result is not None and upload_digest is not None:
        _render_analysis_result(result)


@st.cache_resource(show_spinner="Preparing the local research model…")
def _get_inference_engine():
    from app.checkpoint_source import resolve_checkpoint_path
    from app.inference import load_inference_engine

    try:
        checkpoint_path = resolve_checkpoint_path(st.secrets, PROJECT_ROOT)
    except StreamlitSecretNotFoundError:
        checkpoint_path = resolve_checkpoint_path({}, PROJECT_ROOT)
    return load_inference_engine(checkpoint_path=checkpoint_path)


def _render_analysis_result(result: Any) -> None:
    predicted_name = _common_name(result.predicted_class)
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Your analysis</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="page-title">Your leaf analysis</h2>', unsafe_allow_html=True)
    st.markdown(
        '<div class="match-card analysis-result">'
        '<div class="match-label">Possible match</div>'
        f'<div class="match-name">{html.escape(predicted_name)}</div>'
        f'<p class="match-copy">Based on the image, the AI model found the closest '
        f'match in its {html.escape(predicted_name)} category.</p>'
        f'<p class="match-copy"><b>Model score for this category:</b> '
        f'{float(result.softmax_score):.1%} (uncalibrated)</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="caution-note">This is an experimental AI-assisted result, not a '
        'confirmed diagnosis. A model can make mistakes, especially on photos unlike '
        'the controlled images used in research.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<h3 class="panel-title">How the model scored each category</h3>', unsafe_allow_html=True)
    st.markdown(
        '<p class="score-explanation">These values show how the model distributed its '
        'scores across the ten categories. They are not calibrated probabilities or a '
        'measure of diagnostic certainty.</p>',
        unsafe_allow_html=True,
    )
    score_rows = []
    for class_id, raw_score in result.class_scores.items():
        score = float(raw_score)
        score_percent = score * 100
        fill_class = "score-fill is-predicted" if class_id == result.predicted_class else "score-fill"
        score_rows.append(
            '<div class="score-row">'
            f'<span class="score-name">{html.escape(_common_name(class_id))}</span>'
            f'<div class="score-track"><div class="{fill_class}" '
            f'style="width:{score_percent:.2f}%"></div></div>'
            f'<span class="score-value">{score:.1%}</span>'
            '</div>'
        )
    st.markdown(
        '<div class="score-panel">' + "".join(score_rows) + '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<br>', unsafe_allow_html=True)
    st.markdown('<h3 class="panel-title">What influenced the AI result</h3>', unsafe_allow_html=True)
    original_column, heatmap_column = st.columns(2, gap="medium")
    with original_column:
        with st.container(border=True):
            st.markdown('<div class="image-panel-title">Your uploaded leaf</div>', unsafe_allow_html=True)
            st.image(result.original_image)
    with heatmap_column:
        with st.container(border=True):
            st.markdown('<div class="image-panel-title">What influenced the AI result</div>', unsafe_allow_html=True)
            st.image(
                result.gradcam_heatmap.detach().cpu().numpy(),
                caption="Model attribution",
                clamp=True,
            )
    st.markdown(
        '<div class="attribution-note">The highlighted regions show which parts of the '
        'image influenced the model’s prediction. They do not identify or measure '
        'disease lesions.</div>',
        unsafe_allow_html=True,
    )

    _render_recommendations(result.recommendations)
    st.markdown('</div>', unsafe_allow_html=True)


WITHHELD_MESSAGES = {
    "no_verified_source": (
        "Management advice is not available yet",
        "Our current research database does not contain verified management guidance "
        "for this result. We do not want to suggest an unverified treatment.",
    ),
    "no_matching_record": (
        "Management advice is not available yet",
        "Our research database does not have a matching information record for this "
        "result. We will not suggest treatment without verified information.",
    ),
    "no_sufficient_relevant_guidance": (
        "Management advice is not available yet",
        "The database does not contain verified guidance that meets the evidence "
        "requirements for this result.",
    ),
    "contradictory_evidence": (
        "Management advice is being withheld",
        "The available evidence is conflicting, so the research policy does not "
        "provide management advice.",
    ),
    "restricted_guidance": (
        "Management advice is not available",
        "Some information did not meet the policy requirements for public guidance, "
        "so it has been withheld.",
    ),
    "healthy_class": (
        "No management advice is shown for this result",
        "The closest model category was Healthy. This is not a confirmed assessment "
        "of plant health, and no treatment advice is provided.",
    ),
}


def _recommendation_message(
    status: str,
    reason: str,
) -> tuple[str, str, bool]:
    if status == "available_verified_source":
        return (
            "Verified guidance is available",
            "The items below are returned by the existing research evidence policy.",
            True,
        )
    heading, explanation = WITHHELD_MESSAGES.get(
        reason,
        (
            "Management advice is not available yet",
            "The research policy did not find evidence that meets its requirements, "
            "so no management advice is provided.",
        ),
    )
    return heading, explanation, False


def _render_recommendations(recommendations: Mapping[str, Any]) -> None:
    status = recommendations.get("status", "")
    reason = recommendations.get("withheld_reason", "")
    heading, explanation, available = _recommendation_message(
        str(status),
        str(reason),
    )
    card_class = "policy-available" if available else "policy-withheld"
    st.markdown('<br>', unsafe_allow_html=True)
    st.markdown('<h3 class="panel-title">Research-based decision support</h3>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="{card_class}">'
        f'<h4 class="policy-card-title">{html.escape(heading)}</h4>'
        f'<p class="policy-copy">{html.escape(explanation)}</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    if not available:
        return

    items = recommendations.get("items", [])
    rendered_items = 0
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, Mapping):
                continue
            statement = item.get("statement")
            if not isinstance(statement, str) or not statement:
                continue
            with st.container(border=True):
                st.markdown(statement)
                sources = item.get("sources", [])
                if isinstance(sources, list):
                    for source in sources:
                        if not isinstance(source, Mapping):
                            continue
                        title = source.get("title")
                        organization = source.get("organization")
                        if isinstance(title, str) and title:
                            source_label = f"Source: {title}"
                            if isinstance(organization, str) and organization:
                                source_label += f" · {organization}"
                            st.caption(source_label)
            rendered_items += 1
    if rendered_items == 0:
        st.info("The policy did not return any guidance items for display.")


def _render_disease_library() -> None:
    st.markdown('<div class="eyebrow">Explore the project categories</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Tomato disease library</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-intro">These are the ten labels used by the research model. '
        'They describe model categories, not a diagnosis of a plant.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="caution-note">Disease-specific notes and sources are still under '
        'verification. To avoid presenting unreviewed claims as facts, this library '
        'currently shows category names only.</div>',
        unsafe_allow_html=True,
    )
    tones = ("", "tomato", "gold")
    for row_start in range(0, len(TOMATO_CLASSES), 3):
        columns = st.columns(3, gap="medium")
        for column, class_index in zip(
            columns,
            range(row_start, min(row_start + 3, len(TOMATO_CLASSES))),
        ):
            class_name = _common_name(TOMATO_CLASSES[class_index])
            with column:
                st.markdown(
                    f'<article class="library-card {tones[class_index % len(tones)]}">'
                    '<span class="library-status">Research information under review</span>'
                    f'<h3>{html.escape(class_name)}</h3>'
                    '<p class="library-copy">No verified disease-specific information '
                    'is available for public display yet.</p>'
                    '</article>',
                    unsafe_allow_html=True,
                )


def _render_about() -> None:
    st.markdown('<div class="eyebrow">Project purpose and current status</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">About this research</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-intro">This UROP project explores how image classification, '
        'visual attribution, language models, and evidence checks might support earlier '
        'plant-health research. The current website is an experiment, not a field-ready '
        'diagnostic service.</p>',
        unsafe_allow_html=True,
    )

    st.markdown('<h2 class="section-heading">What is in the current application</h2>', unsafe_allow_html=True)
    components = (
        ("In use", "Image classification", "An EfficientNet-B0 research baseline compares an uploaded photo with ten tomato categories.", ""),
        ("In use", "Grad-CAM visual attribution", "Highlights image regions that influenced the class result; it does not outline or measure lesions.", "tomato"),
        ("Backend capability · not used on this page", "Structured VLM explanations", "A schema-validated explanation backend exists for research experiments. This website does not call Gemini or an external API.", "gold"),
        ("In use · fail-closed", "Knowledge-based decision support", "A local policy checks evidence before showing guidance. With the current unverified sources, advice is withheld.", "leaf"),
    )
    for row_start in (0, 2):
        columns = st.columns(2, gap="medium")
        for column, (status, title, description, tone) in zip(
            columns,
            components[row_start:row_start + 2],
        ):
            with column:
                st.markdown(
                    f'<article class="info-card {tone}">'
                    f'<div class="info-status">{status}</div>'
                    f'<h3>{title}</h3><p>{description}</p>'
                    '</article>',
                    unsafe_allow_html=True,
                )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<h2 class="section-heading">What this research does not establish</h2>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="limitation-panel">
        <ul>
          <li>Images come from the controlled PlantVillage dataset; field generalization has not been demonstrated.</li>
          <li>Validated severity targets and longitudinal progression ground truth are not established.</li>
          <li>There are no validated lesion masks. Grad-CAM is model attribution, not lesion segmentation.</li>
          <li>Augmented-reality experiences, severity assessment, and progression tracking are future work.</li>
          <li>Language-model explanations are experimental and are not enabled in this interface.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_research_dashboard_data():
    from app.research_data import load_research_dashboard_data

    return load_research_dashboard_data(PROJECT_ROOT)


def _show_artifact_unavailable(artifact: Any, label: str) -> bool:
    if artifact.available:
        return False
    st.info(f"{label}: Not available. {artifact.error or 'The report could not be loaded.'}")
    return True


def _render_research_table(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    table_class: str = "",
) -> None:
    header_html = "".join(f"<th>{html.escape(label)}</th>" for label in headers)
    body_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    st.markdown(
        '<div class="research-table-wrap">'
        f'<table class="research-table {table_class}"><thead><tr>{header_html}</tr></thead>'
        f"<tbody>{body_html}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _render_research_bar_chart(
    labels: list[str],
    values: list[int],
    color: str,
) -> None:
    maximum = max(values, default=0) or 1
    bars = []
    for label, value in zip(labels, values):
        percentage = value / maximum * 100
        safe_label = html.escape(label)
        bars.append(
            f'<div class="research-bar-row" role="listitem" '
            f'aria-label="{safe_label}: {value:,} images">'
            f'<span class="research-bar-label">{safe_label}</span>'
            '<span class="research-bar-track" aria-hidden="true">'
            f'<span class="research-bar-fill" style="width:{percentage:.2f}%;'
            f'background:{color}"></span></span>'
            f'<span class="research-bar-value">{value:,}</span></div>'
        )
    st.markdown(
        '<div class="research-bars" role="list" aria-label="Class distribution">'
        f"{''.join(bars)}</div>",
        unsafe_allow_html=True,
    )


def _render_confusion_matrix(
    class_names: list[str],
    matrix: list[list[int]],
) -> None:
    max_count = max((value for row in matrix for value in row), default=0)
    header_html = "<th>Actual \\ Predicted</th>" + "".join(
        f"<th>{html.escape(class_name)}</th>" for class_name in class_names
    )
    body_rows: list[str] = []
    for class_name, row in zip(class_names, matrix):
        cells = []
        for value in row:
            opacity = 0.04 + (0.50 * value / max_count) if max_count else 0.04
            cells.append(
                f'<td style="background-color:rgba(23,77,54,{opacity:.3f})">'
                f"{value:,}</td>"
            )
        body_rows.append(
            f"<tr><th>{html.escape(class_name)}</th>{''.join(cells)}</tr>"
        )
    st.markdown(
        '<div class="research-table-wrap">'
        '<table class="research-table matrix-table"><thead><tr>'
        f"{header_html}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _render_research_dashboard() -> None:
    from app.research_data import ResearchDashboardData

    st.markdown('<div class="eyebrow">Evidence from saved project reports</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Research Dashboard</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-intro">A read-only view of the project’s documented dataset, '
        'model evaluation, explainability sample, and evidence audit. Opening this page '
        'does not run image analysis or load the model.</p>',
        unsafe_allow_html=True,
    )

    dashboard: ResearchDashboardData = _load_research_dashboard_data()

    st.markdown('<h2 class="section-heading">Dataset overview</h2>', unsafe_allow_html=True)
    st.caption(
        "Controlled PlantVillage tomato images. These dataset results do not represent "
        "farmer-field conditions or establish real-world performance."
    )
    if not _show_artifact_unavailable(dashboard.dataset, "Dataset report"):
        dataset = dashboard.dataset.data
        classes = dataset["classes"]
        counts = [item["count"] for item in classes]
        common_labels = [_common_name(item["class_id"]) for item in classes]
        ratio = max(counts) / min(counts)
        largest = classes[counts.index(max(counts))]
        smallest = classes[counts.index(min(counts))]
        metric_columns = st.columns(4)
        metric_columns[0].metric("Tomato images", f"{dataset['total_images']:,}")
        metric_columns[1].metric("Categories", str(dataset["class_count"]))
        metric_columns[2].metric("Largest / smallest class", f"{ratio:.2f}×")
        metric_columns[3].metric(
            "Image size",
            f"{dataset['width']} × {dataset['height']}",
        )
        st.caption(
            f"Largest category: {_common_name(largest['class_id'])} "
            f"({largest['count']:,}); smallest: {_common_name(smallest['class_id'])} "
            f"({smallest['count']:,}). The ratio is calculated from the reported class counts."
        )
        _render_research_bar_chart(common_labels, counts, "#174D36")

        with st.expander("Dataset split and duplicate-audit details", expanded=False):
            if not _show_artifact_unavailable(dashboard.splits, "Split report"):
                split_data = dashboard.splits.data
                split_columns = st.columns(3)
                for column, split_name in zip(
                    split_columns,
                    ("train", "validation", "test"),
                ):
                    column.metric(
                        f"{split_name.title()} images",
                        f"{split_data['counts'][split_name]:,}",
                    )
                st.caption(
                    "The saved report records "
                    f"{'confirmed' if split_data['stratification_confirmed'] else 'unconfirmed'} "
                    "stratification and "
                    f"{'zero' if split_data['zero_image_overlap'] else 'some'} "
                    "overlap between image splits."
                )
            duplicate_columns = st.columns(3)
            duplicate_columns[0].metric(
                "Exact duplicate groups",
                str(dataset["exact_duplicate_groups"]),
            )
            duplicate_columns[1].metric(
                "Images in exact-duplicate groups",
                str(dataset["images_in_exact_duplicate_groups"]),
            )
            duplicate_columns[2].metric(
                "Near-duplicate candidate pairs",
                str(dataset["near_duplicate_candidate_pairs"]),
            )
            st.caption(
                f"{dataset['cross_class_pairs_reviewed_different']} cross-class candidate "
                "pairs were manually reviewed as visually different. Near duplicates "
                "were not automatically removed."
            )
    else:
        with st.expander("Dataset split and duplicate-audit details", expanded=False):
            _show_artifact_unavailable(dashboard.splits, "Split report")

    st.markdown('<h2 class="section-heading">Phase 3 · EfficientNet-B0 evaluation</h2>', unsafe_allow_html=True)
    if not _show_artifact_unavailable(dashboard.baseline, "Phase 3 full-test evaluation"):
        baseline = dashboard.baseline.data
        metrics = baseline["metrics"]
        st.caption(
            f"Full official test-split evaluation · {baseline['test_sample_count']:,} images. "
            "These are results on controlled PlantVillage data, not field performance."
        )
        metric_columns = st.columns(4)
        for column, label, key in zip(
            metric_columns,
            ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
            ("accuracy", "macro_precision", "macro_recall", "macro_f1"),
        ):
            column.metric(label, f"{metrics[key] * 100:.2f}%")
        per_class_rows = [
            (
                _common_name(class_id),
                f"{item['precision']:.3f}",
                f"{item['recall']:.3f}",
                f"{item['f1']:.3f}",
                f"{item['support']:,}",
            )
            for class_id, item in baseline["per_class"].items()
        ]
        with st.expander("Class-wise results and confusion matrix", expanded=False):
            _render_research_table(
                ("Category", "Precision", "Recall", "F1-score", "Test images"),
                per_class_rows,
            )
            st.markdown("**Confusion matrix**")
            st.caption("Rows are the actual categories; columns are the model’s predicted categories.")
            readable_classes = [_common_name(class_id) for class_id in baseline["class_names"]]
            _render_confusion_matrix(readable_classes, baseline["confusion_matrix"])
    else:
        st.caption("No metric is inferred from checkpoint metadata when this evaluation report is unavailable.")

    st.markdown('<h2 class="section-heading">Phase 8 · Grad-CAM evidence</h2>', unsafe_allow_html=True)
    if not _show_artifact_unavailable(dashboard.gradcam, "Grad-CAM evaluation"):
        gradcam = dashboard.gradcam.data
        st.info("Balanced 50-image research sample — not full-test evaluation.")
        sample_columns = st.columns(3)
        sample_columns[0].metric("Evaluated images", str(gradcam["sample_size"]))
        sample_columns[1].metric(
            "Correct in sample",
            f"{gradcam['correct_predictions']} / {gradcam['sample_size']}",
        )
        sample_columns[2].metric(
            "Sample accuracy",
            f"{gradcam['accuracy'] * 100:.1f}%",
        )
        sample_classes = sorted(gradcam["class_counts"])
        _render_research_bar_chart(
            [_common_name(class_id) for class_id in sample_classes],
            [gradcam["class_counts"][class_id] for class_id in sample_classes],
            "#E45B45",
        )
        review_text = (
            "The Phase 10 acceptance report records five representative heatmaps "
            "as visually inspected. This was qualitative review, not a localization "
            "metric or independent validation."
            if gradcam["qualitative_review_reported"]
            else "Qualitative inspection status: Not available in the checked acceptance report."
        )
        st.caption(review_text)
        st.caption(
            "Grad-CAM shows image regions that influenced a model output. It does not "
            "prove lesion localization or provide disease segmentation."
        )
        representatives = list(gradcam["representative_images"].items())[:3]
        if representatives:
            image_columns = st.columns(len(representatives))
            for column, (class_id, image_path) in zip(image_columns, representatives):
                column.image(
                    str(image_path),
                    caption=f"Representative attribution · {_common_name(class_id)}",
                    use_container_width=True,
                )
        else:
            st.caption("Representative heatmap images are not available locally.")

    st.markdown('<h2 class="section-heading">Knowledge-base and recommendation audit</h2>', unsafe_allow_html=True)
    if not _show_artifact_unavailable(dashboard.knowledge_audit, "Phase 10A audit"):
        audit = dashboard.knowledge_audit.data
        audit_counts = audit["audit_counts"]
        audit_columns = st.columns(4)
        for column, label, key in zip(
            audit_columns,
            ("Sources reviewed", "Fully verified", "Partially supported", "Unverified"),
            ("source_count", "fully_verified", "partially_supported", "unverified"),
        ):
            value = audit["source_count"] if key == "source_count" else audit_counts[key]
            column.metric(label, str(value))
        guidance_available = (
            audit["production_source_status_counts"].get("verified", 0) > 0
            and audit["management_guidance_items"] > 0
        )
        guidance_heading = (
            "Verified management guidance is not available."
            if not guidance_available
            else "Management-guidance records require policy review."
        )
        guidance_status = (
            "The local knowledge base contains management-guidance records linked to "
            "verified sources; the existing policy still determines whether any item "
            "is eligible for display."
            if guidance_available
            else "The current records do not support verified management advice."
        )
        policy_status = (
            "The application continues to apply its fail-closed policy."
            if guidance_available
            else "The application therefore withholds recommendations under its existing fail-closed policy."
        )
        st.markdown(
            f'<div class="caution-note"><strong>{html.escape(guidance_heading)}</strong> '
            f'{html.escape(guidance_status)} The packaged knowledge base contains '
            f'{audit["management_guidance_items"]} management-guidance items, and its sources '
            f'{"remain unverified. " if audit["sources_all_unverified"] else ""}'
            f'{html.escape(policy_status)} Partially supported audit results do not '
            'authorize treatment guidance.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<h2 class="section-heading">Implementation status</h2>', unsafe_allow_html=True)
    status_rows = [
        ("EfficientNet-B0 baseline", "Implemented"),
        ("Grad-CAM attribution", "Implemented"),
        ("Local Streamlit inference", "Implemented"),
        ("Structured VLM explanation backend", "Implemented; live Gemini API verification outstanding"),
        ("Knowledge-grounded recommendation policy", "Implemented; conservative withholding"),
        ("Image-quality assessment", "Not implemented"),
        ("Score-CAM", "Not implemented"),
        ("Severity / progression assessment", "Not established"),
        ("Farmer-field generalization", "Not validated"),
        ("Augmented reality", "Planned; not implemented"),
    ]
    _render_research_table(
        ("Component", "Status"),
        status_rows,
    )
    with st.expander("Report sources and evidence limitations", expanded=False):
        source_paths = (
            dashboard.dataset.path,
            dashboard.splits.path,
            dashboard.baseline.path,
            dashboard.gradcam.path,
            dashboard.knowledge_audit.path,
            dashboard.acceptance_report.path,
        )
        for source_path in source_paths:
            st.caption(str(source_path.relative_to(PROJECT_ROOT)))
        st.caption(
            "All sections are read-only and use saved reports. The PlantVillage images "
            "and model checkpoint are not loaded by this dashboard."
        )


def main() -> None:
    st.set_page_config(
        page_title="Tomato Leaf Research",
        page_icon="🍅",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _apply_research_theme()

    brand_column, navigation_column = st.columns([1.15, 2.85], gap="medium")
    with brand_column:
        st.markdown(
            '<div class="brand-row"><span class="brand-mark">T</span>'
            '<div><div class="brand-name">Tomato Leaf Research</div>'
            '<div class="brand-subtitle">A plant-health research tool</div></div></div>',
            unsafe_allow_html=True,
        )
    with navigation_column:
        selected_section = st.radio(
            "Project navigation",
            SECTIONS,
            format_func=lambda section: f"{NAVIGATION_ICONS[section]}  {section}",
            horizontal=True,
            label_visibility="collapsed",
            key="project_section",
        )
    page_renderers = {
        "Home": _render_home,
        "Analyze Leaf": _render_analyze_leaf,
        "Disease Library": _render_disease_library,
        "Research Dashboard": _render_research_dashboard,
        "About": _render_about,
    }
    page_renderers[selected_section]()


if __name__ == "__main__":
    main()
