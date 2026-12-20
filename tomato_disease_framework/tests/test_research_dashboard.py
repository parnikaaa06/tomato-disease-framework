from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

from app.research_data import load_research_dashboard_data


CLASS_IDS = tuple(f"Tomato___class_{index:02d}" for index in range(10))


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _create_report_set(root: Path) -> None:
    class_counts = {class_id: 1 for class_id in CLASS_IDS}
    _write_json(
        root / "data" / "dataset_report" / "dataset_report.json",
        {
            "status": "verified",
            "total_images": 10,
            "class_count": 10,
            "class_counts": class_counts,
            "dimensions": {"width": 256, "height": 256},
            "exact_duplicates": {"groups": 0, "images_in_groups": 0},
            "near_duplicates": {
                "candidate_pairs": 0,
                "cross_class_pairs_manually_reviewed_as_visually_different": 0,
            },
        },
    )
    _write_csv(
        root / "data" / "dataset_report" / "class_distribution.csv",
        ["class_name", "image_count", "percentage", "status"],
        [
            {
                "class_name": class_id,
                "image_count": 1,
                "percentage": 10,
                "status": "verified",
            }
            for class_id in CLASS_IDS
        ],
    )
    _write_json(
        root / "data" / "splits" / "split_report.json",
        {
            "status": "verified",
            "total_original_images": 10,
            "train_count": 8,
            "validation_count": 1,
            "test_count": 1,
            "train_percentage": 80,
            "validation_percentage": 10,
            "test_percentage": 10,
            "per_class_counts": {
                "train": {CLASS_IDS[index]: 1 for index in range(8)},
                "validation": {CLASS_IDS[8]: 1},
                "test": {CLASS_IDS[9]: 1},
            },
            "zero_image_overlap": True,
            "stratification_confirmed": True,
        },
    )

    baseline_metrics = {
        "accuracy": 1.0,
        "macro_precision": 1.0,
        "macro_recall": 1.0,
        "macro_f1": 1.0,
        "weighted_f1": 1.0,
        "per_class": {
            class_id: {
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "support": 1,
            }
            for class_id in CLASS_IDS
        },
        "confusion_matrix": [
            [int(row == column) for column in range(10)]
            for row in range(10)
        ],
    }
    baseline_path = (
        root
        / "results"
        / "phase3"
        / "efficientnet_b0_baseline"
        / "test_results.yaml"
    )
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(
        yaml.safe_dump(
            {
                "model_name": "EfficientNetB0",
                "test_sample_count": 10,
                "class_names": list(CLASS_IDS),
                "metrics": baseline_metrics,
            }
        ),
        encoding="utf-8",
    )

    gradcam_dir = root / "results" / "phase8" / "balanced_gradcam"
    gradcam_rows = []
    for class_id in CLASS_IDS:
        for sample_index in range(5):
            gradcam_rows.append(
                {
                    "true_class": class_id,
                    "predicted_class": class_id,
                    "correctness": "true",
                    "heatmap_path": f"/remote/{class_id}/{class_id}_{sample_index}_gradcam.png",
                }
            )
    _write_csv(
        gradcam_dir / "gradcam_evaluation.csv",
        ["true_class", "predicted_class", "correctness", "heatmap_path"],
        gradcam_rows,
    )
    _write_json(
        gradcam_dir / "gradcam_evaluation_summary.json",
        {
            "sample_size": 50,
            "correct_predictions": 50,
            "accuracy": 1.0,
            "accuracy_scope": "balanced sample only; not the full test set",
            "per_class_counts": {class_id: 5 for class_id in CLASS_IDS},
        },
    )

    records = [
        {
            "class_name": class_id,
            "sources": (
                [{"verification_status": "unverified"}]
                if index < 9
                else []
            ),
            "management_guidance": [],
        }
        for index, class_id in enumerate(CLASS_IDS)
    ]
    knowledge_dir = root / "knowledge_base"
    _write_json(knowledge_dir / "tomato_diseases.json", {"records": records})
    (knowledge_dir / "source_audit.md").write_text(
        "| Audit classification | Count |\n"
        "| --- | ---: |\n"
        "| Fully verified | 0 |\n"
        "| Partially supported by retrieved content | 6 |\n"
        "| Unverified (content inaccessible or publisher identity unauthenticated) | 3 |\n"
        "| Contradicted | 0 |\n",
        encoding="utf-8",
    )
    acceptance = root / "docs" / "phase10_final_acceptance_report.md"
    acceptance.parent.mkdir(parents=True, exist_ok=True)
    acceptance.write_text(
        "Five representative heatmaps were reported as visually inspected.",
        encoding="utf-8",
    )


def test_loader_reconciles_saved_reports_without_local_dataset_or_checkpoint(tmp_path: Path):
    _create_report_set(tmp_path)

    dashboard = load_research_dashboard_data(tmp_path)

    assert dashboard.dataset.available
    assert dashboard.dataset.data["total_images"] == 10
    assert dashboard.dataset.data["class_count"] == 10
    assert dashboard.splits.data["counts"] == {
        "train": 8,
        "validation": 1,
        "test": 1,
    }
    assert dashboard.baseline.data["test_sample_count"] == 10
    assert dashboard.baseline.data["metrics"]["accuracy"] == 1.0
    assert dashboard.gradcam.data["sample_size"] == 50
    assert dashboard.gradcam.data["correct_predictions"] == 50
    assert dashboard.gradcam.data["qualitative_review_reported"] is True
    assert dashboard.gradcam.data["heatmaps_present"] == 0
    assert dashboard.knowledge_audit.data["audit_counts"] == {
        "fully_verified": 0,
        "partially_supported": 6,
        "unverified": 3,
        "contradicted": 0,
    }
    assert dashboard.knowledge_audit.data["management_guidance_items"] == 0


def test_missing_artifacts_are_reported_unavailable_without_fallback_metrics(tmp_path: Path):
    dashboard = load_research_dashboard_data(tmp_path)

    assert not dashboard.dataset.available
    assert not dashboard.splits.available
    assert not dashboard.baseline.available
    assert not dashboard.gradcam.available
    assert not dashboard.knowledge_audit.available
    assert dashboard.baseline.data is None
    assert dashboard.baseline.error == "Required report is missing: test_results.yaml."
    assert dashboard.acceptance_report.data is None


def test_gradcam_evidence_rejects_non_balanced_or_non_sample_only_reports(tmp_path: Path):
    _create_report_set(tmp_path)
    summary_path = (
        tmp_path
        / "results"
        / "phase8"
        / "balanced_gradcam"
        / "gradcam_evaluation_summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["accuracy_scope"] = "full test evaluation"
    _write_json(summary_path, summary)

    dashboard = load_research_dashboard_data(tmp_path)

    assert not dashboard.gradcam.available
    assert dashboard.gradcam.data is None
