"""Read-only loaders for research dashboard evidence artifacts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Generic, TypeVar

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
T = TypeVar("T")


@dataclass(frozen=True)
class ArtifactResult(Generic[T]):
    path: Path
    data: T | None = None
    error: str | None = None

    @property
    def available(self) -> bool:
        return self.data is not None and self.error is None


@dataclass(frozen=True)
class ResearchDashboardData:
    dataset: ArtifactResult[Mapping[str, Any]]
    splits: ArtifactResult[Mapping[str, Any]]
    baseline: ArtifactResult[Mapping[str, Any]]
    gradcam: ArtifactResult[Mapping[str, Any]]
    knowledge_audit: ArtifactResult[Mapping[str, Any]]
    acceptance_report: ArtifactResult[str]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _artifact_error(path: Path, error: Exception) -> str:
    if isinstance(error, FileNotFoundError):
        return f"Required report is missing: {path.name}."
    if isinstance(error, PermissionError):
        return f"Report cannot be read due to file permissions: {path.name}."
    if isinstance(error, (OSError, UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError, csv.Error)):
        return f"Report could not be read or parsed: {path.name}."
    return f"Report failed validation: {path.name}."


def _load_validated(
    path: Path,
    loader: Any,
    validator: Any,
) -> ArtifactResult[Mapping[str, Any]]:
    try:
        data = loader(path)
        if not isinstance(data, Mapping):
            raise ValueError("report root must be a mapping")
        validated = validator(data, path)
        return ArtifactResult(path=path, data=validated)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        yaml.YAMLError,
        csv.Error,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        return ArtifactResult(path=path, error=_artifact_error(path, error))


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _finite_score(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    score = float(value)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"{label} must be between zero and one")
    return score


def _validate_dataset(
    report: Mapping[str, Any],
    path: Path,
) -> Mapping[str, Any]:
    if report.get("status") != "verified":
        raise ValueError("dataset report is not verified")

    total_images = _positive_int(report.get("total_images"), "total_images")
    class_count = _positive_int(report.get("class_count"), "class_count")
    class_counts = report.get("class_counts")
    if not isinstance(class_counts, Mapping) or len(class_counts) != class_count:
        raise ValueError("class_counts do not match class_count")

    classes: list[dict[str, Any]] = []
    for class_id, count_value in class_counts.items():
        if not isinstance(class_id, str) or not class_id:
            raise ValueError("class name is invalid")
        count = _positive_int(count_value, f"class count for {class_id}")
        classes.append({"class_id": class_id, "count": count})
    classes.sort(key=lambda item: item["class_id"])
    if sum(item["count"] for item in classes) != total_images:
        raise ValueError("class counts do not sum to total_images")

    dimensions = report.get("dimensions")
    duplicates = report.get("exact_duplicates")
    near_duplicates = report.get("near_duplicates")
    if not isinstance(dimensions, Mapping) or not isinstance(duplicates, Mapping):
        raise ValueError("dataset dimensions or duplicate summary is missing")
    if not isinstance(near_duplicates, Mapping):
        raise ValueError("near duplicate summary is missing")

    exact_group_count = _nonnegative_int(duplicates.get("groups"), "duplicate groups")
    duplicate_images = _nonnegative_int(
        duplicates.get("images_in_groups"),
        "images in duplicate groups",
    )
    candidates = _nonnegative_int(
        near_duplicates.get("candidate_pairs"),
        "near duplicate candidate pairs",
    )
    manually_reviewed = _nonnegative_int(
        near_duplicates.get(
            "cross_class_pairs_manually_reviewed_as_visually_different",
            0,
        ),
        "manually reviewed near duplicate pairs",
    )

    distribution_path = path.parent / "class_distribution.csv"
    distribution_rows = _read_csv(distribution_path)
    distribution_by_class: dict[str, dict[str, Any]] = {}
    for row in distribution_rows:
        class_id = row.get("class_name", "")
        if not class_id or row.get("status") != "verified":
            raise ValueError("class distribution contains an unverified row")
        count = _positive_int(int(row["image_count"]), f"class distribution for {class_id}")
        percentage = _finite_score(float(row["percentage"]) / 100, f"class percentage for {class_id}")
        if class_id in distribution_by_class or class_counts.get(class_id) != count:
            raise ValueError("class distribution does not match dataset report")
        distribution_by_class[class_id] = {
            "class_id": class_id,
            "count": count,
            "percentage": percentage * 100,
        }
    if set(distribution_by_class) != set(class_counts):
        raise ValueError("class distribution is incomplete")

    return {
        "total_images": total_images,
        "class_count": class_count,
        "classes": [distribution_by_class[item["class_id"]] for item in classes],
        "width": _positive_int(dimensions.get("width"), "image width"),
        "height": _positive_int(dimensions.get("height"), "image height"),
        "exact_duplicate_groups": exact_group_count,
        "images_in_exact_duplicate_groups": duplicate_images,
        "near_duplicate_candidate_pairs": candidates,
        "cross_class_pairs_reviewed_different": manually_reviewed,
        "dataset_note": report.get("note", ""),
        "path": path,
    }


def _validate_splits(
    report: Mapping[str, Any],
    path: Path,
) -> Mapping[str, Any]:
    if report.get("status") != "verified":
        raise ValueError("split report is not verified")
    total = _positive_int(report.get("total_original_images"), "total_original_images")
    split_names = ("train", "validation", "test")
    split_counts: dict[str, int] = {}
    for name in split_names:
        split_counts[name] = _positive_int(report.get(f"{name}_count"), f"{name}_count")
    if sum(split_counts.values()) != total:
        raise ValueError("split counts do not sum to the original dataset total")

    per_class_counts = report.get("per_class_counts")
    if not isinstance(per_class_counts, Mapping):
        raise ValueError("per_class_counts are missing")
    for split_name in split_names:
        class_split = per_class_counts.get(split_name)
        if not isinstance(class_split, Mapping):
            raise ValueError(f"{split_name} per-class counts are missing")
        if sum(_nonnegative_int(count, f"{split_name} class count") for count in class_split.values()) != split_counts[split_name]:
            raise ValueError(f"{split_name} class counts do not match the split total")

    return {
        "total_images": total,
        "counts": split_counts,
        "percentages": {
            name: float(report.get(f"{name}_percentage", 0))
            for name in split_names
        },
        "per_class_counts": per_class_counts,
        "zero_image_overlap": report.get("zero_image_overlap") is True,
        "stratification_confirmed": report.get("stratification_confirmed") is True,
        "path": path,
    }


def _validate_baseline(
    report: Mapping[str, Any],
    path: Path,
) -> Mapping[str, Any]:
    sample_count = _positive_int(report.get("test_sample_count"), "test_sample_count")
    metrics = report.get("metrics")
    classes = report.get("class_names")
    if not isinstance(metrics, Mapping) or not isinstance(classes, list) or not classes:
        raise ValueError("baseline metrics or class_names are missing")

    per_class = metrics.get("per_class")
    matrix = metrics.get("confusion_matrix")
    if not isinstance(per_class, Mapping) or not isinstance(matrix, list):
        raise ValueError("class-wise metrics or confusion matrix are missing")
    if len(classes) != len(per_class) or list(per_class) != classes:
        raise ValueError("class-wise metrics do not match class order")
    if len(matrix) != len(classes) or any(
        not isinstance(row, list) or len(row) != len(classes)
        for row in matrix
    ):
        raise ValueError("confusion matrix dimensions do not match class order")
    confusion_rows = [
        [_nonnegative_int(value, "confusion matrix value") for value in row]
        for row in matrix
    ]
    if sum(sum(row) for row in confusion_rows) != sample_count:
        raise ValueError("confusion matrix total does not match test_sample_count")

    normalized_per_class: dict[str, dict[str, Any]] = {}
    for index, class_id in enumerate(classes):
        class_metrics = per_class[class_id]
        if not isinstance(class_metrics, Mapping):
            raise ValueError(f"metrics missing for {class_id}")
        support = _nonnegative_int(class_metrics.get("support"), f"support for {class_id}")
        if sum(confusion_rows[index]) != support:
            raise ValueError(f"confusion matrix support does not match {class_id}")
        normalized_per_class[class_id] = {
            "precision": _finite_score(class_metrics.get("precision"), f"precision for {class_id}"),
            "recall": _finite_score(class_metrics.get("recall"), f"recall for {class_id}"),
            "f1": _finite_score(class_metrics.get("f1"), f"F1 for {class_id}"),
            "support": support,
        }

    normalized_metrics = {
        key: _finite_score(metrics.get(key), key)
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    }
    normalized_metrics["weighted_f1"] = _finite_score(
        metrics.get("weighted_f1"),
        "weighted_f1",
    )
    return {
        "model_name": report.get("model_name", "EfficientNet-B0"),
        "experiment": report.get("experiment", ""),
        "test_split": report.get("test_split", ""),
        "test_sample_count": sample_count,
        "class_names": tuple(classes),
        "metrics": normalized_metrics,
        "per_class": normalized_per_class,
        "confusion_matrix": confusion_rows,
        "path": path,
    }


def _parse_boolean(value: str, label: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{label} must be true or false")


def _validate_gradcam(
    summary: Mapping[str, Any],
    root: Path,
) -> Mapping[str, Any]:
    summary_path = root / "results" / "phase8" / "balanced_gradcam" / "gradcam_evaluation_summary.json"
    csv_path = summary_path.parent / "gradcam_evaluation.csv"
    rows = _read_csv(csv_path)
    sample_count = _positive_int(summary.get("sample_size"), "sample_size")
    correct_predictions = _nonnegative_int(
        summary.get("correct_predictions"),
        "correct_predictions",
    )
    accuracy = _finite_score(summary.get("accuracy"), "sample accuracy")
    scope = summary.get("accuracy_scope")
    if not isinstance(scope, str) or "balanced sample only" not in scope.lower():
        raise ValueError("Grad-CAM accuracy scope is not identified as sample-only")
    if len(rows) != sample_count or sample_count == 0:
        raise ValueError("Grad-CAM CSV row count does not match the summary")

    class_counts: Counter[str] = Counter()
    actual_correct = 0
    expected_basenames: set[str] = set()
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        true_class = row.get("true_class", "")
        predicted_class = row.get("predicted_class", "")
        if not true_class or not predicted_class:
            raise ValueError("Grad-CAM record has an empty class")
        correct = _parse_boolean(row.get("correctness", ""), "correctness")
        if correct != (true_class == predicted_class):
            raise ValueError("Grad-CAM correctness disagrees with predicted labels")
        class_counts[true_class] += 1
        actual_correct += int(correct)
        heatmap_path = row.get("heatmap_path", "")
        if not heatmap_path:
            raise ValueError("Grad-CAM heatmap path is missing")
        expected_basenames.add(Path(heatmap_path.replace("\\", "/")).name)
        normalized_rows.append(
            {
                "true_class": true_class,
                "predicted_class": predicted_class,
                "correct": correct,
            }
        )

    summary_counts = summary.get("per_class_counts")
    if not isinstance(summary_counts, Mapping):
        raise ValueError("Grad-CAM per-class counts are missing")
    actual_counts = dict(class_counts)
    normalized_summary_counts = {
        str(class_id): _nonnegative_int(count, f"sample count for {class_id}")
        for class_id, count in summary_counts.items()
    }
    if normalized_summary_counts != actual_counts:
        raise ValueError("Grad-CAM class counts do not match the CSV")
    if sample_count != 50 or len(actual_counts) != 10 or set(actual_counts.values()) != {5}:
        raise ValueError("Grad-CAM report is not the documented balanced 50-image sample")
    if actual_correct != correct_predictions or not math.isclose(
        accuracy,
        actual_correct / sample_count,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("Grad-CAM accuracy does not match the CSV")

    image_dir = summary_path.parent
    available_images = {
        image.name: image
        for image in image_dir.glob("*_gradcam.png")
        if image.is_file()
    }
    representatives: dict[str, Path] = {}
    for row, source_row in zip(normalized_rows, rows):
        filename = Path(source_row["heatmap_path"].replace("\\", "/")).name
        local_path = available_images.get(filename)
        if local_path is not None:
            representatives.setdefault(row["true_class"], local_path)

    report_path = root / "results" / "phase8" / "phase8_gradcam_report.md"
    acceptance_path = root / "docs" / "phase10_final_acceptance_report.md"
    try:
        report_text = acceptance_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        report_text = ""
    qualitative_review_reported = (
        "five representative heatmaps were reported as visually inspected"
        in report_text.lower()
    )

    return {
        "sample_size": sample_count,
        "class_counts": dict(sorted(actual_counts.items())),
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
        "accuracy_scope": scope,
        "heatmaps_expected": len(expected_basenames),
        "heatmaps_present": sum(
            1 for name in expected_basenames if name in available_images
        ),
        "representative_images": representatives,
        "qualitative_review_reported": qualitative_review_reported,
        "report_path": report_path,
        "qualitative_review_source_path": acceptance_path,
        "summary_path": summary_path,
        "csv_path": csv_path,
    }


def _audit_counts(markdown: str) -> dict[str, int]:
    expected_labels = {
        "Fully verified": "fully_verified",
        "Partially supported by retrieved content": "partially_supported",
        "Contradicted": "contradicted",
    }
    counts: dict[str, int] = {}
    for line in markdown.splitlines():
        if not line.strip().startswith("|"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) != 2:
            continue
        label = columns[0]
        if label.startswith("Unverified "):
            key = "unverified"
        else:
            key = expected_labels.get(label)
        if key is not None:
            counts[key] = int(columns[1])
    required_keys = {"fully_verified", "partially_supported", "unverified", "contradicted"}
    if set(counts) != required_keys:
        raise ValueError("source audit classification table is incomplete")
    return counts


def _validate_knowledge_audit(
    knowledge_base: Any,
    audit_path: Path,
) -> Mapping[str, Any]:
    if not isinstance(knowledge_base, Mapping):
        raise ValueError("knowledge base root is not a mapping")
    records = knowledge_base.get("records")
    if not isinstance(records, list):
        raise ValueError("knowledge-base records are missing")
    sources = [
        source
        for record in records
        if isinstance(record, Mapping)
        for source in record.get("sources", [])
        if isinstance(source, Mapping)
    ]
    source_status_counts = Counter(str(source.get("verification_status", "")) for source in sources)
    guidance_count = sum(
        len(record.get("management_guidance", []))
        for record in records
        if isinstance(record, Mapping)
        and isinstance(record.get("management_guidance", []), list)
    )
    audit_counts = _audit_counts(audit_path.read_text(encoding="utf-8"))
    if sum(audit_counts.values()) != len(sources):
        raise ValueError("source audit totals do not match packaged source records")
    return {
        "class_records": len(records),
        "source_count": len(sources),
        "audit_counts": audit_counts,
        "production_source_status_counts": dict(source_status_counts),
        "management_guidance_items": guidance_count,
        "sources_all_unverified": len(sources) > 0 and source_status_counts == {"unverified": len(sources)},
        "knowledge_base_path": audit_path.parent / "tomato_diseases.json",
        "audit_path": audit_path,
    }


def _load_text(path: Path) -> ArtifactResult[str]:
    try:
        return ArtifactResult(path=path, data=path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        return ArtifactResult(path=path, error=_artifact_error(path, error))


def load_research_dashboard_data(
    project_root: str | Path = PROJECT_ROOT,
) -> ResearchDashboardData:
    """Load verified reports and reconcile their internal counts without loading images or models."""
    root = Path(project_root).expanduser().resolve()
    dataset_path = root / "data" / "dataset_report" / "dataset_report.json"
    split_path = root / "data" / "splits" / "split_report.json"
    baseline_path = root / "results" / "phase3" / "efficientnet_b0_baseline" / "test_results.yaml"
    gradcam_path = root / "results" / "phase8" / "balanced_gradcam" / "gradcam_evaluation_summary.json"
    knowledge_path = root / "knowledge_base" / "tomato_diseases.json"
    audit_path = root / "knowledge_base" / "source_audit.md"
    acceptance_path = root / "docs" / "phase10_final_acceptance_report.md"

    dataset = _load_validated(
        dataset_path,
        _read_json,
        _validate_dataset,
    )
    splits = _load_validated(
        split_path,
        _read_json,
        _validate_splits,
    )
    baseline = _load_validated(
        baseline_path,
        _read_yaml,
        _validate_baseline,
    )

    def gradcam_validator(summary: Mapping[str, Any], _path: Path) -> Mapping[str, Any]:
        return _validate_gradcam(summary, root)

    gradcam = _load_validated(
        gradcam_path,
        _read_json,
        gradcam_validator,
    )

    def audit_loader(_path: Path) -> Mapping[str, Any]:
        knowledge_base = _read_json(knowledge_path)
        return _validate_knowledge_audit(knowledge_base, audit_path)

    knowledge_audit = _load_validated(
        audit_path,
        audit_loader,
        lambda data, _path: data,
    )

    return ResearchDashboardData(
        dataset=dataset,
        splits=splits,
        baseline=baseline,
        gradcam=gradcam,
        knowledge_audit=knowledge_audit,
        acceptance_report=_load_text(acceptance_path),
    )
