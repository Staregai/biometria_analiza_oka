from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from image_processor import from_pillow
from iris_processor import analyze_iris_image, hamming_distance, minimum_hamming_distance

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, total=None, desc=None):
        return iterable


@dataclass
class SampleResult:
    path: str
    subject: str
    eye: str
    success: bool
    reason: str | None
    code_bits: int
    pupil_radius: float | None
    iris_radius: float | None


DEFAULT_GABOR_FREQUENCIES = ["1/128", "1/96", "1/64", "1/48", "1/32", "1/24", "1/16"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ewaluacja rozpoznawania teczowki na MMU Iris Dataset.")
    parser.add_argument("--dataset", default="MMU-Iris-Database", help="Sciezka do katalogu datasetu.")
    parser.add_argument("--max-shift", type=int, default=8, help="Maksymalny shift katowy przy porownaniu.")
    parser.add_argument("--frequency", type=float, default=1.0 / 32.0, help="Czestotliwosc falki Gabora.")
    parser.add_argument(
        "--frequency-candidates",
        nargs="+",
        default=None,
        help="Lista kandydatow do eksperymentalnego doboru czestotliwosci, np. 1/128 1/64 1/32 pi.",
    )
    parser.add_argument("--output", default="mmu_evaluation.json", help="Plik wynikowy JSON.")
    parser.add_argument("--max-subjects", type=int, default=None, help="Maksymalna liczba osob do testu.")
    parser.add_argument("--max-images-per-eye", type=int, default=None, help="Maksymalna liczba obrazow na oko dla osoby.")
    parser.add_argument("--max-pairs", type=int, default=None, help="Maksymalna liczba par do porownania.")
    parser.add_argument("--pupil-binary-method", default="mean", choices=["mean", "otsu", "sauvola"])
    parser.add_argument("--iris-binary-method", default="mean", choices=["mean", "otsu", "sauvola"])
    parser.add_argument(
        "--iris-detection-method",
        default="autorska",
        choices=["autorska", "projekcje", "hybrid", "radial", "mask"],
    )
    parser.add_argument("--pupil-threshold-factor", type=float, default=3.6)
    parser.add_argument("--iris-threshold-factor", type=float, default=1.65)
    parser.add_argument("--pupil-morph-size", type=int, default=5)
    parser.add_argument("--iris-morph-size", type=int, default=9)
    parser.add_argument("--iris-min-scale", type=float, default=1.8)
    parser.add_argument("--iris-max-scale", type=float, default=4.8)
    parser.add_argument("--radial-resolution", type=int, default=64)
    parser.add_argument("--angular-resolution", type=int, default=512)
    parser.add_argument("--excluded-degrees", type=float, default=35.0)
    parser.add_argument("--pupil-sauvola-window", type=int, default=15)
    parser.add_argument("--pupil-sauvola-k", type=float, default=0.2)
    parser.add_argument("--iris-sauvola-window", type=int, default=21)
    parser.add_argument("--iris-sauvola-k", type=float, default=0.18)
    return parser.parse_args()


def parse_frequency_value(token: str) -> float:
    normalized = token.strip().lower()
    if normalized == "pi":
        return math.pi
    if normalized.startswith("pi/"):
        return math.pi / float(normalized.split("/", 1)[1])
    if normalized.endswith("*pi"):
        factor = normalized[:-3]
        return float(factor) * math.pi if factor else math.pi
    if "/" in normalized:
        numerator, denominator = normalized.split("/", 1)
        return float(numerator) / float(denominator)
    return float(normalized)


def resolve_frequency_candidates(raw_candidates: list[str] | None, fallback_frequency: float) -> list[float]:
    if not raw_candidates:
        return [fallback_frequency]

    values: list[float] = []
    for candidate in raw_candidates:
        values.append(parse_frequency_value(candidate))
    unique_sorted = sorted(set(values))
    return unique_sorted or [fallback_frequency]


def iter_samples(dataset_root: Path, max_subjects: int | None = None, max_images_per_eye: int | None = None):
    subject_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if max_subjects is not None:
        subject_dirs = subject_dirs[:max_subjects]
    for subject_dir in subject_dirs:
        subject = subject_dir.name
        for eye_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
            eye = eye_dir.name.lower()
            image_paths = sorted(eye_dir.glob("*.bmp"))
            if max_images_per_eye is not None:
                image_paths = image_paths[:max_images_per_eye]
            for image_path in image_paths:
                yield subject, eye, image_path


def load_and_analyze(subject: str, eye: str, image_path: Path, analysis_kwargs: dict):
    try:
        image = Image.open(image_path).convert("RGB")
        analysis = analyze_iris_image(from_pillow(image), **analysis_kwargs)
        return SampleResult(
            path=str(image_path),
            subject=subject,
            eye=eye,
            success=True,
            reason=None,
            code_bits=len(analysis.iris_code.bits),
            pupil_radius=analysis.pupil_circle.radius,
            iris_radius=analysis.iris_circle.radius,
        ), analysis
    except Exception as error:
        return SampleResult(
            path=str(image_path),
            subject=subject,
            eye=eye,
            success=False,
            reason=str(error),
            code_bits=0,
            pupil_radius=None,
            iris_radius=None,
        ), None


def compute_pair_scores(
    analyses: list[tuple[SampleResult, object]],
    max_shift: int,
    frequency: float,
    max_pairs: int | None = None,
):
    genuine_raw: list[float] = []
    genuine_rot: list[float] = []
    impostor_raw: list[float] = []
    impostor_rot: list[float] = []

    total_pairs_possible = len(analyses) * (len(analyses) - 1) // 2
    total_pairs = 0
    progress_total = min(total_pairs_possible, max_pairs) if max_pairs is not None else total_pairs_possible
    progress = tqdm(total=progress_total, desc="Porownywanie par")
    for index in range(len(analyses)):
        left_meta, left_analysis = analyses[index]
        for other_index in range(index + 1, len(analyses)):
            if max_pairs is not None and total_pairs >= max_pairs:
                progress.close()
                return {
                    "genuine_raw": genuine_raw,
                    "genuine_rot": genuine_rot,
                    "impostor_raw": impostor_raw,
                    "impostor_rot": impostor_rot,
                    "total_pairs": total_pairs,
                    "total_pairs_possible": total_pairs_possible,
                }
            right_meta, right_analysis = analyses[other_index]
            total_pairs += 1
            raw = hamming_distance(left_analysis.iris_code, right_analysis.iris_code)
            rotated, _ = minimum_hamming_distance(
                left_analysis.iris_code,
                right_analysis.iris_code,
                max_shift=max_shift,
                frequency=frequency,
            )
            same_class = left_meta.subject == right_meta.subject and left_meta.eye == right_meta.eye
            if same_class:
                genuine_raw.append(raw)
                genuine_rot.append(rotated)
            else:
                impostor_raw.append(raw)
                impostor_rot.append(rotated)
            progress.update(1)

    progress.close()
    return {
        "genuine_raw": genuine_raw,
        "genuine_rot": genuine_rot,
        "impostor_raw": impostor_raw,
        "impostor_rot": impostor_rot,
        "total_pairs": total_pairs,
        "total_pairs_possible": total_pairs_possible,
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def stddev(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    avg = sum(values) / len(values)
    variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def select_best_threshold(train_genuine: list[float], train_impostor: list[float]) -> float | None:
    if not train_genuine or not train_impostor:
        return None
    candidates = sorted(set(train_genuine + train_impostor))
    best_threshold = None
    best_balanced_accuracy = -1.0
    best_gap = float("inf")
    for threshold in candidates:
        false_rejects = sum(1 for score in train_genuine if score > threshold)
        false_accepts = sum(1 for score in train_impostor if score <= threshold)
        frr = false_rejects / len(train_genuine)
        far = false_accepts / len(train_impostor)
        balanced_accuracy = 1.0 - 0.5 * (far + frr)
        gap = abs(far - frr)
        if balanced_accuracy > best_balanced_accuracy or (
            balanced_accuracy == best_balanced_accuracy and gap < best_gap
        ):
            best_threshold = threshold
            best_balanced_accuracy = balanced_accuracy
            best_gap = gap
    return best_threshold


def evaluate_with_threshold(genuine: list[float], impostor: list[float], threshold: float) -> dict[str, float]:
    false_rejects = sum(1 for score in genuine if score > threshold)
    false_accepts = sum(1 for score in impostor if score <= threshold)
    frr = false_rejects / len(genuine)
    far = false_accepts / len(impostor)
    balanced_accuracy = 1.0 - 0.5 * (far + frr)
    accuracy = (len(genuine) - false_rejects + len(impostor) - false_accepts) / (len(genuine) + len(impostor))
    return {
        "threshold": threshold,
        "far": far,
        "frr": frr,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
    }


def estimate_generalization_metrics(genuine: list[float], impostor: list[float]) -> dict[str, float | None]:
    if len(genuine) < 2 or len(impostor) < 2:
        return {
            "cv_threshold": None,
            "cv_accuracy": None,
            "cv_balanced_accuracy": None,
            "cv_far": None,
            "cv_frr": None,
        }

    train_genuine_a = genuine[::2]
    test_genuine_a = genuine[1::2]
    train_impostor_a = impostor[::2]
    test_impostor_a = impostor[1::2]

    train_genuine_b = genuine[1::2]
    test_genuine_b = genuine[::2]
    train_impostor_b = impostor[1::2]
    test_impostor_b = impostor[::2]

    folds: list[dict[str, float]] = []
    for train_genuine, train_impostor, test_genuine, test_impostor in [
        (train_genuine_a, train_impostor_a, test_genuine_a, test_impostor_a),
        (train_genuine_b, train_impostor_b, test_genuine_b, test_impostor_b),
    ]:
        threshold = select_best_threshold(train_genuine, train_impostor)
        if threshold is None or not test_genuine or not test_impostor:
            continue
        folds.append(evaluate_with_threshold(test_genuine, test_impostor, threshold))

    if not folds:
        return {
            "cv_threshold": None,
            "cv_accuracy": None,
            "cv_balanced_accuracy": None,
            "cv_far": None,
            "cv_frr": None,
        }

    return {
        "cv_threshold": sum(fold["threshold"] for fold in folds) / len(folds),
        "cv_accuracy": sum(fold["accuracy"] for fold in folds) / len(folds),
        "cv_balanced_accuracy": sum(fold["balanced_accuracy"] for fold in folds) / len(folds),
        "cv_far": sum(fold["far"] for fold in folds) / len(folds),
        "cv_frr": sum(fold["frr"] for fold in folds) / len(folds),
    }


def estimate_distribution_separation(genuine: list[float], impostor: list[float]) -> dict[str, float | None]:
    if not genuine or not impostor:
        return {
            "mean_gap": None,
            "d_prime": None,
            "normalized_separation": None,
        }
    genuine_mean = mean(genuine)
    impostor_mean = mean(impostor)
    genuine_std = stddev(genuine)
    impostor_std = stddev(impostor)
    if genuine_mean is None or impostor_mean is None or genuine_std is None or impostor_std is None:
        return {
            "mean_gap": None,
            "d_prime": None,
            "normalized_separation": None,
        }

    pooled_std = math.sqrt(0.5 * (genuine_std**2 + impostor_std**2))
    d_prime = abs(impostor_mean - genuine_mean) / max(pooled_std, 1e-9)
    normalized = 1.0 - math.exp(-d_prime / 2.0)
    return {
        "mean_gap": impostor_mean - genuine_mean,
        "d_prime": d_prime,
        "normalized_separation": normalized,
    }


def build_composite_score(
    threshold_metrics: dict[str, float | None],
    generalization_metrics: dict[str, float | None],
    separation_metrics: dict[str, float | None],
    segmentation_success_rate: float,
) -> float:
    cv_balanced_accuracy = generalization_metrics.get("cv_balanced_accuracy")
    in_sample_accuracy = threshold_metrics.get("accuracy")
    eer = threshold_metrics.get("eer")
    separation = separation_metrics.get("normalized_separation")

    accuracy_component = cv_balanced_accuracy if cv_balanced_accuracy is not None else (in_sample_accuracy or 0.0)
    eer_component = 1.0 - (eer if eer is not None else 1.0)
    separation_component = separation if separation is not None else 0.0

    return (
        0.50 * accuracy_component
        + 0.20 * eer_component
        + 0.20 * separation_component
        + 0.10 * segmentation_success_rate
    )


def estimate_threshold_metrics(genuine: list[float], impostor: list[float]) -> dict[str, float | None]:
    if not genuine or not impostor:
        return {"eer": None, "threshold": None, "far": None, "frr": None, "accuracy": None}

    candidates = sorted(set(genuine + impostor))
    best = None
    best_gap = float("inf")
    best_accuracy = 0.0

    for threshold in candidates:
        false_rejects = sum(1 for score in genuine if score > threshold)
        false_accepts = sum(1 for score in impostor if score <= threshold)
        frr = false_rejects / len(genuine)
        far = false_accepts / len(impostor)
        accuracy = (len(genuine) - false_rejects + len(impostor) - false_accepts) / (len(genuine) + len(impostor))
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best = (threshold, far, frr, accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy

    assert best is not None
    threshold, far, frr, accuracy = best
    return {
        "eer": (far + frr) / 2.0,
        "threshold": threshold,
        "far": far,
        "frr": frr,
        "accuracy": accuracy,
        "best_accuracy": best_accuracy,
    }


def build_analysis_kwargs(args: argparse.Namespace, frequency: float) -> dict:
    return {
        "gabor_frequency": frequency,
        "pupil_binary_method": args.pupil_binary_method,
        "iris_binary_method": args.iris_binary_method,
        "iris_detection_method": args.iris_detection_method,
        "pupil_threshold_factor": args.pupil_threshold_factor,
        "iris_threshold_factor": args.iris_threshold_factor,
        "pupil_morph_size": args.pupil_morph_size,
        "iris_morph_size": args.iris_morph_size,
        "iris_min_scale": args.iris_min_scale,
        "iris_max_scale": args.iris_max_scale,
        "radial_resolution": args.radial_resolution,
        "angular_resolution": args.angular_resolution,
        "excluded_degrees": args.excluded_degrees,
        "pupil_sauvola_window": args.pupil_sauvola_window,
        "pupil_sauvola_k": args.pupil_sauvola_k,
        "iris_sauvola_window": args.iris_sauvola_window,
        "iris_sauvola_k": args.iris_sauvola_k,
    }


def evaluate_frequency(
    samples: list[tuple[str, str, Path]],
    args: argparse.Namespace,
    dataset_root: Path,
    frequency: float,
) -> dict:
    results: list[SampleResult] = []
    analyses: list[tuple[SampleResult, object]] = []
    analysis_kwargs = build_analysis_kwargs(args, frequency)

    for subject, eye, image_path in tqdm(samples, total=len(samples), desc=f"Analiza f={frequency:.6f}"):
        meta, analysis = load_and_analyze(subject, eye, image_path, analysis_kwargs)
        results.append(meta)
        if analysis is not None:
            analyses.append((meta, analysis))

    successful = [result for result in results if result.success]
    failed = [result for result in results if not result.success]
    scores = compute_pair_scores(
        analyses,
        max_shift=args.max_shift,
        frequency=frequency,
        max_pairs=args.max_pairs,
    )

    segmentation_success_rate = len(successful) / len(results) if results else 0.0
    raw_metrics = estimate_threshold_metrics(scores["genuine_raw"], scores["impostor_raw"])
    rot_metrics = estimate_threshold_metrics(scores["genuine_rot"], scores["impostor_rot"])
    raw_generalization = estimate_generalization_metrics(scores["genuine_raw"], scores["impostor_raw"])
    rot_generalization = estimate_generalization_metrics(scores["genuine_rot"], scores["impostor_rot"])
    raw_separation = estimate_distribution_separation(scores["genuine_raw"], scores["impostor_raw"])
    rot_separation = estimate_distribution_separation(scores["genuine_rot"], scores["impostor_rot"])

    raw_composite_score = build_composite_score(
        raw_metrics,
        raw_generalization,
        raw_separation,
        segmentation_success_rate,
    )
    rot_composite_score = build_composite_score(
        rot_metrics,
        rot_generalization,
        rot_separation,
        segmentation_success_rate,
    )

    summary = {
        "dataset": str(dataset_root),
        "frequency": frequency,
        "max_subjects": args.max_subjects,
        "max_images_per_eye": args.max_images_per_eye,
        "max_pairs": args.max_pairs,
        "analysis_kwargs": analysis_kwargs,
        "samples_total": len(results),
        "samples_success": len(successful),
        "samples_failed": len(failed),
        "segmentation_success_rate": segmentation_success_rate,
        "mean_pupil_radius": mean([result.pupil_radius for result in successful if result.pupil_radius is not None]),
        "mean_iris_radius": mean([result.iris_radius for result in successful if result.iris_radius is not None]),
        "pairs_total": scores["total_pairs"],
        "pairs_total_possible": scores["total_pairs_possible"],
        "genuine_pairs": len(scores["genuine_rot"]),
        "impostor_pairs": len(scores["impostor_rot"]),
        "genuine_raw_mean": mean(scores["genuine_raw"]),
        "genuine_rot_mean": mean(scores["genuine_rot"]),
        "impostor_raw_mean": mean(scores["impostor_raw"]),
        "impostor_rot_mean": mean(scores["impostor_rot"]),
        "raw_metrics": raw_metrics,
        "rot_metrics": rot_metrics,
        "raw_generalization": raw_generalization,
        "rot_generalization": rot_generalization,
        "raw_separation": raw_separation,
        "rot_separation": rot_separation,
        "raw_composite_score": raw_composite_score,
        "rot_composite_score": rot_composite_score,
    }
    return {
        "summary": summary,
        "samples": [asdict(result) for result in results],
    }


def ranking_key(payload: dict) -> tuple[float, float, float]:
    rot_metrics = payload["summary"]["rot_metrics"]
    rot_composite_score = payload["summary"].get("rot_composite_score", 0.0)
    cv_balanced_accuracy = payload["summary"].get("rot_generalization", {}).get("cv_balanced_accuracy")
    accuracy = cv_balanced_accuracy if cv_balanced_accuracy is not None else (rot_metrics["accuracy"] if rot_metrics["accuracy"] is not None else 0.0)
    eer = rot_metrics["eer"] if rot_metrics["eer"] is not None else 1.0
    success = payload["summary"]["segmentation_success_rate"]
    return rot_composite_score, accuracy, -eer + 0.01 * success


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset)
    if not dataset_root.exists():
        raise SystemExit(f"Dataset nie istnieje: {dataset_root}")

    samples = list(
        iter_samples(
            dataset_root,
            max_subjects=args.max_subjects,
            max_images_per_eye=args.max_images_per_eye,
        )
    )
    candidate_tokens = args.frequency_candidates if args.frequency_candidates is not None else None
    if candidate_tokens is None:
        frequencies = [args.frequency]
    else:
        frequencies = resolve_frequency_candidates(candidate_tokens, args.frequency)

    evaluations = [evaluate_frequency(samples, args, dataset_root, frequency) for frequency in frequencies]
    best_payload = max(evaluations, key=ranking_key)

    payload = {
        "mode": "frequency_search" if len(frequencies) > 1 else "single_frequency",
        "frequency_candidates": frequencies,
        "selected_frequency": best_payload["summary"]["frequency"],
        "summary": best_payload["summary"],
        "samples": best_payload["samples"],
    }
    if len(frequencies) > 1:
        payload["experiments"] = [evaluation["summary"] for evaluation in evaluations]
    output_path = Path(args.output)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload["summary"], indent=2))
    if len(frequencies) > 1:
        print(f"\nWybrana czestotliwosc: {payload['selected_frequency']:.8f}")
    print(f"\nZapisano wyniki do: {output_path}")


if __name__ == "__main__":
    main()
