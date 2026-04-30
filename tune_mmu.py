from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image

from image_processor import from_pillow
from iris_processor import analyze_iris_image, minimum_hamming_distance

try:
    from tqdm import tqdm
except Exception:
    class _TqdmFallback:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable) if self.iterable is not None else iter(())

        def update(self, n=1):
            return None

        def close(self):
            return None

        def set_postfix(self, **kwargs):
            return None

    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        return _TqdmFallback(iterable=iterable, total=total, desc=desc, **kwargs)


DEFAULT_GABOR_FREQUENCIES = ["1/128", "1/96", "1/64", "1/48", "1/32", "1/24", "1/16"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Random search parametrow rozpoznawania teczowki na MMU.")
    parser.add_argument("--dataset", default="MMU-Iris-Database")
    parser.add_argument("--max-subjects", type=int, default=4)
    parser.add_argument("--max-images-per-eye", type=int, default=2)
    parser.add_argument("--max-pairs", type=int, default=100)
    parser.add_argument("--trials", type=int, default=100, help="Liczba losowych konfiguracji do sprawdzenia.")
    parser.add_argument("--seed", type=int, default=42, help="Seed dla random search.")
    parser.add_argument("--output", default="mmu_tuning.json")
    parser.add_argument(
        "--gabor-frequency-candidates",
        nargs="+",
        default=DEFAULT_GABOR_FREQUENCIES,
        help="Lista kandydatow do eksperymentalnego doboru czestotliwosci Gabora, np. 1/128 1/64 1/32 pi.",
    )
    parser.add_argument(
        "--fixed-gabor-frequency",
        type=str,
        default=None,
        help="Jesli podane, tuning nie losuje czestotliwosci tylko trzyma stala wartosc.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Wznawia random search na podstawie istniejacego pliku wynikowego, zachowujac tylko top10.",
    )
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


def resolve_frequency_candidates(raw_candidates: list[str]) -> list[float]:
    values = [parse_frequency_value(candidate) for candidate in raw_candidates]
    unique_sorted = sorted(set(values))
    if not unique_sorted:
        raise ValueError("Lista kandydatow gabor_frequency nie moze byc pusta.")
    return unique_sorted


def iter_samples(dataset_root: Path, max_subjects: int, max_images_per_eye: int):
    subjects = sorted(path for path in dataset_root.iterdir() if path.is_dir())[:max_subjects]
    for subject_dir in subjects:
        for eye_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
            for image_path in sorted(eye_dir.glob("*.bmp"))[:max_images_per_eye]:
                yield subject_dir.name, eye_dir.name.lower(), image_path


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
    threshold_metrics_result: dict[str, float],
    generalization_metrics: dict[str, float | None],
    separation_metrics: dict[str, float | None],
    segmentation_success_rate: float,
) -> float:
    cv_balanced_accuracy = generalization_metrics.get("cv_balanced_accuracy")
    in_sample_accuracy = threshold_metrics_result.get("accuracy")
    eer = threshold_metrics_result.get("eer")
    separation = separation_metrics.get("normalized_separation")

    accuracy_component = cv_balanced_accuracy if cv_balanced_accuracy is not None else in_sample_accuracy
    eer_component = 1.0 - eer
    separation_component = separation if separation is not None else 0.0

    return (
        0.50 * accuracy_component
        + 0.20 * eer_component
        + 0.20 * separation_component
        + 0.10 * segmentation_success_rate
    )


def threshold_metrics(genuine: list[float], impostor: list[float]) -> dict[str, float]:
    candidates = sorted(set(genuine + impostor))
    best = {"accuracy": -1.0, "threshold": 0.34, "far": 1.0, "frr": 1.0, "eer": 1.0}
    best_accuracy = -1.0
    for threshold in candidates:
        false_rejects = sum(1 for score in genuine if score > threshold)
        false_accepts = sum(1 for score in impostor if score <= threshold)
        frr = false_rejects / len(genuine) if genuine else 1.0
        far = false_accepts / len(impostor) if impostor else 1.0
        accuracy = (len(genuine) - false_rejects + len(impostor) - false_accepts) / max(len(genuine) + len(impostor), 1)
        eer = (far + frr) / 2.0
        if accuracy > best_accuracy:
            best_accuracy = accuracy
        if accuracy > best["accuracy"] or (accuracy == best["accuracy"] and eer < best["eer"]):
            best = {"accuracy": accuracy, "threshold": threshold, "far": far, "frr": frr, "eer": eer}
    best["best_accuracy"] = best_accuracy
    return best


def evaluate_config(samples: list[tuple[str, str, Path]], config: dict, max_pairs: int) -> dict:
    analyses = []
    failures = 0
    sample_progress = tqdm(samples, total=len(samples), desc="Probki cfg", leave=False)
    for subject, eye, image_path in sample_progress:
        try:
            image = Image.open(image_path).convert("RGB")
            analysis = analyze_iris_image(from_pillow(image), **config)
            analyses.append((subject, eye, analysis))
        except Exception:
            failures += 1
    sample_progress.close()

    genuine: list[float] = []
    impostor: list[float] = []
    comparisons = 0
    total_possible_pairs = len(analyses) * (len(analyses) - 1) // 2
    pair_limit = min(total_possible_pairs, max_pairs)
    pair_progress = tqdm(total=pair_limit, desc="Pary cfg", leave=False)
    for index in range(len(analyses)):
        left_subject, left_eye, left = analyses[index]
        for other_index in range(index + 1, len(analyses)):
            if comparisons >= max_pairs:
                break
            right_subject, right_eye, right = analyses[other_index]
            score, _ = minimum_hamming_distance(
                left.iris_code,
                right.iris_code,
                max_shift=8,
                frequency=config["gabor_frequency"],
            )
            if left_subject == right_subject and left_eye == right_eye:
                genuine.append(score)
            else:
                impostor.append(score)
            comparisons += 1
            pair_progress.update(1)
        if comparisons >= max_pairs:
            break
    pair_progress.close()

    metrics = (
        threshold_metrics(genuine, impostor)
        if genuine and impostor
        else {"accuracy": 0.0, "best_accuracy": 0.0, "threshold": 0.34, "far": 1.0, "frr": 1.0, "eer": 1.0}
    )
    segmentation_success_rate = len(analyses) / max(len(samples), 1)
    generalization = estimate_generalization_metrics(genuine, impostor)
    separation = estimate_distribution_separation(genuine, impostor)
    composite_score = build_composite_score(metrics, generalization, separation, segmentation_success_rate)

    return {
        "config": config,
        "samples_ok": len(analyses),
        "samples_failed": failures,
        "segmentation_success_rate": segmentation_success_rate,
        "genuine_pairs": len(genuine),
        "impostor_pairs": len(impostor),
        "genuine_mean": mean(genuine),
        "impostor_mean": mean(impostor),
        **metrics,
        "generalization": generalization,
        "separation": separation,
        "composite_score": composite_score,
        "score": composite_score,
    }


def sample_config(rng: random.Random, gabor_frequencies: list[float], fixed_gabor_frequency: float | None = None) -> dict:
    return {
        "pupil_binary_method": rng.choice(["mean", "otsu", "sauvola"]),
        "iris_binary_method": rng.choice(["mean", "otsu", "sauvola"]),
        "iris_detection_method": rng.choice(["autorska", "projekcje"]),
        "pupil_threshold_factor": round(rng.uniform(2.8, 4.4), 2),
        "iris_threshold_factor": round(rng.uniform(1.3, 2.1), 2),
        "pupil_morph_size": rng.choice([3, 5, 7]),
        "iris_morph_size": rng.choice([5, 7, 9, 11]),
        "iris_min_scale": round(rng.uniform(1.5, 2.2), 2),
        "iris_max_scale": round(rng.uniform(4.0, 5.4), 2),
        "radial_resolution": rng.choice([48, 64, 80]),
        "angular_resolution": rng.choice([256, 384, 512]),
        "excluded_degrees": round(rng.uniform(24.0, 44.0), 1),
        "gabor_frequency": fixed_gabor_frequency if fixed_gabor_frequency is not None else rng.choice(gabor_frequencies),
        "pupil_sauvola_window": rng.choice([11, 15, 19, 21]),
        "pupil_sauvola_k": round(rng.uniform(0.12, 0.32), 2),
        "iris_sauvola_window": rng.choice([15, 21, 25, 31]),
        "iris_sauvola_k": round(rng.uniform(0.10, 0.28), 2),
    }


def build_payload(
    dataset_root: Path,
    samples_count: int,
    trials_requested: int,
    seed: int,
    gabor_frequency_candidates: list[float],
    fixed_gabor_frequency: float | None,
    configs_tested: int,
    results: list[dict],
) -> dict:
    ranked_results = sorted(
        results,
        key=lambda item: (
            item["composite_score"],
            item.get("generalization", {}).get("cv_balanced_accuracy") or item["accuracy"],
            -item["eer"],
        ),
        reverse=True,
    )
    return {
        "dataset": str(dataset_root),
        "samples_used": samples_count,
        "search_type": "random",
        "trials_requested": trials_requested,
        "seed": seed,
        "gabor_frequency_candidates": gabor_frequency_candidates,
        "fixed_gabor_frequency": fixed_gabor_frequency,
        "configs_tested": configs_tested,
        "top10": ranked_results[:10],
        "best": ranked_results[0] if ranked_results else None,
    }


def save_payload(output_path: Path, payload: dict) -> None:
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resolve_output_path(output_arg: str, seed: int) -> Path:
    output_path = Path(output_arg)
    if output_path.suffix:
        return output_path.with_name(f"{output_path.stem}_seed{seed}{output_path.suffix}")
    return output_path.with_name(f"{output_path.name}_seed{seed}")


def load_resume_state(
    output_path: Path,
    dataset_root: Path,
    seed: int,
    gabor_frequency_candidates: list[float],
    fixed_gabor_frequency: float | None,
) -> tuple[int, list[dict]]:
    if not output_path.exists():
        return 0, []

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    payload_dataset = payload.get("dataset")
    payload_seed = payload.get("seed")
    payload_candidates = payload.get("gabor_frequency_candidates")
    payload_fixed_frequency = payload.get("fixed_gabor_frequency")

    if payload_dataset != str(dataset_root):
        raise SystemExit(f"Nie mozna wznowic: dataset w pliku ({payload_dataset}) rozni sie od biezacego ({dataset_root}).")
    if payload_seed != seed:
        raise SystemExit(f"Nie mozna wznowic: seed w pliku ({payload_seed}) rozni sie od biezacego ({seed}).")
    if payload_candidates != gabor_frequency_candidates:
        raise SystemExit("Nie mozna wznowic: lista kandydatow gabor_frequency rozni sie od zapisanej w pliku.")
    if payload_fixed_frequency != fixed_gabor_frequency:
        raise SystemExit("Nie mozna wznowic: fixed_gabor_frequency rozni sie od zapisanej w pliku.")

    configs_tested = int(payload.get("configs_tested", 0))
    top_results = list(payload.get("top10", []))
    return configs_tested, top_results


def replay_seen_configs(
    rng: random.Random,
    target_count: int,
    gabor_frequency_candidates: list[float],
    fixed_gabor_frequency: float | None,
) -> set[str]:
    seen_configs: set[str] = set()
    while len(seen_configs) < target_count:
        config = sample_config(rng, gabor_frequency_candidates, fixed_gabor_frequency=fixed_gabor_frequency)
        seen_configs.add(json.dumps(config, sort_keys=True))
    return seen_configs


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset)
    samples = list(iter_samples(dataset_root, args.max_subjects, args.max_images_per_eye))
    rng = random.Random(args.seed)
    output_path = resolve_output_path(args.output, args.seed)
    gabor_frequency_candidates = resolve_frequency_candidates(args.gabor_frequency_candidates)
    fixed_gabor_frequency = parse_frequency_value(args.fixed_gabor_frequency) if args.fixed_gabor_frequency else None

    configs_tested = 0
    results: list[dict] = []
    if args.resume:
        configs_tested, results = load_resume_state(
            output_path=output_path,
            dataset_root=dataset_root,
            seed=args.seed,
            gabor_frequency_candidates=gabor_frequency_candidates,
            fixed_gabor_frequency=fixed_gabor_frequency,
        )

    best_so_far = max(results, key=lambda item: item["composite_score"], default=None)
    seen_configs = replay_seen_configs(
        rng=rng,
        target_count=configs_tested,
        gabor_frequency_candidates=gabor_frequency_candidates,
        fixed_gabor_frequency=fixed_gabor_frequency,
    )

    progress = tqdm(range(configs_tested, args.trials), total=args.trials, initial=configs_tested, desc="Random search")
    for _ in progress:
        config = sample_config(rng, gabor_frequency_candidates, fixed_gabor_frequency=fixed_gabor_frequency)
        config_key = json.dumps(config, sort_keys=True)
        while config_key in seen_configs:
            config = sample_config(rng, gabor_frequency_candidates, fixed_gabor_frequency=fixed_gabor_frequency)
            config_key = json.dumps(config, sort_keys=True)
        seen_configs.add(config_key)
        result = evaluate_config(samples, config, args.max_pairs)
        results.append(result)
        configs_tested += 1
        if best_so_far is None or result["composite_score"] > best_so_far["composite_score"]:
            best_so_far = result
        payload = build_payload(
            dataset_root=dataset_root,
            samples_count=len(samples),
            trials_requested=args.trials,
            seed=args.seed,
            gabor_frequency_candidates=gabor_frequency_candidates,
            fixed_gabor_frequency=fixed_gabor_frequency,
            configs_tested=configs_tested,
            results=results,
        )
        save_payload(output_path, payload)
        results = payload["top10"]
        if best_so_far is not None:
            progress.set_postfix(
                best_score=f"{best_so_far['composite_score']:.4f}",
                best_acc=f"{best_so_far['accuracy']:.4f}",
                best_eer=f"{best_so_far['eer']:.4f}",
            )
    progress.close()

    payload = build_payload(
        dataset_root=dataset_root,
        samples_count=len(samples),
        trials_requested=args.trials,
        seed=args.seed,
        gabor_frequency_candidates=gabor_frequency_candidates,
        fixed_gabor_frequency=fixed_gabor_frequency,
        configs_tested=configs_tested,
        results=results,
    )
    save_payload(output_path, payload)
    print(json.dumps(payload["best"], indent=2))
    print(f"\nZapisano tuning do: {output_path}")


if __name__ == "__main__":
    main()
