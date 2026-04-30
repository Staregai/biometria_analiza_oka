from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uruchamia pelny pipeline: freq scan -> tuning (wiele seedow) -> final eval."
    )
    parser.add_argument("--dataset", default="MMU-Iris-Database", help="Sciezka do katalogu datasetu.")
    parser.add_argument("--python", default=sys.executable, help="Interpreter Pythona do uruchamiania skryptow.")
    parser.add_argument("--output-prefix", default="pipeline", help="Prefiks nazw plikow wynikowych.")

    parser.add_argument("--freq-max-subjects", type=int, default=16)
    parser.add_argument("--freq-max-images-per-eye", type=int, default=4)
    parser.add_argument("--freq-max-pairs", type=int, default=8000)
    parser.add_argument(
        "--freq-candidates",
        nargs="+",
        default=["1/128", "1/96", "1/64", "1/48", "1/32", "1/24"],
        help="Lista kandydatow czestotliwosci Gabora dla etapu frequency scan.",
    )

    parser.add_argument("--tune-max-subjects", type=int, default=12)
    parser.add_argument("--tune-max-images-per-eye", type=int, default=4)
    parser.add_argument("--tune-max-pairs", type=int, default=5000)
    parser.add_argument("--tune-trials", type=int, default=25)
    parser.add_argument("--tune-seeds", nargs="+", type=int, default=[42, 57])

    parser.add_argument("--final-max-subjects", type=int, default=24)
    parser.add_argument("--final-max-images-per-eye", type=int, default=4)
    parser.add_argument("--final-max-pairs", type=int, default=15000)

    parser.add_argument(
        "--skip-final",
        action="store_true",
        help="Jesli podane, pomin finalna ewaluacje (uruchamia tylko frequency scan i tuning).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Wznawia pipeline na podstawie istniejacych plikow wynikowych i pomija gotowe etapy.",
    )
    parser.add_argument(
        "--start-from",
        choices=["freqscan", "tuning", "final"],
        default="freqscan",
        help="Start od konkretnego etapu (wymaga plikow z etapow poprzednich, jesli sa pomijane).",
    )
    parser.add_argument(
        "--force-freqscan",
        action="store_true",
        help="Wymusza ponowne uruchomienie etapu frequency scan.",
    )
    parser.add_argument(
        "--force-tuning",
        action="store_true",
        help="Wymusza ponowne uruchomienie tuningu dla wszystkich seedow.",
    )
    parser.add_argument(
        "--force-final",
        action="store_true",
        help="Wymusza ponowne uruchomienie finalnej ewaluacji.",
    )

    return parser.parse_args()


def run_command(command: list[str]) -> None:
    printable = " ".join(command)
    print(f"\n[RUN] {printable}")
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"Polecenie nie powiodlo sie (exit={completed.returncode}): {printable}")


def read_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Brak oczekiwanego pliku: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_tuning_result_for_seed(tuning_base_path: Path, seed: int) -> dict:
    tune_seed_path = tuning_base_path.with_name(f"{tuning_base_path.stem}_seed{seed}{tuning_base_path.suffix}")
    tune_payload = read_json(tune_seed_path)
    best = tune_payload.get("best")
    if best is None:
        raise SystemExit(f"Brak pola 'best' w pliku tuningu: {tune_seed_path}")
    return {
        "seed": seed,
        "path": str(tune_seed_path),
        "best": best,
    }


def read_tuning_progress_for_seed(tuning_base_path: Path, seed: int) -> dict | None:
    tune_seed_path = tuning_base_path.with_name(f"{tuning_base_path.stem}_seed{seed}{tuning_base_path.suffix}")
    if not tune_seed_path.exists():
        return None
    payload = read_json(tune_seed_path)
    return {
        "path": tune_seed_path,
        "configs_tested": int(payload.get("configs_tested", 0)),
        "trials_requested": int(payload.get("trials_requested", 0)),
        "best": payload.get("best"),
    }


def build_eval_command(
    python_exe: str,
    dataset: str,
    output_path: Path,
    max_subjects: int,
    max_images_per_eye: int,
    max_pairs: int,
    frequency: float | None = None,
    frequency_candidates: list[str] | None = None,
    config: dict | None = None,
) -> list[str]:
    command = [
        python_exe,
        "evaluate_mmu.py",
        "--dataset",
        dataset,
        "--max-subjects",
        str(max_subjects),
        "--max-images-per-eye",
        str(max_images_per_eye),
        "--max-pairs",
        str(max_pairs),
        "--output",
        str(output_path),
    ]

    if frequency_candidates:
        command.extend(["--frequency-candidates", *frequency_candidates])
    elif frequency is not None:
        command.extend(["--frequency", str(frequency)])

    if config is not None:
        key_to_flag = {
            "pupil_binary_method": "--pupil-binary-method",
            "iris_binary_method": "--iris-binary-method",
            "iris_detection_method": "--iris-detection-method",
            "pupil_threshold_factor": "--pupil-threshold-factor",
            "iris_threshold_factor": "--iris-threshold-factor",
            "pupil_morph_size": "--pupil-morph-size",
            "iris_morph_size": "--iris-morph-size",
            "iris_min_scale": "--iris-min-scale",
            "iris_max_scale": "--iris-max-scale",
            "radial_resolution": "--radial-resolution",
            "angular_resolution": "--angular-resolution",
            "excluded_degrees": "--excluded-degrees",
            "pupil_sauvola_window": "--pupil-sauvola-window",
            "pupil_sauvola_k": "--pupil-sauvola-k",
            "iris_sauvola_window": "--iris-sauvola-window",
            "iris_sauvola_k": "--iris-sauvola-k",
        }
        for key, flag in key_to_flag.items():
            if key in config:
                command.extend([flag, str(config[key])])

    return command


def build_tune_command(
    python_exe: str,
    dataset: str,
    output_path: Path,
    max_subjects: int,
    max_images_per_eye: int,
    max_pairs: int,
    trials: int,
    seed: int,
    fixed_frequency: float,
) -> list[str]:
    return [
        python_exe,
        "tune_mmu.py",
        "--dataset",
        dataset,
        "--max-subjects",
        str(max_subjects),
        "--max-images-per-eye",
        str(max_images_per_eye),
        "--max-pairs",
        str(max_pairs),
        "--trials",
        str(trials),
        "--seed",
        str(seed),
        "--fixed-gabor-frequency",
        str(fixed_frequency),
        "--output",
        str(output_path),
    ]


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset)
    if not dataset_root.exists():
        raise SystemExit(f"Dataset nie istnieje: {dataset_root}")

    prefix = args.output_prefix
    freqscan_path = Path(f"{prefix}_freqscan.json")
    tuning_base_path = Path(f"{prefix}_tuning.json")
    final_eval_path = Path(f"{prefix}_final_eval.json")
    summary_path = Path(f"{prefix}_summary.json")

    stage_order = {"freqscan": 0, "tuning": 1, "final": 2}
    start_index = stage_order[args.start_from]

    run_freqscan = start_index <= 0
    run_tuning = start_index <= 1
    run_final = (start_index <= 2) and not args.skip_final

    if run_freqscan:
        print("=== ETAP 1/3: Frequency Scan ===")
        should_execute_freqscan = args.force_freqscan or not (args.resume and freqscan_path.exists())
        if should_execute_freqscan:
            run_command(
                build_eval_command(
                    python_exe=args.python,
                    dataset=args.dataset,
                    output_path=freqscan_path,
                    max_subjects=args.freq_max_subjects,
                    max_images_per_eye=args.freq_max_images_per_eye,
                    max_pairs=args.freq_max_pairs,
                    frequency_candidates=args.freq_candidates,
                )
            )
        else:
            print(f"[SKIP] Uzywam istniejacego pliku frequency scan: {freqscan_path}")

    if not freqscan_path.exists():
        raise SystemExit(
            "Brak wyniku frequency scan. Uruchom od etapu freqscan lub podaj --resume z istniejacym plikiem."
        )
    freqscan_payload = read_json(freqscan_path)
    selected_frequency = float(freqscan_payload["selected_frequency"])
    print(f"Wybrana czestotliwosc po skanie: {selected_frequency}")

    tuning_results: list[dict] = []
    if run_tuning:
        print("\n=== ETAP 2/3: Tuning (wiele seedow) ===")
        for seed in args.tune_seeds:
            tune_seed_path = tuning_base_path.with_name(f"{tuning_base_path.stem}_seed{seed}{tuning_base_path.suffix}")
            progress = read_tuning_progress_for_seed(tuning_base_path, seed) if args.resume else None
            tune_command = build_tune_command(
                python_exe=args.python,
                dataset=args.dataset,
                output_path=tuning_base_path,
                max_subjects=args.tune_max_subjects,
                max_images_per_eye=args.tune_max_images_per_eye,
                max_pairs=args.tune_max_pairs,
                trials=args.tune_trials,
                seed=seed,
                fixed_frequency=selected_frequency,
            )

            if args.force_tuning:
                run_command(tune_command)
            elif progress is None:
                run_command(tune_command)
            elif progress["configs_tested"] >= args.tune_trials and progress["best"] is not None:
                print(f"[SKIP] Uzywam istniejacego wyniku tuningu (seed={seed}): {tune_seed_path}")
            else:
                print(
                    f"[RESUME] Wznawiam tuning (seed={seed}) od "
                    f"{progress['configs_tested']}/{args.tune_trials}: {progress['path']}"
                )
                run_command([*tune_command, "--resume"])

            tuning_results.append(load_tuning_result_for_seed(tuning_base_path, seed))
    else:
        for seed in args.tune_seeds:
            tuning_results.append(load_tuning_result_for_seed(tuning_base_path, seed))

    best_overall = max(
        tuning_results,
        key=lambda item: item["best"].get("composite_score", item["best"].get("score", 0.0)),
    )
    best_seed = best_overall["seed"]
    best_config = best_overall["best"]["config"]
    best_score = best_overall["best"].get("composite_score", best_overall["best"].get("score", 0.0))

    print(f"Najlepszy seed: {best_seed}")
    print(f"Najlepszy composite_score: {best_score:.6f}")

    final_eval_summary = None
    if run_final:
        print("\n=== ETAP 3/3: Final Eval najlepszej konfiguracji ===")
        should_execute_final = args.force_final or not (args.resume and final_eval_path.exists())
        if should_execute_final:
            run_command(
                build_eval_command(
                    python_exe=args.python,
                    dataset=args.dataset,
                    output_path=final_eval_path,
                    max_subjects=args.final_max_subjects,
                    max_images_per_eye=args.final_max_images_per_eye,
                    max_pairs=args.final_max_pairs,
                    frequency=selected_frequency,
                    config=best_config,
                )
            )
        else:
            print(f"[SKIP] Uzywam istniejacego final eval: {final_eval_path}")
        final_eval_payload = read_json(final_eval_path)
        final_eval_summary = final_eval_payload.get("summary")

    summary = {
        "dataset": args.dataset,
        "selected_frequency": selected_frequency,
        "freqscan_file": str(freqscan_path),
        "tuning_results": tuning_results,
        "best_tuning_seed": best_seed,
        "best_tuning_score": best_score,
        "best_config": best_config,
        "final_eval_file": str(final_eval_path) if not args.skip_final else None,
        "final_eval_summary": final_eval_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nPipeline zakonczony.")
    print(f"Podsumowanie: {summary_path}")
    if not args.skip_final:
        print(f"Final eval: {final_eval_path}")


if __name__ == "__main__":
    main()
