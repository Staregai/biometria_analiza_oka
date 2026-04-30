from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from image_processor import from_pillow, gray_matrix, to_pillow
from iris_processor import (
    _smooth_profile,
    _circle_means,
    IrisAnalysis,
    analyze_iris_image,
    build_dark_mask,
    estimate_iris_radius_book,
    estimate_pupil_center_from_component,
    estimate_pupil_circle,
    estimate_pupil_radius_from_center,
    hamming_distance,
    minimum_hamming_distance,
    refine_iris_mask,
    refine_pupil_mask,
    select_pupil_component,
)


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
SUMMARY_PATH = ROOT / "full_summary.json"


def load_best_config() -> dict:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return summary["best_config"]


def load_analysis(path: Path, config: dict) -> IrisAnalysis:
    image = Image.open(path).convert("RGB")
    return analyze_iris_image(from_pillow(image), **config)


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, "white")
    copy = image.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    offset = ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2)
    canvas.paste(copy, offset)
    return canvas


def paste_panel(
    canvas: Image.Image,
    image: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    font: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=12, fill="white", outline="#d0d7de", width=2)
    draw.text((x0 + 12, y0 + 10), title, fill="#1f2937", font=font)
    image_box = (x0 + 10, y0 + 40, x1 - 10, y1 - 10)
    fitted = fit_image(image, (image_box[2] - image_box[0], image_box[3] - image_box[1]))
    canvas.paste(fitted, (image_box[0], image_box[1]))


def build_segmentation_examples(config: dict) -> None:
    samples = [
        ROOT / "MMU-Iris-Database" / "1" / "left" / "aeval1.bmp",
        ROOT / "MMU-Iris-Database" / "9" / "right" / "fatmar1.bmp",
        ROOT / "MMU-Iris-Database" / "33" / "left" / "sarinal1.bmp",
    ]
    analyses = [load_analysis(path, config) for path in samples]

    panel_w = 300
    panel_h = 260
    margin = 24
    cols = 4
    rows = len(analyses)
    canvas = Image.new(
        "RGB",
        (margin + cols * (panel_w + margin), margin + rows * (panel_h + margin) + 30),
        "#f4f6f8",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((margin, 10), "Przyklady segmentacji i normalizacji", fill="#111827", font=font)

    titles = ["Obraz wejsciowy", "Maska zrenicy", "Granice", "Rozwinieta teczowka"]
    for row, (path, analysis) in enumerate(zip(samples, analyses)):
        images = [
            Image.open(path).convert("RGB"),
            to_pillow(analysis.pupil_mask),
            to_pillow(analysis.overlay),
            to_pillow(analysis.normalized_iris),
        ]
        y_offset = margin + row * (panel_h + margin) + 20
        draw.text((margin, y_offset - 14), path.name, fill="#374151", font=font)
        for col, (title, image) in enumerate(zip(titles, images)):
            x_offset = margin + col * (panel_w + margin)
            paste_panel(
                canvas,
                image,
                (x_offset, y_offset, x_offset + panel_w, y_offset + panel_h),
                title,
                font,
            )

    canvas.save(FIGURES / "sample_pipeline.png")


def plot_series(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    xs: list[float],
    ys: list[float],
    title: str,
    color: str,
    font: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=12, fill="white", outline="#d0d7de", width=2)
    draw.text((x0 + 12, y0 + 10), title, fill="#1f2937", font=font)
    if not xs or not ys:
        return

    left = x0 + 40
    right = x1 - 16
    top = y0 + 36
    bottom = y1 - 24
    draw.line((left, bottom, right, bottom), fill="#9ca3af", width=1)
    draw.line((left, top, left, bottom), fill="#9ca3af", width=1)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if abs(max_y - min_y) < 1e-9:
        max_y = min_y + 1.0

    points: list[tuple[float, float]] = []
    for x_value, y_value in zip(xs, ys):
        px = left + (x_value - min_x) * (right - left) / max(max_x - min_x, 1e-9)
        py = bottom - (y_value - min_y) * (bottom - top) / max(max_y - min_y, 1e-9)
        points.append((px, py))
    if len(points) >= 2:
        draw.line(points, fill=color, width=3)

    draw.text((left, bottom + 4), f"{min_x:.0f}", fill="#6b7280", font=font)
    draw.text((right - 22, bottom + 4), f"{max_x:.0f}", fill="#6b7280", font=font)
    draw.text((4, top), f"{max_y:.0f}", fill="#6b7280", font=font)
    draw.text((4, bottom - 8), f"{min_y:.0f}", fill="#6b7280", font=font)


def build_profiles_figure(config: dict) -> None:
    sample_path = ROOT / "MMU-Iris-Database" / "1" / "left" / "aeval1.bmp"
    source = from_pillow(Image.open(sample_path).convert("RGB"))
    analysis = analyze_iris_image(source, **config)
    enhanced = analysis.enhanced
    gray = gray_matrix(enhanced)

    pupil_mask, pupil_threshold = build_dark_mask(
        enhanced,
        method=config["pupil_binary_method"],
        factor=config["pupil_threshold_factor"],
        sauvola_window=config["pupil_sauvola_window"],
        sauvola_k=config["pupil_sauvola_k"],
    )
    if not math.isnan(pupil_threshold):
        pupil_mask, _ = refine_pupil_mask(enhanced, pupil_threshold, config["pupil_morph_size"])
    component = select_pupil_component(pupil_mask)
    if component is None:
        raise RuntimeError("Brak skladowej zrenicy dla rysunku profili.")
    rough = estimate_pupil_circle(pupil_mask, component)
    center_x, center_y = estimate_pupil_center_from_component(gray, component)

    pupil_radii = list(range(max(10, int(rough.radius * 0.65)), max(11, int(rough.radius * 1.4))))
    pupil_profile = _smooth_profile(_circle_means(gray, center_x, center_y, [float(r) for r in pupil_radii], angle_samples=96))

    iris_mask, iris_threshold = build_dark_mask(
        enhanced,
        method=config["iris_binary_method"],
        factor=config["iris_threshold_factor"],
        sauvola_window=config["iris_sauvola_window"],
        sauvola_k=config["iris_sauvola_k"],
    )
    if not math.isnan(iris_threshold):
        iris_mask, _ = refine_iris_mask(
            enhanced,
            analysis.pupil_circle,
            iris_threshold,
            config["iris_morph_size"],
            config["iris_min_scale"],
            config["iris_max_scale"],
        )

    book_circle = estimate_iris_radius_book(
        gray,
        analysis.pupil_circle,
        candidate_radius=analysis.iris_circle.radius,
        min_scale=config["iris_min_scale"],
        max_scale=config["iris_max_scale"],
    )
    iris_radii = list(
        range(
            max(int(analysis.pupil_circle.radius * config["iris_min_scale"]), int(analysis.pupil_circle.radius + 8)),
            max(int(book_circle.radius + 15), int(analysis.pupil_circle.radius * config["iris_max_scale"])) + 1,
        )
    )
    excluded = math.radians(config["excluded_degrees"])
    valid_angles: list[float] = []
    for index in range(144):
        angle = 2.0 * math.pi * index / 144.0
        top_diff = abs(((angle - math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        bottom_diff = abs(((angle - 3.0 * math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        if top_diff > excluded and bottom_diff > excluded:
            valid_angles.append(angle)
    iris_profile = []
    for radius in iris_radii:
        values = [
            gray[int(round(analysis.pupil_circle.y + radius * math.sin(angle)))][
                int(round(analysis.pupil_circle.x + radius * math.cos(angle)))
            ]
            for angle in valid_angles
            if 0 <= int(round(analysis.pupil_circle.x + radius * math.cos(angle))) < enhanced.width
            and 0 <= int(round(analysis.pupil_circle.y + radius * math.sin(angle))) < enhanced.height
        ]
        iris_profile.append(sum(sorted(values)[len(values) // 10 : len(values) - len(values) // 10]) / max(len(values) - 2 * (len(values) // 10), 1))
    iris_profile = _smooth_profile(iris_profile)

    canvas = Image.new("RGB", (1180, 440), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((24, 10), "Profile radialne uzywane do doprecyzowania granic", fill="#111827", font=font)
    paste_panel(canvas, to_pillow(analysis.overlay), (24, 36, 360, 416), "Wykryte granice", font)
    plot_series(draw, (390, 36, 770, 416), [float(x) for x in pupil_radii], pupil_profile, "Profil jasnosci dla zrenicy", "#2a9d8f", font)
    plot_series(draw, (800, 36, 1156, 416), [float(x) for x in iris_radii], iris_profile, "Profil jasnosci dla teczowki", "#e76f51", font)
    canvas.save(FIGURES / "report_profiles.png")


def build_matching_examples(config: dict) -> None:
    genuine_paths = [
        ROOT / "MMU-Iris-Database" / "1" / "left" / "aeval1.bmp",
        ROOT / "MMU-Iris-Database" / "1" / "left" / "aeval2.bmp",
    ]
    impostor_paths = [
        ROOT / "MMU-Iris-Database" / "1" / "left" / "aeval1.bmp",
        ROOT / "MMU-Iris-Database" / "2" / "left" / "bryanl1.bmp",
    ]

    analyses = {path: load_analysis(path, config) for path in set(genuine_paths + impostor_paths)}
    pairs = [
        ("Para genuine", genuine_paths[0], genuine_paths[1]),
        ("Para impostor", impostor_paths[0], impostor_paths[1]),
    ]

    canvas = Image.new("RGB", (1180, 520), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((24, 10), "Przyklady porownania kodow teczowki", fill="#111827", font=font)

    for row, (label, left_path, right_path) in enumerate(pairs):
        left = analyses[left_path]
        right = analyses[right_path]
        raw_hd = hamming_distance(left.iris_code, right.iris_code)
        rot_hd, shift = minimum_hamming_distance(
            left.iris_code,
            right.iris_code,
            max_shift=8,
            frequency=config["gabor_frequency"],
        )
        top = 46 + row * 230
        draw.rounded_rectangle((24, top, 1156, top + 200), radius=12, fill="white", outline="#d0d7de", width=2)
        draw.text((40, top + 12), f"{label}: HD={raw_hd:.4f}, HD_rot={rot_hd:.4f}, shift={shift}", fill="#111827", font=font)
        paste_panel(canvas, to_pillow(left.overlay), (40, top + 34, 320, top + 184), left_path.name, font)
        paste_panel(canvas, to_pillow(right.overlay), (340, top + 34, 620, top + 184), right_path.name, font)
        paste_panel(canvas, to_pillow(left.normalized_iris), (640, top + 34, 890, top + 184), "Rozwiniecie A", font)
        paste_panel(canvas, to_pillow(right.normalized_iris), (906, top + 34, 1156, top + 184), "Rozwiniecie B", font)

    canvas.save(FIGURES / "report_matching_examples.png")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    config = load_best_config()
    config.setdefault("gabor_frequency", 1.0 / 48.0)
    build_segmentation_examples(config)
    build_profiles_figure(config)
    build_matching_examples(config)
    print("Generated report figures.")


if __name__ == "__main__":
    main()
