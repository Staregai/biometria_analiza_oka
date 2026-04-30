from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import List

from PIL import ImageDraw

from image_processor import (
    ComponentStats,
    ImageData,
    binary_matrix,
    clamp,
    connected_components,
    from_pillow,
    gray_matrix,
    histogram_equalization,
    mask_from_component,
    morph_close,
    morph_open,
    otsu_threshold,
    projections_from_mask,
    sample_gray,
    threshold_dark_regions,
    threshold_dark_regions_sauvola,
    to_grayscale,
    to_pillow,
)


@dataclass
class Circle:
    x: float
    y: float
    radius: float


@dataclass
class IrisCode:
    bits: list[int]
    band_signals: list[list[float]]


@dataclass
class IrisAnalysis:
    grayscale: ImageData
    enhanced: ImageData
    pupil_mask: ImageData
    pupil_binary: ImageData
    pupil_morphology: ImageData
    iris_mask: ImageData
    iris_binary: ImageData
    iris_morphology: ImageData
    iris_mask_candidate: ImageData
    pupil_circle: Circle
    iris_circle: Circle
    overlay: ImageData
    normalized_iris: ImageData
    normalized_mask: ImageData
    band_preview: ImageData
    iris_code: IrisCode
    pupil_threshold: float
    iris_threshold: float
    pupil_binary_method: str
    iris_binary_method: str
    iris_detection_method: str
    summary: str


def estimate_pupil_circle(mask: ImageData, component: ComponentStats) -> Circle:
    horizontal, vertical = projections_from_mask(mask)
    cx = max(range(len(vertical)), key=lambda index: vertical[index]) if vertical else int(component.center_x)
    cy = max(range(len(horizontal)), key=lambda index: horizontal[index]) if horizontal else int(component.center_y)
    radius = math.sqrt(component.area / math.pi)
    width_radius = max(component.max_x - component.min_x + 1, 1) / 2.0
    height_radius = max(component.max_y - component.min_y + 1, 1) / 2.0
    radius = (radius + width_radius + height_radius) / 3.0
    return Circle(float(cx), float(cy), float(radius))


def threshold_from_mean(image: ImageData, divisor: float) -> float:
    gray = gray_matrix(image)
    total = image.width * image.height
    mean_intensity = sum(sum(row) for row in gray) / max(total, 1)
    return mean_intensity / max(divisor, 1.01)


def _percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = min(max(q, 0.0), 1.0) * (len(ordered) - 1)
    left = int(math.floor(position))
    right = int(math.ceil(position))
    ratio = position - left
    return ordered[left] * (1.0 - ratio) + ordered[right] * ratio


def _region_values(
    gray: List[List[int]],
    center_x: float,
    center_y: float,
    inner_radius: float = 0.0,
    outer_radius: float | None = None,
) -> list[int]:
    height = len(gray)
    width = len(gray[0]) if height else 0
    if width == 0 or height == 0:
        return []

    if outer_radius is None:
        outer_radius = min(width, height) / 2.0
    inner_sq = inner_radius * inner_radius
    outer_sq = outer_radius * outer_radius

    values: list[int] = []
    for y in range(height):
        dy = y - center_y
        for x in range(width):
            dx = x - center_x
            dist_sq = dx * dx + dy * dy
            if inner_sq <= dist_sq <= outer_sq:
                values.append(gray[y][x])
    return values


def build_dark_mask(
    image: ImageData,
    method: str,
    factor: float,
    sauvola_window: int,
    sauvola_k: float,
) -> tuple[ImageData, float]:
    normalized_method = method.lower()
    if normalized_method == "otsu":
        threshold = float(otsu_threshold(image))
        return threshold_dark_regions(image, threshold), threshold
    if normalized_method == "sauvola":
        return threshold_dark_regions_sauvola(image, window_size=sauvola_window, k=sauvola_k), float("nan")
    threshold = threshold_from_mean(image, factor)
    return threshold_dark_regions(image, threshold), threshold


def focus_pupil_search_region(mask: ImageData) -> ImageData:
    center_x = mask.width / 2.0
    center_y = mask.height * 0.58
    radius_x = max(mask.width * 0.34, 1.0)
    radius_y = max(mask.height * 0.24, 1.0)
    focused_pixels: List[List[tuple[int, int, int]]] = []

    for y, row in enumerate(mask.pixels):
        focused_row: List[tuple[int, int, int]] = []
        norm_y = ((y - center_y) / radius_y) ** 2
        for x, pixel in enumerate(row):
            norm_x = ((x - center_x) / radius_x) ** 2
            inside = norm_x + norm_y <= 1.0
            focused_row.append(pixel if inside else (0, 0, 0))
        focused_pixels.append(focused_row)

    return ImageData(mask.width, mask.height, focused_pixels)


def _circular_samples(gray: List[List[int]], center_x: float, center_y: float, radius: float, angle_samples: int = 96) -> list[float]:
    return [
        sample_gray(
            gray,
            center_x + radius * math.cos(2.0 * math.pi * index / angle_samples),
            center_y + radius * math.sin(2.0 * math.pi * index / angle_samples),
        )
        for index in range(angle_samples)
    ]


def _trimmed_mean(values: list[float], trim_ratio: float = 0.15) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    trim = min(int(len(ordered) * trim_ratio), max((len(ordered) - 1) // 2, 0))
    core = ordered[trim : len(ordered) - trim] if trim else ordered
    return sum(core) / max(len(core), 1)


def _circle_mean(gray: List[List[int]], center_x: float, center_y: float, radius: float, angle_samples: int = 96) -> float:
    return _trimmed_mean(_circular_samples(gray, center_x, center_y, radius, angle_samples=angle_samples))


def _circle_means(gray: List[List[int]], center_x: float, center_y: float, radii: list[float], angle_samples: int = 96) -> list[float]:
    return [_circle_mean(gray, center_x, center_y, radius, angle_samples=angle_samples) for radius in radii]


def _disk_mean(gray: List[List[int]], center_x: float, center_y: float, radius: float, radial_steps: int = 6, angle_samples: int = 64) -> float:
    if radius <= 0:
        return sample_gray(gray, center_x, center_y)
    values: list[float] = [sample_gray(gray, center_x, center_y)]
    for radial_index in range(1, radial_steps + 1):
        sample_radius = radius * radial_index / radial_steps
        values.extend(_circular_samples(gray, center_x, center_y, sample_radius, angle_samples=angle_samples))
    return _trimmed_mean(values, trim_ratio=0.10)


def _radial_profile(gray: List[List[int]], center_x: float, center_y: float, radii: list[float], angle_samples: int = 96) -> list[float]:
    return _circle_means(gray, center_x, center_y, radii, angle_samples=angle_samples)


def _smooth_profile(values: list[float]) -> list[float]:
    if len(values) < 3:
        return values[:]
    smoothed: list[float] = []
    for index, value in enumerate(values):
        left = values[max(index - 1, 0)]
        right = values[min(index + 1, len(values) - 1)]
        smoothed.append((left + 2.0 * value + right) / 4.0)
    return smoothed


def localize_pupil_circle_radial(
    gray: List[List[int]],
    width: int,
    height: int,
    anchor: Circle | None = None,
) -> Circle:
    min_dimension = float(min(width, height))
    default_center_x = anchor.x if anchor is not None else width / 2.0
    default_center_y = anchor.y if anchor is not None else height / 2.0
    default_radius = anchor.radius if anchor is not None else 0.11 * min_dimension

    center_span = max(8.0, min_dimension * (0.06 if anchor is not None else 0.14))
    coarse_step = max(3, int(round(min_dimension / 40.0)))
    fine_step = 1

    min_radius = max(12.0, (anchor.radius * 0.7) if anchor is not None else min_dimension * 0.06)
    max_radius = min(
        min_dimension * 0.24 if anchor is None else anchor.radius * 1.45,
        default_center_x - 4.0,
        default_center_y - 4.0,
        width - 1.0 - default_center_x - 4.0,
        height - 1.0 - default_center_y - 4.0,
    )
    max_radius = max(max_radius, min_radius + 8.0)

    def evaluate(center_x: float, center_y: float, radius_step: float, angle_samples: int, include_contrast: bool) -> tuple[float, Circle]:
        local_max_radius = min(
            max_radius,
            center_x - 4.0,
            center_y - 4.0,
            width - 1.0 - center_x - 4.0,
            height - 1.0 - center_y - 4.0,
        )
        if local_max_radius <= min_radius + radius_step:
            return float("-inf"), Circle(center_x, center_y, default_radius)

        radii: list[float] = []
        radius = min_radius
        while radius <= local_max_radius:
            radii.append(radius)
            radius += radius_step
        raw_profile = _circle_means(gray, center_x, center_y, radii, angle_samples=angle_samples)
        profile = _smooth_profile(raw_profile)
        if len(profile) < 3:
            return float("-inf"), Circle(center_x, center_y, default_radius)

        best_score = float("-inf")
        best_radius = default_radius
        for index in range(1, len(profile) - 1):
            radius = radii[index]
            jump = profile[index + 1] - profile[index - 1]
            score = jump
            if include_contrast:
                inside_mean = _disk_mean(
                    gray,
                    center_x,
                    center_y,
                    max(radius - 2.0 * radius_step, radius * 0.8),
                    radial_steps=4,
                    angle_samples=max(24, angle_samples // 2),
                )
                outside_mean = raw_profile[min(index + 1, len(raw_profile) - 1)]
                contrast = outside_mean - inside_mean
                dark_prior = max(0.15, min(1.0, (125.0 - inside_mean) / 125.0))
                score = (score + 0.6 * contrast) * dark_prior
            if score > best_score:
                best_score = score
                best_radius = radius
        return best_score, Circle(center_x, center_y, best_radius)

    best_score = float("-inf")
    best_circle = Circle(default_center_x, default_center_y, default_radius)

    coarse_radius_step = max(2.0, coarse_step * 0.8)
    for y in range(int(round(default_center_y - center_span)), int(round(default_center_y + center_span)) + 1, coarse_step):
        if y < 6 or y >= height - 6:
            continue
        for x in range(int(round(default_center_x - center_span)), int(round(default_center_x + center_span)) + 1, coarse_step):
            if x < 6 or x >= width - 6:
                continue
            score, circle = evaluate(float(x), float(y), coarse_radius_step, angle_samples=40, include_contrast=False)
            if score > best_score:
                best_score = score
                best_circle = circle

    refine_span = max(2, coarse_step + 1)
    for y in range(int(round(best_circle.y - refine_span)), int(round(best_circle.y + refine_span)) + 1, fine_step):
        if y < 6 or y >= height - 6:
            continue
        for x in range(int(round(best_circle.x - refine_span)), int(round(best_circle.x + refine_span)) + 1, fine_step):
            if x < 6 or x >= width - 6:
                continue
            score, circle = evaluate(float(x), float(y), 1.0, angle_samples=64, include_contrast=True)
            if score > best_score:
                best_score = score
                best_circle = circle

    return best_circle


def score_pupil_component(mask: ImageData, component: ComponentStats) -> float:
    cx = mask.width / 2.0
    cy = mask.height * 0.56
    min_dimension = float(min(mask.width, mask.height))
    image_area = float(mask.width * mask.height)
    target_radius = 0.12 * min_dimension
    radius_sigma = max(0.07 * min_dimension, 1.0)

    bbox_width = max(component.max_x - component.min_x + 1, 1)
    bbox_height = max(component.max_y - component.min_y + 1, 1)
    radius = math.sqrt(component.area / math.pi)
    center_distance = math.hypot(component.center_x - cx, component.center_y - cy) / max(min_dimension, 1.0)
    aspect_ratio = min(bbox_width, bbox_height) / max(bbox_width, bbox_height)
    fill_ratio = component.area / max(bbox_width * bbox_height, 1)
    area_ratio = component.area / max(image_area, 1.0)
    touches_border = (
        component.min_x <= 1
        or component.min_y <= 1
        or component.max_x >= mask.width - 2
        or component.max_y >= mask.height - 2
    )

    size_prior = math.exp(-((radius - target_radius) ** 2) / (2.0 * radius_sigma * radius_sigma))
    oversize_penalty = 1.0 / (1.0 + max(0.0, area_ratio - 0.08) * 50.0)
    centrality = 1.0 / (1.0 + 5.0 * center_distance)
    border_penalty = 0.25 if touches_border else 1.0
    top_penalty = 0.15 if component.center_y < mask.height * 0.28 else 1.0

    return radius * (0.35 + fill_ratio) * (0.35 + aspect_ratio) * size_prior * oversize_penalty * centrality * border_penalty * top_penalty


def _annulus_mean(gray: List[List[int]], center_x: float, center_y: float, inner_radius: float, outer_radius: float) -> float:
    height = len(gray)
    width = len(gray[0]) if height else 0
    if width == 0 or height == 0 or outer_radius <= max(inner_radius, 0.0):
        return sample_gray(gray, center_x, center_y)

    inner_sq = max(inner_radius, 0.0) ** 2
    outer_sq = outer_radius * outer_radius
    x_min = max(int(math.floor(center_x - outer_radius)), 0)
    x_max = min(int(math.ceil(center_x + outer_radius)), width - 1)
    y_min = max(int(math.floor(center_y - outer_radius)), 0)
    y_max = min(int(math.ceil(center_y + outer_radius)), height - 1)

    values: list[int] = []
    for y in range(y_min, y_max + 1):
        dy = y - center_y
        dy_sq = dy * dy
        for x in range(x_min, x_max + 1):
            dx = x - center_x
            dist_sq = dx * dx + dy_sq
            if inner_sq <= dist_sq <= outer_sq:
                values.append(gray[y][x])
    if not values:
        return sample_gray(gray, center_x, center_y)
    return sum(values) / len(values)


def score_pupil_component_photometric(gray: List[List[int]], mask: ImageData, component: ComponentStats) -> float:
    circle = component_to_circle(component)
    component_values = [gray[y][x] for (x, y) in component.pixels]
    component_mean = sum(component_values) / max(len(component_values), 1)
    annulus_mean = _annulus_mean(
        gray,
        circle.x,
        circle.y,
        inner_radius=circle.radius * 1.05,
        outer_radius=circle.radius * 1.9,
    )
    inside_mean = _disk_mean(gray, circle.x, circle.y, max(circle.radius * 0.8, 3.0), radial_steps=4, angle_samples=40)
    ring_mean = _circle_mean(gray, circle.x, circle.y, circle.radius * 1.18, angle_samples=72)
    darkness_contrast = max(annulus_mean - component_mean, 0.0)
    edge_contrast = max(ring_mean - inside_mean, 0.0)
    absolute_darkness = max(125.0 - component_mean, 0.0)

    geometric = score_pupil_component(mask, component)
    return geometric + 0.9 * darkness_contrast + 0.7 * edge_contrast + 0.35 * absolute_darkness


def estimate_pupil_center_from_component(gray: List[List[int]], component: ComponentStats) -> tuple[float, float]:
    weighted_x = 0.0
    weighted_y = 0.0
    total_weight = 0.0
    for x, y in component.pixels:
        weight = max(1.0, 256.0 - gray[y][x])
        weighted_x += x * weight
        weighted_y += y * weight
        total_weight += weight
    if total_weight <= 0:
        return component.center_x, component.center_y
    return weighted_x / total_weight, weighted_y / total_weight


def estimate_pupil_radius_from_center(
    gray: List[List[int]],
    center_x: float,
    center_y: float,
    rough_radius: float,
    min_radius: float = 12.0,
    max_radius: float | None = None,
) -> float:
    height = len(gray)
    width = len(gray[0]) if height else 0
    if width == 0 or height == 0:
        return rough_radius

    if max_radius is None:
        max_radius = rough_radius * 1.35
    max_radius = min(
        max_radius,
        center_x - 4.0,
        center_y - 4.0,
        width - 1.0 - center_x - 4.0,
        height - 1.0 - center_y - 4.0,
    )
    min_radius = max(min_radius, rough_radius * 0.65)
    if max_radius <= min_radius + 2.0:
        return rough_radius

    radii: list[float] = []
    radius = min_radius
    while radius <= max_radius:
        radii.append(radius)
        radius += 1.0

    profile = _smooth_profile(_circle_means(gray, center_x, center_y, radii, angle_samples=96))
    best_score = float("-inf")
    best_radius = rough_radius
    for index in range(1, len(profile) - 1):
        radius = radii[index]
        jump = profile[index + 1] - profile[index - 1]
        inside_mean = _disk_mean(gray, center_x, center_y, max(radius - 2.0, radius * 0.8), radial_steps=4, angle_samples=32)
        outside_mean = profile[min(index + 1, len(profile) - 1)]
        contrast = outside_mean - inside_mean
        dark_prior = max(0.15, min(1.0, (125.0 - inside_mean) / 125.0))
        score = (jump + 0.7 * contrast) * dark_prior
        if score > best_score:
            best_score = score
            best_radius = radius
    return best_radius


def is_suspicious_pupil_circle(circle: Circle, width: int, height: int) -> bool:
    min_dimension = float(min(width, height))
    if circle.radius < 0.045 * min_dimension or circle.radius > 0.24 * min_dimension:
        return True
    if circle.y < height * 0.24 or circle.y > height * 0.82:
        return True
    if circle.x < width * 0.18 or circle.x > width * 0.82:
        return True
    return False


def score_pupil_circle_candidate(gray: List[List[int]], width: int, height: int, circle: Circle) -> float:
    min_dimension = float(min(width, height))
    expected_radius = 0.11 * min_dimension
    sigma = max(0.06 * min_dimension, 1.0)
    inside_mean = _disk_mean(gray, circle.x, circle.y, max(circle.radius * 0.82, 3.0), radial_steps=5, angle_samples=48)
    boundary_mean = _circle_mean(gray, circle.x, circle.y, circle.radius, angle_samples=96)
    outside_mean = _circle_mean(gray, circle.x, circle.y, circle.radius * 1.18, angle_samples=96)
    edge_contrast = max(outside_mean - inside_mean, 0.0)
    ring_contrast = max(outside_mean - boundary_mean, 0.0)
    center_distance = math.hypot(circle.x - width / 2.0, circle.y - height * 0.56) / max(min_dimension, 1.0)
    centrality = 1.0 / (1.0 + 4.0 * center_distance)
    size_prior = math.exp(-((circle.radius - expected_radius) ** 2) / (2.0 * sigma * sigma))
    return (0.75 * edge_contrast + 0.25 * ring_contrast) * centrality * size_prior


def estimate_iris_radius_book(
    gray: List[List[int]],
    pupil: Circle,
    candidate_radius: float | None = None,
    min_scale: float = 1.8,
    max_scale: float = 4.8,
    angle_samples: int = 144,
    excluded_degrees: float = 32.0,
) -> Circle:
    height = len(gray)
    width = len(gray[0]) if height else 0
    min_radius = max(int(pupil.radius * min_scale), int(pupil.radius + 8))
    max_radius = min(
        int(min(width, height) / 2.0),
        int(pupil.radius * max_scale),
        int(min(pupil.x, pupil.y, width - 1 - pupil.x, height - 1 - pupil.y)) - 2,
    )
    if candidate_radius is not None:
        min_radius = max(min_radius, int(candidate_radius - 20))
        max_radius = min(max_radius, int(candidate_radius + 20))
    if max_radius <= min_radius:
        return Circle(pupil.x, pupil.y, float(max(min_radius, pupil.radius * min_scale)))

    valid_angles: list[float] = []
    exclusion = math.radians(excluded_degrees)
    for index in range(angle_samples):
        angle = 2.0 * math.pi * index / angle_samples
        top_diff = abs(((angle - math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        bottom_diff = abs(((angle - 3.0 * math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        if top_diff > exclusion and bottom_diff > exclusion:
            valid_angles.append(angle)

    def side_circle_mean(radius: float) -> float:
        values = [
            sample_gray(gray, pupil.x + radius * math.cos(angle), pupil.y + radius * math.sin(angle))
            for angle in valid_angles
        ]
        return _trimmed_mean(values, trim_ratio=0.10)

    radii = list(range(min_radius, max_radius + 1))
    profile = _smooth_profile([side_circle_mean(float(radius)) for radius in radii])
    best_score = float("-inf")
    best_radius = float(radii[len(radii) // 2])
    for index in range(1, len(profile) - 1):
        radius = float(radii[index])
        jump = profile[index + 1] - profile[index - 1]
        inner_mean = profile[max(index - 1, 0)]
        outer_mean = profile[min(index + 1, len(profile) - 1)]
        contrast = outer_mean - inner_mean
        score = jump + 0.45 * contrast
        if candidate_radius is not None:
            score += max(0.0, 10.0 - abs(radius - candidate_radius)) * 0.05
        if score > best_score:
            best_score = score
            best_radius = radius
    return Circle(pupil.x, pupil.y, best_radius)


def select_pupil_component(mask: ImageData, gray: List[List[int]] | None = None) -> ComponentStats | None:
    components = connected_components(mask)
    if not components:
        return None
    image_area = float(mask.width * mask.height)
    filtered_components = [
        component
        for component in components
        if 0.0008 <= component.area / max(image_area, 1.0) <= 0.16
    ]
    candidate_components = filtered_components or components
    if gray is None:
        return max(candidate_components, key=lambda component: score_pupil_component(mask, component))
    return max(candidate_components, key=lambda component: score_pupil_component_photometric(gray, mask, component))


def refine_pupil_mask(image: ImageData, base_threshold: float, morph_size: int) -> tuple[ImageData, float]:
    gray = gray_matrix(image)
    close_size = max(3, morph_size - 2 if morph_size % 2 == 1 else morph_size - 3)
    center_x = image.width / 2.0
    center_y = image.height / 2.0
    roi_values = _region_values(gray, center_x, center_y, outer_radius=min(image.width, image.height) * 0.28)
    candidates = {
        clamp(base_threshold),
        clamp(_percentile(roi_values, 0.04)),
        clamp(_percentile(roi_values, 0.06)),
        clamp(_percentile(roi_values, 0.08)),
        clamp(_percentile(roi_values, 0.10)),
        clamp(_percentile(roi_values, 0.12)),
        clamp(_percentile(roi_values, 0.15)),
        clamp(_percentile(roi_values, 0.18)),
        clamp(_percentile(roi_values, 0.22)),
        clamp(_percentile(roi_values, 0.26)),
    }

    best_mask: ImageData | None = None
    best_threshold = float(base_threshold)
    best_score = float("-inf")

    for threshold in sorted(candidates):
        candidate_mask = threshold_dark_regions(image, threshold)
        candidate_mask = morph_open(candidate_mask, morph_size)
        candidate_mask = morph_close(candidate_mask, close_size)
        candidate_mask = focus_pupil_search_region(candidate_mask)
        component = select_pupil_component(candidate_mask, gray=gray)
        if component is None:
            continue

        score = score_pupil_component_photometric(gray, candidate_mask, component)

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_mask = mask_from_component(image.width, image.height, component)

    if best_mask is None:
        fallback_mask = threshold_dark_regions(image, base_threshold)
        fallback_mask = morph_open(fallback_mask, morph_size)
        fallback_mask = morph_close(fallback_mask, close_size)
        fallback_mask = focus_pupil_search_region(fallback_mask)
        return fallback_mask, base_threshold

    return best_mask, best_threshold


def score_iris_component(component: ComponentStats, pupil_circle: Circle, min_scale: float, max_scale: float) -> float:
    circle = component_to_circle(component)
    radius_ratio = circle.radius / max(pupil_circle.radius, 1e-6)
    ratio_center = 0.5 * (min_scale + max_scale)
    ratio_sigma = max((max_scale - min_scale) / 2.5, 0.2)
    ratio_prior = math.exp(-((radius_ratio - ratio_center) ** 2) / (2.0 * ratio_sigma * ratio_sigma))
    center_offset = math.hypot(circle.x - pupil_circle.x, circle.y - pupil_circle.y)
    center_penalty = 1.0 / (1.0 + center_offset / max(pupil_circle.radius, 1.0))
    bbox_width = max(component.max_x - component.min_x + 1, 1)
    bbox_height = max(component.max_y - component.min_y + 1, 1)
    fill_ratio = component.area / max(bbox_width * bbox_height, 1)
    return circle.radius * ratio_prior * center_penalty * (0.3 + fill_ratio)


def refine_iris_mask(
    image: ImageData,
    pupil_circle: Circle,
    base_threshold: float,
    morph_size: int,
    min_scale: float,
    max_scale: float,
) -> tuple[ImageData, float]:
    gray = gray_matrix(image)
    roi_values = _region_values(
        gray,
        pupil_circle.x,
        pupil_circle.y,
        inner_radius=max(pupil_circle.radius * 1.05, 1.0),
        outer_radius=pupil_circle.radius * max_scale,
    )
    candidates = {
        clamp(base_threshold),
        clamp(_percentile(roi_values, 0.20)),
        clamp(_percentile(roi_values, 0.25)),
        clamp(_percentile(roi_values, 0.30)),
        clamp(_percentile(roi_values, 0.35)),
        clamp(_percentile(roi_values, 0.40)),
        clamp(_percentile(roi_values, 0.45)),
        clamp(_percentile(roi_values, 0.50)),
    }

    best_mask: ImageData | None = None
    best_threshold = float(base_threshold)
    best_score = float("-inf")
    open_size = max(3, morph_size - 2 if morph_size % 2 == 1 else morph_size - 3)

    for threshold in sorted(candidates):
        candidate_mask = threshold_dark_regions(image, threshold)
        candidate_mask = morph_close(candidate_mask, morph_size)
        candidate_mask = morph_open(candidate_mask, open_size)
        component = largest_component_containing_point(candidate_mask, pupil_circle.x, pupil_circle.y)
        if component is None:
            continue

        score = score_iris_component(component, pupil_circle, min_scale=min_scale, max_scale=max_scale)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_mask = mask_from_component(image.width, image.height, component)

    if best_mask is None:
        fallback_mask = threshold_dark_regions(image, base_threshold)
        fallback_mask = morph_close(fallback_mask, morph_size)
        fallback_mask = morph_open(fallback_mask, open_size)
        return fallback_mask, base_threshold

    return best_mask, best_threshold



def largest_component_containing_point(mask: ImageData, point_x: float, point_y: float) -> ComponentStats | None:
    components = sorted(connected_components(mask), key=lambda component: component.area, reverse=True)
    px = int(round(point_x))
    py = int(round(point_y))
    for component in components:
        if component.min_x <= px <= component.max_x and component.min_y <= py <= component.max_y:
            active = set(component.pixels)
            if (px, py) in active:
                return component
    return None


def component_to_circle(component: ComponentStats) -> Circle:
    radius = math.sqrt(component.area / math.pi)
    width_radius = max(component.max_x - component.min_x + 1, 1) / 2.0
    height_radius = max(component.max_y - component.min_y + 1, 1) / 2.0
    blended = (radius + width_radius + height_radius) / 3.0
    return Circle(component.center_x, component.center_y, blended)


def circular_mask(width: int, height: int, circle: Circle, invert: bool = False) -> ImageData:
    radius_sq = circle.radius * circle.radius
    pixels: list[list[tuple[int, int, int]]] = []
    for y in range(height):
        row: list[tuple[int, int, int]] = []
        for x in range(width):
            dx = x - circle.x
            dy = y - circle.y
            inside = dx * dx + dy * dy <= radius_sq
            value = 255 if inside else 0
            if invert:
                value = 255 - value
            row.append((value, value, value))
        pixels.append(row)
    return ImageData(width, height, pixels)


def annulus_mask(width: int, height: int, inner: Circle, outer: Circle) -> ImageData:
    pixels: list[list[tuple[int, int, int]]] = []
    inner_sq = inner.radius * inner.radius
    outer_sq = outer.radius * outer.radius
    for y in range(height):
        row: list[tuple[int, int, int]] = []
        for x in range(width):
            dx = x - inner.x
            dy = y - inner.y
            dist_sq = dx * dx + dy * dy
            inside = inner_sq <= dist_sq <= outer_sq
            value = 255 if inside else 0
            row.append((value, value, value))
        pixels.append(row)
    return ImageData(width, height, pixels)


def estimate_iris_radius(
    gray: List[List[int]],
    pupil: Circle,
    candidate_radius: float | None = None,
    min_scale: float = 1.8,
    max_scale: float = 4.8,
    radial_step: float = 1.0,
    angle_samples: int = 360,
) -> Circle:
    height = len(gray)
    width = len(gray[0]) if height else 0
    min_radius = max(int(pupil.radius * min_scale), int(pupil.radius + 6))
    max_radius = min(
        int(min(width, height) / 2.0),
        int(pupil.radius * max_scale),
        int(min(pupil.x, pupil.y, width - 1 - pupil.x, height - 1 - pupil.y)),
    )
    if max_radius <= min_radius:
        max_radius = min_radius + 12
    if candidate_radius is not None:
        min_radius = max(min_radius, int(candidate_radius - 18))
        max_radius = min(max_radius, int(candidate_radius + 18))
        if max_radius <= min_radius:
            min_radius = max(int(candidate_radius - 10), int(pupil.radius + 4))
            max_radius = int(candidate_radius + 10)

    side_angles: list[float] = []
    for index in range(angle_samples):
        angle = 2.0 * math.pi * index / angle_samples
        vertical_distance = min(abs(angle - math.pi / 2.0), abs(angle - 3.0 * math.pi / 2.0))
        if vertical_distance > math.radians(35):
            side_angles.append(angle)

    samples: list[tuple[float, float]] = []
    radius = float(min_radius)
    while radius <= float(max_radius):
        values: list[float] = []
        inner_values: list[float] = []
        outer_values: list[float] = []
        for angle in side_angles:
            x = pupil.x + radius * math.cos(angle)
            y = pupil.y + radius * math.sin(angle)
            xi = pupil.x + max(radius - 2.0, pupil.radius + 1.0) * math.cos(angle)
            yi = pupil.y + max(radius - 2.0, pupil.radius + 1.0) * math.sin(angle)
            xo = pupil.x + min(radius + 2.0, max_radius) * math.cos(angle)
            yo = pupil.y + min(radius + 2.0, max_radius) * math.sin(angle)
            values.append(sample_gray(gray, x, y))
            inner_values.append(sample_gray(gray, xi, yi))
            outer_values.append(sample_gray(gray, xo, yo))
        mean_outer = sum(values) / len(values)
        mean_inner = sum(inner_values) / len(inner_values)
        mean_next = sum(outer_values) / len(outer_values)
        gradient = abs(mean_next - mean_inner)
        darkness_term = mean_outer * 0.03
        samples.append((radius, gradient + darkness_term))
        radius += radial_step

    best_radius = max(samples, key=lambda item: item[1])[0]
    return Circle(pupil.x, pupil.y, best_radius)


def estimate_iris_radius_projection(
    iris_mask: ImageData,
    pupil: Circle,
    min_scale: float = 1.8,
    max_scale: float = 4.8,
    angle_samples: int = 360,
) -> Circle:
    mask = binary_matrix(iris_mask)
    height = len(mask)
    width = len(mask[0]) if height else 0
    min_radius = max(int(pupil.radius * min_scale), int(pupil.radius + 6))
    max_radius = min(
        int(min(width, height) / 2.0),
        int(pupil.radius * max_scale),
        int(min(pupil.x, pupil.y, width - 1 - pupil.x, height - 1 - pupil.y)),
    )
    if max_radius <= min_radius:
        max_radius = min_radius + 12

    exclusion = math.radians(35.0)
    valid_angles: list[float] = []
    for index in range(angle_samples):
        angle = 2.0 * math.pi * index / angle_samples
        top_diff = abs(((angle - math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        bottom_diff = abs(((angle - 3.0 * math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        if top_diff > exclusion and bottom_diff > exclusion:
            valid_angles.append(angle)

    radii: list[int] = []
    coverage_profile: list[float] = []
    for radius in range(min_radius, max_radius + 1):
        active = 0
        for angle in valid_angles:
            x = int(round(pupil.x + radius * math.cos(angle)))
            y = int(round(pupil.y + radius * math.sin(angle)))
            if 0 <= x < width and 0 <= y < height and mask[y][x]:
                active += 1
        radii.append(radius)
        coverage_profile.append(active / max(len(valid_angles), 1))

    smoothed: list[float] = []
    for index in range(len(coverage_profile)):
        left = max(0, index - 2)
        right = min(len(coverage_profile), index + 3)
        smoothed.append(sum(coverage_profile[left:right]) / (right - left))

    peak_index = max(range(len(smoothed)), key=lambda idx: smoothed[idx])
    best_index = peak_index
    best_drop = float("-inf")
    for index in range(peak_index, len(smoothed) - 1):
        drop = smoothed[index] - smoothed[index + 1]
        if drop > best_drop:
            best_drop = drop
            best_index = index

    if best_drop <= 0:
        threshold = max(smoothed[peak_index] * 0.55, 0.12)
        for index in range(len(smoothed) - 1, peak_index - 1, -1):
            if smoothed[index] >= threshold:
                best_index = index
                break

    return Circle(pupil.x, pupil.y, float(radii[best_index]))


def estimate_iris_mask(
    enhanced: ImageData,
    pupil_circle: Circle,
    iris_threshold: float,
    morph_size: int = 7,
) -> tuple[ImageData, Circle | None]:
    mask = threshold_dark_regions(enhanced, iris_threshold)
    mask = morph_close(mask, morph_size)
    mask = morph_open(mask, max(3, morph_size - 2 if morph_size % 2 == 1 else morph_size - 3))
    component = largest_component_containing_point(mask, pupil_circle.x, pupil_circle.y)
    if component is None:
        return mask, None
    circle = component_to_circle(component)
    return mask_from_component(enhanced.width, enhanced.height, component), circle


def combine_circles(primary: Circle, secondary: Circle, weight_primary: float = 0.65) -> Circle:
    weight_secondary = 1.0 - weight_primary
    return Circle(
        x=primary.x * weight_primary + secondary.x * weight_secondary,
        y=primary.y * weight_primary + secondary.y * weight_secondary,
        radius=primary.radius * weight_primary + secondary.radius * weight_secondary,
    )


def draw_segmentation_overlay(source: ImageData, pupil: Circle, iris: Circle) -> ImageData:
    image = to_pillow(source)
    draw = ImageDraw.Draw(image)

    for circle, color in ((iris, "#e76f51"), (pupil, "#2a9d8f")):
        box = (
            circle.x - circle.radius,
            circle.y - circle.radius,
            circle.x + circle.radius,
            circle.y + circle.radius,
        )
        draw.ellipse(box, outline=color, width=3)

    draw.line((pupil.x - 6, pupil.y, pupil.x + 6, pupil.y), fill="#264653", width=2)
    draw.line((pupil.x, pupil.y - 6, pupil.x, pupil.y + 6), fill="#264653", width=2)
    return from_pillow(image)


def build_normalized_mask(angular_resolution: int, excluded_degrees: float) -> list[bool]:
    valid: list[bool] = []
    exclusion = math.radians(excluded_degrees)
    for index in range(angular_resolution):
        angle = 2.0 * math.pi * index / angular_resolution
        top_diff = abs(((angle - math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        bottom_diff = abs(((angle - 3.0 * math.pi / 2.0 + math.pi) % (2.0 * math.pi)) - math.pi)
        valid.append(top_diff > exclusion and bottom_diff > exclusion)
    return valid


def unwrap_iris(
    image: ImageData,
    pupil: Circle,
    iris: Circle,
    radial_resolution: int = 64,
    angular_resolution: int = 512,
    excluded_degrees: float = 35.0,
) -> tuple[ImageData, ImageData]:
    gray = gray_matrix(image)
    valid_angles = build_normalized_mask(angular_resolution, excluded_degrees)
    normalized_pixels: List[List[tuple[int, int, int]]] = []
    mask_pixels: List[List[tuple[int, int, int]]] = []

    for radial_index in range(radial_resolution):
        ratio = radial_index / max(radial_resolution - 1, 1)
        row: List[tuple[int, int, int]] = []
        mask_row: List[tuple[int, int, int]] = []
        for angle_index in range(angular_resolution):
            angle = 2.0 * math.pi * angle_index / angular_resolution
            radius = pupil.radius + ratio * (iris.radius - pupil.radius)
            x = pupil.x + radius * math.cos(angle)
            y = pupil.y + radius * math.sin(angle)
            value = clamp(sample_gray(gray, x, y))
            row.append((value, value, value))
            valid = 255 if valid_angles[angle_index] else 0
            mask_row.append((valid, valid, valid))
        normalized_pixels.append(row)
        mask_pixels.append(mask_row)

    return (
        ImageData(angular_resolution, radial_resolution, normalized_pixels),
        ImageData(angular_resolution, radial_resolution, mask_pixels),
    )


def _gaussian_weights(length: int, sigma: float) -> list[float]:
    center = (length - 1) / 2.0
    weights = [math.exp(-((index - center) ** 2) / (2.0 * sigma * sigma)) for index in range(length)]
    total = sum(weights) or 1.0
    return [weight / total for weight in weights]


def _resample_1d(values: list[float], new_length: int) -> list[float]:
    if not values:
        return [0.0] * new_length
    if len(values) == 1:
        return [values[0]] * new_length

    result: list[float] = []
    for index in range(new_length):
        position = index * (len(values) - 1) / max(new_length - 1, 1)
        left = int(math.floor(position))
        right = min(left + 1, len(values) - 1)
        ratio = position - left
        result.append(values[left] * (1.0 - ratio) + values[right] * ratio)
    return result


def _gaussian_window_average(values: list[float], center: float, sigma: float) -> float:
    if not values:
        return 0.0
    radius = max(1, int(math.ceil(3.0 * sigma)))
    weighted_sum = 0.0
    total_weight = 0.0
    for offset in range(-radius, radius + 1):
        index = int(round(center + offset))
        index = min(max(index, 0), len(values) - 1)
        weight = math.exp(-(offset * offset) / (2.0 * sigma * sigma))
        weighted_sum += values[index] * weight
        total_weight += weight
    return weighted_sum / max(total_weight, 1e-9)


def extract_band_signals(
    normalized: ImageData,
    normalized_mask: ImageData,
    bands: int = 8,
    points_per_band: int = 128,
) -> list[list[float]]:
    gray = gray_matrix(normalized)
    mask = binary_matrix(normalized_mask)
    height = normalized.height
    width = normalized.width
    band_height = height / bands
    valid_columns = [index for index in range(width) if mask[0][index]] if height else []
    if not valid_columns:
        valid_columns = list(range(width))
    signals: list[list[float]] = []

    for band_index in range(bands):
        start = int(round(band_index * band_height))
        end = int(round((band_index + 1) * band_height))
        end = max(end, start + 1)
        rows = gray[start:end]
        mask_rows = mask[start:end]
        weights = _gaussian_weights(len(rows), sigma=max(len(rows) / 3.0, 1.0))
        collapsed: list[float] = []

        for x in valid_columns:
            weighted_sum = 0.0
            total_weight = 0.0
            for row_index, row in enumerate(rows):
                if mask_rows[row_index][x]:
                    weighted_sum += row[x] * weights[row_index]
                    total_weight += weights[row_index]
            collapsed.append(weighted_sum / total_weight if total_weight else 0.0)

        if not collapsed:
            collapsed = [0.0] * points_per_band

        angular_sigma = max(len(collapsed) / max(points_per_band * 2.0, 1.0), 1.0)
        signal: list[float] = []
        for point_index in range(points_per_band):
            center = point_index * (len(collapsed) - 1) / max(points_per_band - 1, 1)
            signal.append(_gaussian_window_average(collapsed, center, angular_sigma))
        signals.append(signal)

    return signals


def encode_signal_with_gabor(signal: list[float], frequency: float, beta: float = 0.5) -> list[int]:
    if frequency <= 0:
        raise ValueError("Czestotliwosc Gabora musi byc dodatnia.")

    sigma = max(1.0 / (2.0 * math.pi * frequency), 1e-3)
    radius = max(4, int(math.ceil(3.0 * sigma)))
    bits: list[int] = []
    mean_value = sum(signal) / len(signal) if signal else 0.0
    centered_signal = [value - mean_value for value in signal]

    for center in range(len(centered_signal)):
        response = 0j
        for offset in range(-radius, radius + 1):
            index = (center + offset) % len(centered_signal)
            gaussian = math.exp(-(offset * offset) / (2.0 * sigma * sigma))
            harmonic = cmath.exp(1j * 2.0 * math.pi * frequency * offset)
            response += centered_signal[index] * gaussian * harmonic
        bits.append(1 if response.real >= 0 else 0)
        bits.append(1 if response.imag >= 0 else 0)

    return bits


def encode_iris(normalized: ImageData, normalized_mask: ImageData, frequency: float) -> IrisCode:
    signals = extract_band_signals(normalized, normalized_mask)
    bits: list[int] = []
    for signal in signals:
        bits.extend(encode_signal_with_gabor(signal, frequency=frequency))
    return IrisCode(bits=bits, band_signals=signals)


def hamming_distance(code_a: IrisCode, code_b: IrisCode) -> float:
    if len(code_a.bits) != len(code_b.bits):
        raise ValueError("Kody teczowki musza miec taka sama dlugosc.")
    if not code_a.bits:
        return 1.0
    different = sum(1 for a, b in zip(code_a.bits, code_b.bits) if a != b)
    return different / len(code_a.bits)


def shift_iris_code(code: IrisCode, sample_shift: int) -> IrisCode:
    shifted_bits: list[int] = []
    shifted_signals: list[list[float]] = []
    for signal in code.band_signals:
        if not signal:
            shifted_signals.append(signal)
            continue
        shift = sample_shift % len(signal)
        shifted_signal = signal[-shift:] + signal[:-shift] if shift else signal[:]
        shifted_signals.append(shifted_signal)
        shifted_bits.extend(encode_signal_with_gabor(shifted_signal, frequency=1.0 / 32.0))
    return IrisCode(bits=shifted_bits, band_signals=shifted_signals)


def minimum_hamming_distance(code_a: IrisCode, code_b: IrisCode, max_shift: int = 8, frequency: float = 1.0 / 32.0) -> tuple[float, int]:
    best_distance = float("inf")
    best_shift = 0
    for shift in range(-max_shift, max_shift + 1):
        shifted_bits: list[int] = []
        for signal in code_b.band_signals:
            if not signal:
                continue
            offset = shift % len(signal)
            shifted_signal = signal[-offset:] + signal[:-offset] if offset else signal[:]
            shifted_bits.extend(encode_signal_with_gabor(shifted_signal, frequency=frequency))
        shifted = IrisCode(bits=shifted_bits, band_signals=code_b.band_signals)
        distance = hamming_distance(code_a, shifted)
        if distance < best_distance:
            best_distance = distance
            best_shift = shift
    return best_distance, best_shift


def build_band_preview(code: IrisCode, rows: int = 8, row_height: int = 24, bit_width: int = 2) -> ImageData:
    if not code.bits:
        return ImageData(1, 1, [[(255, 255, 255)]])

    bits_per_row = max(len(code.bits) // max(rows, 1), 1)
    width = bits_per_row * bit_width
    separator_height = 2
    height = rows * row_height + max(rows - 1, 0) * separator_height
    white = (255, 255, 255)
    black = (0, 0, 0)
    divider = (210, 210, 210)
    pixels = [[white for _ in range(width)] for _ in range(height)]

    for row_index in range(rows):
        top = row_index * (row_height + separator_height)
        start = row_index * bits_per_row
        end = min(start + bits_per_row, len(code.bits))
        row_bits = code.bits[start:end]
        if len(row_bits) < bits_per_row:
            row_bits = row_bits + [0] * (bits_per_row - len(row_bits))

        for bit_index, bit in enumerate(row_bits):
            color = black if bit else white
            x0 = bit_index * bit_width
            x1 = min(x0 + bit_width, width)
            for y in range(top, min(top + row_height, height)):
                for x in range(x0, x1):
                    pixels[y][x] = color

        if row_index < rows - 1:
            divider_top = top + row_height
            for y in range(divider_top, min(divider_top + separator_height, height)):
                for x in range(width):
                    pixels[y][x] = divider

    return ImageData(width, height, pixels)


def analyze_iris_image(
    source: ImageData,
    pupil_binary_method: str = "mean",
    pupil_threshold_factor: float = 3.6,
    pupil_morph_size: int = 5,
    iris_binary_method: str = "mean",
    iris_threshold_factor: float = 1.65,
    iris_morph_size: int = 9,
    iris_detection_method: str = "autorska",
    iris_min_scale: float = 1.8,
    iris_max_scale: float = 4.8,
    radial_resolution: int = 64,
    angular_resolution: int = 512,
    excluded_degrees: float = 35.0,
    gabor_frequency: float = 1.0 / 32.0,
    pupil_sauvola_window: int = 15,
    pupil_sauvola_k: float = 0.2,
    iris_sauvola_window: int = 21,
    iris_sauvola_k: float = 0.18,
) -> IrisAnalysis:
    grayscale = to_grayscale(source)
    enhanced = histogram_equalization(grayscale)
    pupil_gray = gray_matrix(grayscale)
    iris_gray = gray_matrix(enhanced)
    pupil_close_size = max(3, pupil_morph_size - 2 if pupil_morph_size % 2 == 1 else pupil_morph_size - 3)
    pupil_binary, pupil_threshold = build_dark_mask(
        grayscale,
        method=pupil_binary_method,
        factor=pupil_threshold_factor,
        sauvola_window=pupil_sauvola_window,
        sauvola_k=pupil_sauvola_k,
    )
    focused_pupil_binary = focus_pupil_search_region(pupil_binary)
    rough_component: ComponentStats | None = None
    if math.isnan(pupil_threshold):
        pupil_morphology = morph_open(focused_pupil_binary, pupil_morph_size)
        pupil_morphology = morph_close(pupil_morphology, pupil_close_size)
        rough_component = select_pupil_component(pupil_morphology, gray=pupil_gray)
        pupil_mask = (
            mask_from_component(grayscale.width, grayscale.height, rough_component)
            if rough_component is not None
            else pupil_morphology
        )
    else:
        pupil_mask, pupil_threshold = refine_pupil_mask(
            grayscale,
            base_threshold=pupil_threshold,
            morph_size=pupil_morph_size,
        )
        pupil_mask = focus_pupil_search_region(pupil_mask)
        rough_component = select_pupil_component(pupil_mask, gray=pupil_gray)
        if rough_component is not None:
            pupil_mask = mask_from_component(grayscale.width, grayscale.height, rough_component)
        pupil_morphology = pupil_mask
    if pupil_binary_method.lower() == "sauvola" and rough_component is not None:
        mean_threshold = threshold_from_mean(grayscale, pupil_threshold_factor)
        fallback_morphology = threshold_dark_regions(grayscale, mean_threshold)
        fallback_morphology = morph_open(fallback_morphology, pupil_morph_size)
        fallback_morphology = morph_close(fallback_morphology, pupil_close_size)
        fallback_morphology = focus_pupil_search_region(fallback_morphology)
        fallback_component = select_pupil_component(fallback_morphology, gray=pupil_gray)
        if fallback_component is not None:
            sauvola_score = score_pupil_component_photometric(pupil_gray, pupil_morphology, rough_component)
            fallback_score = score_pupil_component_photometric(pupil_gray, fallback_morphology, fallback_component)
            if fallback_score > sauvola_score * 1.02:
                rough_component = fallback_component
                pupil_morphology = fallback_morphology
                pupil_mask = mask_from_component(grayscale.width, grayscale.height, rough_component)
                pupil_threshold = mean_threshold
    if rough_component is None:
        raise ValueError("Nie udalo sie odnalezc zrenicy. Sprobuj zmienic parametry binaryzacji.")
    rough_circle = estimate_pupil_circle(pupil_mask, rough_component)
    radial_anchor = None if is_suspicious_pupil_circle(rough_circle, grayscale.width, grayscale.height) else rough_circle
    radial_candidate = localize_pupil_circle_radial(pupil_gray, grayscale.width, grayscale.height, anchor=radial_anchor)
    if radial_anchor is None:
        pupil_circle = radial_candidate
    else:
        pupil_center_x, pupil_center_y = estimate_pupil_center_from_component(pupil_gray, rough_component)
        pupil_radius = estimate_pupil_radius_from_center(
            pupil_gray,
            pupil_center_x,
            pupil_center_y,
            rough_radius=rough_circle.radius,
            min_radius=max(8.0, rough_circle.radius * 0.55),
            max_radius=min(
                max(rough_circle.radius * 1.45, min(grayscale.width, grayscale.height) * 0.14),
                min(grayscale.width, grayscale.height) * 0.19,
            ),
        )
        component_candidate = Circle(pupil_center_x, pupil_center_y, pupil_radius)
        component_score = score_pupil_circle_candidate(pupil_gray, grayscale.width, grayscale.height, component_candidate)
        radial_score = score_pupil_circle_candidate(pupil_gray, grayscale.width, grayscale.height, radial_candidate)
        pupil_circle = radial_candidate if radial_score > component_score else component_candidate
    pupil_mask = circular_mask(grayscale.width, grayscale.height, pupil_circle)
    iris_binary, iris_threshold = build_dark_mask(
        enhanced,
        method=iris_binary_method,
        factor=iris_threshold_factor,
        sauvola_window=iris_sauvola_window,
        sauvola_k=iris_sauvola_k,
    )
    if math.isnan(iris_threshold):
        iris_morphology = morph_close(iris_binary, iris_morph_size)
        iris_morphology = morph_open(
            iris_morphology,
            max(3, iris_morph_size - 2 if iris_morph_size % 2 == 1 else iris_morph_size - 3),
        )
        iris_mask_candidate = iris_morphology
    else:
        iris_mask_candidate, iris_threshold = refine_iris_mask(
            enhanced,
            pupil_circle=pupil_circle,
            base_threshold=iris_threshold,
            morph_size=iris_morph_size,
            min_scale=iris_min_scale,
            max_scale=iris_max_scale,
        )
        iris_morphology = iris_mask_candidate
    iris_component = largest_component_containing_point(iris_mask_candidate, pupil_circle.x, pupil_circle.y)
    iris_circle_from_mask = component_to_circle(iris_component) if iris_component is not None else None

    iris_circle_custom = estimate_iris_radius_book(
        iris_gray,
        pupil_circle,
        candidate_radius=iris_circle_from_mask.radius if iris_circle_from_mask else None,
        min_scale=iris_min_scale,
        max_scale=iris_max_scale,
    )
    iris_circle_projection = estimate_iris_radius_projection(
        iris_mask_candidate,
        pupil_circle,
        min_scale=iris_min_scale,
        max_scale=iris_max_scale,
    )
    detection_method = iris_detection_method.lower()
    if detection_method in {"projekcje", "projection", "projections"}:
        iris_circle = iris_circle_projection
    elif detection_method == "mask" and iris_circle_from_mask is not None:
        iris_circle = iris_circle_from_mask
    elif detection_method == "radial":
        iris_circle = iris_circle_custom
    elif detection_method == "hybrid" and iris_circle_from_mask is not None:
        iris_circle = combine_circles(iris_circle_projection, iris_circle_custom, weight_primary=0.72)
        iris_circle = combine_circles(iris_circle, iris_circle_from_mask, weight_primary=0.88)
    elif detection_method == "hybrid":
        iris_circle = combine_circles(iris_circle_projection, iris_circle_custom, weight_primary=0.72)
    else:
        iris_circle = iris_circle_custom

    max_border_radius = min(
        pupil_circle.x - 2.0,
        pupil_circle.y - 2.0,
        enhanced.width - 1.0 - pupil_circle.x - 2.0,
        enhanced.height - 1.0 - pupil_circle.y - 2.0,
    )
    min_allowed_iris = max(pupil_circle.radius * max(iris_min_scale, 1.2), pupil_circle.radius + 8.0)
    max_allowed_iris = min(pupil_circle.radius * max(iris_max_scale, 1.2), max_border_radius)
    if max_allowed_iris <= min_allowed_iris:
        max_allowed_iris = min_allowed_iris + 1.0
    iris_radius = min(max(iris_circle.radius, min_allowed_iris), max_allowed_iris)
    iris_circle = Circle(pupil_circle.x, pupil_circle.y, iris_radius)

    iris_mask = annulus_mask(enhanced.width, enhanced.height, pupil_circle, iris_circle)

    normalized, normalized_mask = unwrap_iris(
        enhanced,
        pupil_circle,
        iris_circle,
        radial_resolution=radial_resolution,
        angular_resolution=angular_resolution,
        excluded_degrees=excluded_degrees,
    )
    iris_code = encode_iris(normalized, normalized_mask, gabor_frequency)
    band_preview = build_band_preview(iris_code)
    overlay = draw_segmentation_overlay(source, pupil_circle, iris_circle)

    pupil_threshold_text = "local" if math.isnan(pupil_threshold) else f"{pupil_threshold:.1f}"
    iris_threshold_text = "local" if math.isnan(iris_threshold) else f"{iris_threshold:.1f}"
    summary = (
        f"Zrenica: ({pupil_circle.x:.1f}, {pupil_circle.y:.1f}), r={pupil_circle.radius:.1f}, "
        f"bin={pupil_binary_method}, Tp={pupil_threshold_text} | "
        f"Teczowka: r={iris_circle.radius:.1f}, bin={iris_binary_method}, det={iris_detection_method}, "
        f"Ti={iris_threshold_text} | Kod: {len(iris_code.bits)} bitow"
    )
    return IrisAnalysis(
        grayscale=grayscale,
        enhanced=enhanced,
        pupil_mask=pupil_mask,
        pupil_binary=focused_pupil_binary,
        pupil_morphology=pupil_morphology,
        iris_mask=iris_mask,
        iris_binary=iris_binary,
        iris_morphology=iris_morphology,
        iris_mask_candidate=iris_mask_candidate,
        pupil_circle=pupil_circle,
        iris_circle=iris_circle,
        overlay=overlay,
        normalized_iris=normalized,
        normalized_mask=normalized_mask,
        band_preview=band_preview,
        iris_code=iris_code,
        pupil_threshold=pupil_threshold,
        iris_threshold=iris_threshold,
        pupil_binary_method=pupil_binary_method,
        iris_binary_method=iris_binary_method,
        iris_detection_method=iris_detection_method,
        summary=summary,
    )
