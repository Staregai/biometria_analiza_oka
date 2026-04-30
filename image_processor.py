from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image

Pixel = Tuple[int, int, int]


def clamp(value: float, minimum: int = 0, maximum: int = 255) -> int:
    rounded = int(round(value))
    if rounded < minimum:
        return minimum
    if rounded > maximum:
        return maximum
    return rounded


@dataclass
class ImageData:
    width: int
    height: int
    pixels: List[List[Pixel]]

    def copy(self) -> "ImageData":
        return ImageData(
            self.width,
            self.height,
            [[(r, g, b) for (r, g, b) in row] for row in self.pixels],
        )

    def map_pixels(self, fn) -> "ImageData":
        return ImageData(
            self.width,
            self.height,
            [[fn(x, y, pixel) for x, pixel in enumerate(row)] for y, row in enumerate(self.pixels)],
        )


def from_pillow(image: Image.Image) -> ImageData:
    rgb = image.convert("RGB")
    width, height = rgb.size
    data = list(rgb.getdata())
    pixels = [data[y * width : (y + 1) * width] for y in range(height)]
    return ImageData(width, height, pixels)


def to_pillow(image_data: ImageData) -> Image.Image:
    image = Image.new("RGB", (image_data.width, image_data.height))
    image.putdata([pixel for row in image_data.pixels for pixel in row])
    return image


def rgb_to_gray_value(pixel: Pixel, method: str = "luma") -> int:
    r, g, b = pixel
    if method == "average":
        return (r + g + b) // 3
    if method == "max":
        return max(r, g, b)
    if method == "minmax":
        return (max(r, g, b) + min(r, g, b)) // 2
    return (299 * r + 587 * g + 114 * b) // 1000


def to_grayscale(image: ImageData, method: str = "luma") -> ImageData:
    result: List[List[Pixel]] = []
    for row in image.pixels:
        gray_row: List[Pixel] = []
        for pixel in row:
            gray = rgb_to_gray_value(pixel, method)
            gray_row.append((gray, gray, gray))
        result.append(gray_row)
    return ImageData(image.width, image.height, result)


def gray_matrix(image: ImageData) -> List[List[int]]:
    gray = to_grayscale(image)
    return [[pixel[0] for pixel in row] for row in gray.pixels]


def histogram_equalization(image: ImageData) -> ImageData:
    gray = to_grayscale(image)
    hist = [0] * 256
    total = gray.width * gray.height

    for row in gray.pixels:
        for value, _, _ in row:
            hist[value] += 1

    cumulative = 0
    cdf = [0] * 256
    for index, count in enumerate(hist):
        cumulative += count
        cdf[index] = cumulative

    cdf_min = next((value for value in cdf if value > 0), 0)
    if total == cdf_min:
        return gray

    def equalize(_x: int, _y: int, pixel: Pixel) -> Pixel:
        value = pixel[0]
        mapped = clamp((cdf[value] - cdf_min) * 255.0 / (total - cdf_min))
        return (mapped, mapped, mapped)

    return gray.map_pixels(equalize)


def threshold_dark_regions(image: ImageData, threshold: float) -> ImageData:
    gray = to_grayscale(image)
    return gray.map_pixels(lambda _x, _y, p: ((255, 255, 255) if p[0] <= threshold else (0, 0, 0)))


def otsu_threshold(image: ImageData) -> int:
    gray = to_grayscale(image)
    histogram = [0] * 256
    total = gray.width * gray.height
    for row in gray.pixels:
        for value, _, _ in row:
            histogram[value] += 1

    total_sum = sum(index * count for index, count in enumerate(histogram))
    sum_background = 0
    weight_background = 0
    max_variance = -1.0
    best_threshold = 0

    for threshold, count in enumerate(histogram):
        weight_background += count
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += threshold * count
        mean_background = sum_background / weight_background
        mean_foreground = (total_sum - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if variance > max_variance:
            max_variance = variance
            best_threshold = threshold
    return best_threshold


def threshold_dark_regions_sauvola(
    image: ImageData,
    window_size: int = 15,
    k: float = 0.2,
    r: float = 128.0,
) -> ImageData:
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("Rozmiar okna Sauvoli musi byc nieparzysty i >= 3.")
    gray = to_grayscale(image)
    radius = window_size // 2
    result: List[List[Pixel]] = []

    for y in range(gray.height):
        row: List[Pixel] = []
        for x in range(gray.width):
            values: List[int] = []
            for ny in range(y - radius, y + radius + 1):
                sy = min(max(ny, 0), gray.height - 1)
                for nx in range(x - radius, x + radius + 1):
                    sx = min(max(nx, 0), gray.width - 1)
                    values.append(gray.pixels[sy][sx][0])
            local_mean = sum(values) / len(values)
            local_variance = sum((value - local_mean) ** 2 for value in values) / len(values)
            local_std = math.sqrt(local_variance)
            threshold = local_mean * (1.0 + k * ((local_std / r) - 1.0))
            pixel_value = 255 if gray.pixels[y][x][0] <= threshold else 0
            row.append((pixel_value, pixel_value, pixel_value))
        result.append(row)

    return ImageData(gray.width, gray.height, result)


def _morphology_indices(length: int, size: int) -> List[List[int]]:
    radius = size // 2
    return [
        [min(max(index + shift - radius, 0), length - 1) for shift in range(size)]
        for index in range(length)
    ]


def _validate_morphology_size(size: int) -> None:
    if size < 3 or size % 2 == 0:
        raise ValueError("Rozmiar elementu strukturalnego musi byc nieparzysty i >= 3.")


def morph_dilate(image: ImageData, size: int = 3) -> ImageData:
    _validate_morphology_size(size)
    gray = to_grayscale(image)
    y_indices = _morphology_indices(gray.height, size)
    x_indices = _morphology_indices(gray.width, size)
    result: List[List[Pixel]] = []

    for y in range(gray.height):
        row: List[Pixel] = []
        for x in range(gray.width):
            value = 0
            for sy in y_indices[y]:
                source_row = gray.pixels[sy]
                for sx in x_indices[x]:
                    value = max(value, source_row[sx][0])
            row.append((value, value, value))
        result.append(row)

    return ImageData(gray.width, gray.height, result)


def morph_erode(image: ImageData, size: int = 3) -> ImageData:
    _validate_morphology_size(size)
    gray = to_grayscale(image)
    y_indices = _morphology_indices(gray.height, size)
    x_indices = _morphology_indices(gray.width, size)
    result: List[List[Pixel]] = []

    for y in range(gray.height):
        row: List[Pixel] = []
        for x in range(gray.width):
            value = 255
            for sy in y_indices[y]:
                source_row = gray.pixels[sy]
                for sx in x_indices[x]:
                    value = min(value, source_row[sx][0])
            row.append((value, value, value))
        result.append(row)

    return ImageData(gray.width, gray.height, result)


def morph_open(image: ImageData, size: int = 3) -> ImageData:
    return morph_dilate(morph_erode(image, size), size)


def morph_close(image: ImageData, size: int = 3) -> ImageData:
    return morph_erode(morph_dilate(image, size), size)


def binary_matrix(image: ImageData) -> List[List[bool]]:
    gray = to_grayscale(image)
    return [[pixel[0] >= 128 for pixel in row] for row in gray.pixels]


@dataclass
class ComponentStats:
    area: int
    min_x: int
    min_y: int
    max_x: int
    max_y: int
    center_x: float
    center_y: float
    pixels: list[tuple[int, int]]


def connected_components(mask: ImageData) -> List[ComponentStats]:
    matrix = binary_matrix(mask)
    height = len(matrix)
    width = len(matrix[0]) if height else 0
    visited = [[False for _ in range(width)] for _ in range(height)]
    components: list[ComponentStats] = []

    for y in range(height):
        for x in range(width):
            if not matrix[y][x] or visited[y][x]:
                continue

            queue_points: deque[tuple[int, int]] = deque([(x, y)])
            visited[y][x] = True
            pixels: list[tuple[int, int]] = []

            while queue_points:
                px, py = queue_points.popleft()
                pixels.append((px, py))
                for ny in range(max(py - 1, 0), min(py + 2, height)):
                    for nx in range(max(px - 1, 0), min(px + 2, width)):
                        if matrix[ny][nx] and not visited[ny][nx]:
                            visited[ny][nx] = True
                            queue_points.append((nx, ny))

            xs = [point[0] for point in pixels]
            ys = [point[1] for point in pixels]
            components.append(
                ComponentStats(
                    area=len(pixels),
                    min_x=min(xs),
                    min_y=min(ys),
                    max_x=max(xs),
                    max_y=max(ys),
                    center_x=sum(xs) / len(xs),
                    center_y=sum(ys) / len(ys),
                    pixels=pixels,
                )
            )

    return components


def mask_from_component(width: int, height: int, component: ComponentStats) -> ImageData:
    active = set(component.pixels)
    pixels: List[List[Pixel]] = []
    for y in range(height):
        row: List[Pixel] = []
        for x in range(width):
            value = 255 if (x, y) in active else 0
            row.append((value, value, value))
        pixels.append(row)
    return ImageData(width, height, pixels)


def largest_central_component(mask: ImageData) -> ComponentStats | None:
    components = connected_components(mask)
    if not components:
        return None

    cx = mask.width / 2.0
    cy = mask.height / 2.0

    def score(component: ComponentStats) -> float:
        distance = math.hypot(component.center_x - cx, component.center_y - cy)
        return component.area - 1.8 * distance

    return max(components, key=score)


def projections_from_mask(mask: ImageData) -> tuple[list[int], list[int]]:
    matrix = binary_matrix(mask)
    horizontal = [0] * mask.height
    vertical = [0] * mask.width

    for y, row in enumerate(matrix):
        for x, active in enumerate(row):
            if active:
                horizontal[y] += 1
                vertical[x] += 1

    return horizontal, vertical


def sample_gray(gray: List[List[int]], x: float, y: float) -> float:
    height = len(gray)
    width = len(gray[0]) if height else 0
    if width == 0 or height == 0:
        return 0.0

    x = min(max(x, 0.0), width - 1.0)
    y = min(max(y, 0.0), height - 1.0)
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    dx = x - x0
    dy = y - y0

    v00 = gray[y0][x0]
    v10 = gray[y0][x1]
    v01 = gray[y1][x0]
    v11 = gray[y1][x1]

    top = v00 * (1.0 - dx) + v10 * dx
    bottom = v01 * (1.0 - dx) + v11 * dx
    return top * (1.0 - dy) + bottom * dy
