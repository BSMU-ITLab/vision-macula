from __future__ import annotations

import cv2
import numpy as np

LIGHT_PAGE_MIN_FRACTION = 0.3
MIN_AREA_FRACTION_ON_LIGHT_PAGE = 0.01
MIN_AREA_FRACTION_IN_FRAME = 0.05
MIN_FILL_FRACTION = 0.9
ASPECT_RANGE = (1.0, 3.5)
FRAME_LINE_MIN_FRACTION = 0.3
FRAME_SIDE_MIN_FRACTION = 0.5
FLAT_ROW_MIN_FRACTION = 0.8
FLAT_ROW_MIN_VALUE = 25
BORDER_LINE_MAX_VALUE = 8
BORDER_LINE_MAX_FRACTION = 0.01


def find_bscan_regions(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image[..., :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    if (gray > 230).mean() > LIGHT_PAGE_MIN_FRACTION:
        regions = [_without_border_line(gray, *region) for region in _gray_regions_on_light_page(hsv)]
    else:
        regions = _regions_in_green_frames(hsv, gray)
    return _in_reading_order(regions)


def _gray_regions_on_light_page(hsv: np.ndarray) -> list[tuple[int, int, int, int]]:
    page_h, page_w = hsv.shape[:2]
    gray_content = ((hsv[..., 2] < 225) & (hsv[..., 1] < 60)).astype(np.uint8)
    kernel_size = max(3, round(min(page_h, page_w) / 500))
    gray_content = cv2.morphologyEx(gray_content, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8))

    contours, _ = cv2.findContours(gray_content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            w * h > MIN_AREA_FRACTION_ON_LIGHT_PAGE * page_w * page_h
            and 1.3 < w / h < ASPECT_RANGE[1]
            and cv2.contourArea(contour) / (w * h) > MIN_FILL_FRACTION
        ):
            regions.append((x, y, w, h))
    return regions


def _without_border_line(gray: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    max_width = max(2, round(BORDER_LINE_MAX_FRACTION * w))
    column_means = gray[y : y + h, x : x + w].mean(axis=0)

    def line_width(means: np.ndarray) -> int:
        start = 0
        while start < max_width and means[start] > BORDER_LINE_MAX_VALUE:
            start += 1
        end = start
        while end < start + max_width and means[end] <= BORDER_LINE_MAX_VALUE:
            end += 1
        return end if end > start else 0

    line = max(line_width(column_means), line_width(column_means[::-1]))
    return x + line, y + line, w - 2 * line, h - 2 * line


def _regions_in_green_frames(hsv: np.ndarray, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    page_h, page_w = hsv.shape[:2]
    green = cv2.inRange(hsv, (45, 120, 120), (75, 255, 255))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        is_large = w * h > MIN_AREA_FRACTION_IN_FRAME * page_w * page_h
        if is_large and ASPECT_RANGE[0] < w / h < ASPECT_RANGE[1] and _is_rectangle_outline(green > 0, x, y, w, h):
            region = _inside_frame_line(green > 0, x, y, w, h)
            regions.append(_without_flat_rows(gray, *region))
    return regions


def _is_rectangle_outline(frame: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    sides = (frame[y, x : x + w], frame[y + h - 1, x : x + w], frame[y : y + h, x], frame[y : y + h, x + w - 1])
    return all(side.mean() > FRAME_SIDE_MIN_FRACTION for side in sides)


def _without_flat_rows(gray: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    def is_flat(row: np.ndarray) -> bool:
        counts = np.bincount(row)
        return counts.argmax() > FLAT_ROW_MIN_VALUE and counts.max() > FLAT_ROW_MIN_FRACTION * row.size

    margin = w // 10
    y0, y1 = y, y + h
    while y1 - y0 > 2 and is_flat(gray[y1 - 1, x + margin : x + w - margin]):
        y1 -= 1
    while y1 - y0 > 2 and is_flat(gray[y0, x + margin : x + w - margin]):
        y0 += 1
    if y1 < y + h:
        y1 -= 1
    return x, y0, w, y1 - y0


def _inside_frame_line(frame: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = x, y, x + w, y + h
    while x1 - x0 > 2 and frame[y0:y1, x0].mean() > FRAME_LINE_MIN_FRACTION:
        x0 += 1
    while x1 - x0 > 2 and frame[y0:y1, x1 - 1].mean() > FRAME_LINE_MIN_FRACTION:
        x1 -= 1
    while y1 - y0 > 2 and frame[y0, x0:x1].mean() > FRAME_LINE_MIN_FRACTION:
        y0 += 1
    while y1 - y0 > 2 and frame[y1 - 1, x0:x1].mean() > FRAME_LINE_MIN_FRACTION:
        y1 -= 1
    return x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2


def _in_reading_order(regions: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    rows: list[list[tuple[int, int, int, int]]] = []
    for region in sorted(regions, key=lambda r: r[1]):
        if rows and region[1] < rows[-1][0][1] + rows[-1][0][3] / 2:
            rows[-1].append(region)
        else:
            rows.append([region])
    return [region for row in rows for region in sorted(row, key=lambda r: r[0])]
