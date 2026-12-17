import base64
import cv2
import numpy as np


def encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _binarize(gray: np.ndarray) -> tuple[np.ndarray, str]:
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    pad = max(1, min(8, h // 10, w // 10))
    border = np.concatenate([
        blur[:pad, :].ravel(),
        blur[-pad:, :].ravel(),
        blur[:, :pad].ravel(),
        blur[:, -pad:].ravel(),
    ])
    border_median = float(np.median(border))
    border_std = float(np.std(border))

    if border_median < 127.0:
        # Dark background, light ink
        if border_std < 18.0:
            _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mode = "dark/otsu"
        else:
            block = max(31, (min(h, w) // 16) | 1)
            binary = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, -12
            )
            mode = "dark/adaptive"
    else:
        # Light paper/canvas, dark ink
        if border_std < 15.0:
            _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            mode = "light/otsu"
        else:
            block = max(31, (min(h, w) // 16) | 1)
            binary = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15
            )
            mode = "light/adaptive"

    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return binary, mode


def _sort_boxes_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    heights = sorted(b[3] for b in boxes)
    median_h = heights[len(heights) // 2]
    row_threshold = median_h * 0.6

    # Group into horizontal lines by vertical center
    by_y = sorted(boxes, key=lambda b: b[1] + b[3] / 2.0)
    rows: list[list[tuple[int, int, int, int]]] = []
    row_centers: list[float] = []

    for box in by_y:
        cy = box[1] + box[3] / 2.0
        if not rows or abs(cy - row_centers[-1]) > row_threshold:
            rows.append([box])
            row_centers.append(cy)
        else:
            rows[-1].append(box)
            row_centers[-1] = float(np.mean([b[1] + b[3] / 2.0 for b in rows[-1]]))

    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b[0]))
    return ordered


def _to_mnist_crop(binary: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, bw, bh = box
    roi = binary[y : y + bh, x : x + bw]

    # Fit largest side into 20px while preserving aspect ratio (keeps '1' narrow)
    if bw > bh:
        new_w = 20
        new_h = max(1, int(round(bh * 20.0 / bw)))
    else:
        new_h = 20
        new_w = max(1, int(round(bw * 20.0 / bh)))

    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Lightly normalize dim anti-aliased strokes after resize
    max_val = int(resized.max())
    if 0 < max_val < 200:
        resized = np.clip(resized.astype(np.float32) * (255.0 / max_val), 0, 255).astype(np.uint8)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # Shift digit so center of mass sits at (14, 14), clamped to avoid clipping
    moments = cv2.moments(canvas)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dx = max(-4, min(4, int(round(14.0 - cx))))
        dy = max(-4, min(4, int(round(14.0 - cy))))
        shift = np.float32([[1, 0, dx], [0, 1, dy]])
        canvas = cv2.warpAffine(canvas, shift, (28, 28), flags=cv2.INTER_LINEAR)

    return canvas


def segment_digits(image_bytes: bytes) -> dict:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image file")

    h, w = img.shape[:2]
    max_dim = 1200
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(
            img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary, mode = _binarize(gray)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(35, int(h * w * 0.00025))
    min_h = max(12, int(h * 0.05))

    raw_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if area < min_area or bh < min_h:
            continue
        if bw > w * 0.92 and bh > h * 0.92:
            continue
        if bw > bh * 4.5 or bw < 3:
            continue
        raw_boxes.append((x, y, bw, bh))

    ordered_boxes = _sort_boxes_reading_order(raw_boxes)

    crops = []
    for box in ordered_boxes:
        canvas = _to_mnist_crop(binary, box)
        tensor = (canvas.astype(np.float32) / 255.0)[np.newaxis, :, :]
        crops.append({
            "bbox": {"x": box[0], "y": box[1], "w": box[2], "h": box[3]},
            "crop_b64": encode_png_b64(canvas),
            "tensor": tensor,
        })

    return {
        "image_width": w,
        "image_height": h,
        "original_b64": encode_png_b64(img),
        "binary_b64": encode_png_b64(binary),
        "preprocess_mode": mode,
        "crops": crops,
    }