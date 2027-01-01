"""Document-degradation augmentations for training (Augraphy-equivalent, pure OpenCV/NumPy)."""

import random

import cv2
import numpy as np

from homr.type_definitions import NDArray

_rng = np.random.default_rng()
_LUT_BASE = np.arange(256, dtype=np.float32)

_recent_images: list[NDArray] = []
_max_recent_images = 30


def _remember_image(image: NDArray) -> None:
    if len(_recent_images) >= _max_recent_images:
        _recent_images.pop(0)
    _recent_images.append(image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def fast_brightness(image: NDArray, brightness_range: tuple[float, float] = (0.5, 1.5)) -> NDArray:
    """Scale brightness using a 256-entry cv2.LUT."""
    value = random.uniform(brightness_range[0], brightness_range[1])
    lut = np.clip(_LUT_BASE * value, 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def fast_lighting_gradient(
    image: NDArray,
    max_brightness: int = 255,
    min_brightness: int = 0,
    transparency: float = 0.92,
) -> NDArray:
    """Apply a directional gaussian lighting gradient directly at image size."""
    height, width = image.shape[:2]
    pos_x = random.randint(0, width)
    pos_y = random.randint(0, height)
    direction = random.randint(0, 360)

    angle = np.deg2rad(direction)
    dx = np.arange(width, dtype=np.float32) - pos_x
    dy = np.arange(height, dtype=np.float32) - pos_y
    distance = np.float32(np.sin(angle)) * dx[None, :] + np.float32(np.cos(angle)) * dy[:, None]
    radius = np.float32(max(1.0, height / 3.0))
    brightness = np.exp(np.float32(-0.5) * np.square(distance / radius))
    mask = 255 - (brightness * (max_brightness - min_brightness) + min_brightness).astype(np.uint8)

    if image.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    lit = cv2.multiply(image, mask, scale=1 / 255)
    return cv2.addWeighted(image, transparency, lit, 1.0 - transparency, 0)


def fast_bleed_through(
    image: NDArray,
    intensity_range: tuple[float, float] = (0.5, 1.0),
    ksize: tuple[int, int] = (17, 17),
    sigma_x: float = 1.0,
    alpha: float = 0.2,
    offsets: tuple[int, int] = (20, 20),
) -> NDArray:
    """Simulate reverse-side ink bleed-through from recent images in memory."""
    ysize, xsize = image.shape[:2]
    if _recent_images:
        fg = _recent_images[random.randint(0, len(_recent_images) - 1)]
        if fg.shape[0] != ysize or fg.shape[1] != xsize:
            fg = cv2.resize(fg, (xsize, ysize), interpolation=cv2.INTER_AREA)
    else:
        fg = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Flip left-right only; top-bottom would invert notation unrealistically
    fg = cv2.flip(fg, 1)

    ox, oy = offsets
    if ox > 0 or oy > 0:
        dx = random.randint(-ox, ox) if ox > 0 else 0
        dy = random.randint(-oy, oy) if oy > 0 else 0
        if dx != 0 or dy != 0:
            shifted = np.full_like(fg, 255)
            src_x0, dst_x0 = (max(0, -dx), max(0, dx))
            src_y0, dst_y0 = (max(0, -dy), max(0, dy))
            w = xsize - abs(dx)
            h = ysize - abs(dy)
            if w > 0 and h > 0:
                shifted[dst_y0 : dst_y0 + h, dst_x0 : dst_x0 + w] = fg[
                    src_y0 : src_y0 + h, src_x0 : src_x0 + w
                ]
            fg = shifted

    fg = cv2.GaussianBlur(fg, ksize, sigma_x)
    if image.ndim == 3:
        fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)

    intensity = random.uniform(intensity_range[0], intensity_range[1])
    blend_alpha = float(np.clip(alpha * intensity, 0.0, 1.0))
    return cv2.addWeighted(image, 1.0 - blend_alpha, fg, blend_alpha, 0)


def fast_dirty_screen(
    image: NDArray,
    n_clusters: tuple[int, int] = (50, 100),
    n_samples: tuple[int, int] = (2, 20),
    std_range: tuple[int, int] = (1, 5),
    value_range: tuple[int, int] = (150, 250),
) -> NDArray:
    """Clustered speckle noise blended only on touched pixels in uint16."""
    image_output = image.copy()
    ysize, xsize = image_output.shape[:2]
    max_box_size = max(ysize, xsize)

    merged = np.full(ysize * xsize, 255, dtype=np.uint8)
    for _ in range(10):
        num_clusters = random.randint(n_clusters[0], n_clusters[1])
        counts = [random.randint(n_samples[0], n_samples[1]) for _ in range(num_clusters)]
        std = float(random.randint(std_range[0], std_range[1]))
        centers = _rng.uniform(0, max_box_size - 1, size=(num_clusters, 2)).astype(np.float32)
        points = np.repeat(centers, counts, axis=0)
        points += _rng.standard_normal(points.shape, dtype=np.float32) * np.float32(std)
        pts_i = points.astype(np.int32)
        inside = (
            (pts_i[:, 0] >= 0) & (pts_i[:, 1] >= 0) & (pts_i[:, 0] < xsize) & (pts_i[:, 1] < ysize)
        )
        pixels = np.unique(pts_i[inside, 1] * xsize + pts_i[inside, 0])
        if len(pixels) == 0:
            continue
        values = _rng.integers(value_range[0], value_range[1], size=len(pixels), dtype=np.uint16)
        merged[pixels] = ((merged[pixels].astype(np.uint16) * values + 127) // 255).astype(np.uint8)

    merged_2d = merged.reshape(ysize, xsize)
    dirty = merged_2d != 255
    if dirty.any():
        # Algebraically equivalent to Augraphy's ink_to_paper blend on dirty pixels
        m = merged_2d[dirty].astype(np.uint16)
        if image_output.ndim == 3:
            m = m[:, None]
        b = image_output[dirty].astype(np.uint16)
        image_output[dirty] = ((m * (b + 255 - m) + 127) // 255).astype(np.uint8)
    return image_output


def fast_noise_texturize(
    image: NDArray,
    sigma_range: tuple[int, int] = (1, 2),
    turbulence_range: tuple[int, int] = (2, 5),
    texture_width_range: tuple[int, int] = (100, 500),
    texture_height_range: tuple[int, int] = (100, 500),
) -> NDArray:
    """Multi-scale Gaussian paper texture noise using 2 variance-matched float32 layers."""
    sigma = float(random.randint(sigma_range[0], sigma_range[1]))
    turbulence = random.randint(turbulence_range[0], turbulence_range[1])
    rows, cols = image.shape[:2]

    n_layers = 0
    ratio = cols
    while ratio != 1:
        n_layers += 1
        ratio = (ratio // turbulence) or 1

    active_layers = min(2, max(1, n_layers))
    layer_sigma = np.float32(sigma * np.sqrt(n_layers / active_layers))

    def _layer() -> NDArray:
        ysize = min(rows, random.randint(texture_height_range[0], texture_height_range[1]))
        xsize = min(cols, random.randint(texture_width_range[0], texture_width_range[1]))
        arr = _rng.standard_normal((ysize, xsize), dtype=np.float32) * layer_sigma
        return cv2.resize(arr, dsize=(cols, rows), interpolation=cv2.INTER_LINEAR)

    noise_sum = _layer()
    for _ in range(active_layers - 1):
        noise_sum += _layer()

    pos: NDArray = np.clip(noise_sum, 0, 255).astype(np.uint8)
    neg: NDArray = np.clip(-noise_sum, 0, 255).astype(np.uint8)
    if image.ndim == 3:
        pos = cv2.cvtColor(pos, cv2.COLOR_GRAY2BGR)
        neg = cv2.cvtColor(neg, cv2.COLOR_GRAY2BGR)
    return cv2.subtract(cv2.add(image, pos), neg)


def fast_subtle_noise(image: NDArray, subtle_range: int = 8) -> NDArray:
    """Uniform integer pixel noise in [-subtle_range, subtle_range]."""
    noise = _rng.integers(-subtle_range, subtle_range + 1, size=image.shape[:2], dtype=np.int16)
    pos: NDArray = np.maximum(noise, 0).astype(np.uint8)
    neg: NDArray = np.maximum(-noise, 0).astype(np.uint8)
    if image.ndim == 3:
        pos = cv2.cvtColor(pos, cv2.COLOR_GRAY2BGR)
        neg = cv2.cvtColor(neg, cv2.COLOR_GRAY2BGR)
    return cv2.subtract(cv2.add(image, pos), neg)


def fast_jpeg(image: NDArray, quality_range: tuple[int, int] = (60, 95)) -> NDArray:
    """JPEG compression artifacts in native channel count."""
    quality = random.randint(quality_range[0], quality_range[1])
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return image
    flag = cv2.IMREAD_GRAYSCALE if image.ndim == 2 else cv2.IMREAD_COLOR
    decoded = cv2.imdecode(buf, flag)
    return decoded if decoded is not None else image


def fast_ink_bleed(
    image: NDArray,
    intensity_range: tuple[float, float] = (0.2, 0.5),
    kernel_size: tuple[int, int] = (5, 5),
    severity: tuple[float, float] = (0.3, 0.4),
) -> NDArray:
    """Soften and bleed dark ink outward with randomized spatial intensity."""
    intensity = random.uniform(intensity_range[0], intensity_range[1])
    sev = random.uniform(severity[0], severity[1])
    blurred = cv2.GaussianBlur(image, kernel_size, 0)
    bleed = np.minimum(image, blurred)
    blended = cv2.addWeighted(image, 1.0 - sev, bleed, sev, 0)
    mask = _rng.random(image.shape[:2], dtype=np.float32) < intensity
    if image.ndim == 3:
        mask = mask[:, :, None]
    return np.where(mask, blended, image)


def fast_low_ink_random_lines(
    image: NDArray,
    count_range: tuple[int, int] = (5, 15),
    alpha_range: tuple[float, float] = (0.2, 0.6),
) -> NDArray:
    """Simulate low-ink horizontal printer streaks by lightening dark pixels on random rows."""
    ysize, xsize = image.shape[:2]
    if ysize < 2 or xsize < 2:
        return image
    count = min(ysize, random.randint(count_range[0], count_range[1]))
    rows = _rng.integers(0, ysize, size=count)
    out = image.copy()
    for y in rows:
        alpha = random.uniform(alpha_range[0], alpha_range[1])
        # Break the streak randomly along the row
        streak = _rng.random(xsize, dtype=np.float32) < 0.7
        row = out[y]
        if image.ndim == 3:
            dark = (row[:, 0] < 200) & streak
            if dark.any():
                row[dark] = np.clip(
                    row[dark].astype(np.float32) * (1.0 - alpha) + 255.0 * alpha, 0, 255
                ).astype(np.uint8)
        else:
            dark = (row < 200) & streak
            if dark.any():
                row[dark] = np.clip(
                    row[dark].astype(np.float32) * (1.0 - alpha) + 255.0 * alpha, 0, 255
                ).astype(np.uint8)
    return out


def fast_dirty_drum(
    image: NDArray,
    line_width_range: tuple[int, int] = (1, 4),
    line_concentration: float = 0.1,
    noise_intensity: float = 0.5,
    noise_value: tuple[int, int] = (0, 30),
    ksize: tuple[int, int] = (3, 3),
) -> NDArray:
    """Simulate dirty photocopier drum streaks by generating noise only on active stripes."""
    ysize, xsize = image.shape[:2]
    direction = random.randint(0, 2)  # 0=horizontal, 1=vertical, 2=both
    mask = np.full((ysize, xsize), 255, dtype=np.uint8)

    if direction in (0, 2):
        y = 0
        while y < ysize:
            w = random.randint(line_width_range[0], line_width_range[1])
            if random.random() < line_concentration:
                y1 = min(ysize, y + w)
                stripe = mask[y:y1, :]
                active = _rng.random(stripe.shape, dtype=np.float32) < noise_intensity
                if active.any():
                    vals = _rng.integers(
                        noise_value[0], noise_value[1] + 1, size=int(active.sum()), dtype=np.uint8
                    )
                    stripe[active] = vals
            y += w + random.randint(1, 5)

    if direction in (1, 2):
        x = 0
        while x < xsize:
            w = random.randint(line_width_range[0], line_width_range[1])
            if random.random() < line_concentration:
                x1 = min(xsize, x + w)
                stripe = mask[:, x:x1]
                active = _rng.random(stripe.shape, dtype=np.float32) < noise_intensity
                if active.any():
                    vals = _rng.integers(
                        noise_value[0], noise_value[1] + 1, size=int(active.sum()), dtype=np.uint8
                    )
                    stripe[active] = np.minimum(stripe[active], vals)
            x += w + random.randint(1, 5)

    mask = cv2.GaussianBlur(mask, ksize, 0)
    if image.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return cv2.multiply(image, mask, scale=1 / 255)


def fast_dirty_rollers(
    image: NDArray,
    line_width_range: tuple[int, int] = (8, 12),
) -> NDArray:
    """Simulate dirty scanner roller bands using a 1D smooth darkening profile."""
    ysize, xsize = image.shape[:2]
    horizontal = random.random() < 0.5
    length = ysize if horizontal else xsize
    profile = np.full(length, 255.0, dtype=np.float32)

    n_bands = random.randint(1, 4)
    for _ in range(n_bands):
        w = random.randint(line_width_range[0], line_width_range[1])
        if w >= length:
            continue
        start = random.randint(0, length - w)
        strength = random.uniform(25.0, 90.0)
        # Smooth bell-shaped darkening across the roller band
        t = np.linspace(0.0, np.pi, w, dtype=np.float32)
        band = 255.0 - strength * np.sin(t)
        profile[start : start + w] = np.minimum(profile[start : start + w], band)

    prof_u8 = np.clip(profile, 0, 255).astype(np.uint8)
    mask: NDArray = np.ascontiguousarray(
        np.broadcast_to(prof_u8[:, None] if horizontal else prof_u8[None, :], (ysize, xsize))
    )
    if image.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return cv2.multiply(image, mask, scale=1 / 255)


def _chaikin_smooth(points: NDArray, iterations: int) -> NDArray:
    pts = points
    for _ in range(iterations):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        out = np.empty((len(pts) * 2 - 2, 2), dtype=np.float32)
        out[0::2] = q
        out[1::2] = r
        pts = out
    return pts


def fast_shadow_cast(
    image: NDArray,
    shadow_vertices_range: tuple[int, int] = (1, 20),
    shadow_width_range: tuple[float, float] = (0.3, 0.8),
    shadow_height_range: tuple[float, float] = (0.3, 0.8),
    shadow_opacity_range: tuple[float, float] = (0.2, 0.9),
    shadow_iterations_range: tuple[int, int] = (1, 2),
    shadow_blur_kernel_range: tuple[int, int] = (101, 301),
) -> NDArray:
    """Draw and blur a polygon shadow mask in 1 channel at 1/8 resolution."""
    ysize, xsize = image.shape[:2]
    scale = 8
    sx = max(16, xsize // scale)
    sy = max(16, ysize // scale)

    shadow_iterations = random.randint(shadow_iterations_range[0], shadow_iterations_range[1])
    shadow_mask_all = np.full((sy, sx), 255, dtype=np.uint8)

    for _ in range(shadow_iterations):
        sw = max(2, min(int(sx * random.uniform(shadow_width_range[0], shadow_width_range[1])), sx))
        sh = max(
            2, min(int(sy * random.uniform(shadow_height_range[0], shadow_height_range[1])), sy)
        )
        xstart = random.randint(0, max(0, sx - sw))
        xend = xstart + sw - 1
        n_inner = random.randint(max(1, shadow_vertices_range[0]), max(1, shadow_vertices_range[1]))
        pts = np.empty((n_inner + 2, 2), dtype=np.float32)
        pts[0] = (xstart, 0)
        pts[-1] = (xend, 0)
        pts[1:-1, 0] = np.linspace(xstart, xend, n_inner, dtype=np.float32)
        pts[1:-1, 1] = _rng.integers(0, max(1, sh), size=n_inner).astype(np.float32)

        smooth_pts = _chaikin_smooth(pts, 3)
        poly = np.vstack(([[xstart, 0]], smooth_pts, [[xend, 0]])).astype(np.int32)

        shadow_mask = np.full((sy, sx), 255, dtype=np.uint8)
        cv2.fillPoly(shadow_mask, [poly], 0)

        k_full = random.randint(shadow_blur_kernel_range[0], shadow_blur_kernel_range[1])
        blur_intensity = random.randint(2, 3)
        k_small = max(3, int(k_full * blur_intensity / scale))
        if k_small % 2 == 0:
            k_small += 1
        shadow_mask = cv2.GaussianBlur(shadow_mask, (k_small, k_small), 0)
        shadow_mask_all = cv2.multiply(shadow_mask, shadow_mask_all, scale=1 / 255)

    shadow_side = random.choice(["left", "right", "top", "bottom"])
    if shadow_side == "right":
        shadow_mask_all = np.rot90(shadow_mask_all, 3)
    elif shadow_side == "left":
        shadow_mask_all = np.rot90(shadow_mask_all, 1)
    elif shadow_side == "bottom":
        shadow_mask_all = np.rot90(shadow_mask_all, 2)

    shadow_opacity = random.uniform(shadow_opacity_range[0], shadow_opacity_range[1])
    shadow_mask_all = np.rint(
        shadow_mask_all.astype(np.float32) * shadow_opacity + 255.0 * (1.0 - shadow_opacity)
    ).astype(np.uint8)
    mask_full: NDArray = cv2.resize(shadow_mask_all, (xsize, ysize), interpolation=cv2.INTER_LINEAR)

    if image.ndim == 3:
        mask_full = cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR)
    return cv2.multiply(image, mask_full, scale=1 / 255)


def apply_augraphy(image: NDArray) -> NDArray:
    """Apply document-degradation augmentations sequentially. 5% no-op."""
    if np.random.random() < 0.05:
        return image

    _remember_image(image)
    out = image

    # Ink phase
    if np.random.random() < 0.20:
        out = fast_ink_bleed(out, intensity_range=(0.2, 0.5))
    if np.random.random() < 0.50:
        out = fast_low_ink_random_lines(out, count_range=(5, 15))

    # Paper phase
    out = fast_brightness(out, brightness_range=(0.5, 1.5))
    if np.random.random() < 0.10:
        out = fast_bleed_through(out, intensity_range=(0.5, 1.0), alpha=0.2)
    if np.random.random() < 0.25:
        out = fast_lighting_gradient(out, max_brightness=255, min_brightness=0, transparency=0.92)

    # Post phase
    if np.random.random() < 0.90:
        out = fast_dirty_screen(out)
    if np.random.random() < 0.60:
        out = fast_noise_texturize(out, sigma_range=(1, 2))
    if np.random.random() < 0.33:
        out = fast_subtle_noise(out, subtle_range=8)
    if np.random.random() < 0.50:
        out = fast_jpeg(out, quality_range=(60, 95))
    if np.random.random() < 0.20:
        if np.random.random() < 0.50:
            out = fast_dirty_rollers(out)
        else:
            out = fast_dirty_drum(out)
    if np.random.random() < 0.15:
        out = fast_shadow_cast(out)
    if np.random.random() < 0.05:
        out = fast_low_ink_random_lines(out, count_range=(1, 3))

    return out
