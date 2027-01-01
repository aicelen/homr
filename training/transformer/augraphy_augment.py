"""Augraphy document-degradation augmentation for training."""

import os
import random
import tempfile
from typing import Any

import augraphy.base.augmentationpipeline as augraphy_pipeline_module
import cv2
import numpy as np
from augraphy import (
    BleedThrough,
    Brightness,
    DirtyScreen,
    LightingGradient,
    NoiseTexturize,
    ShadowCast,
    SubtleNoise,
)

from homr.type_definitions import NDArray

_worker_tmpdir: str | None = None
_rng = np.random.default_rng()
_LUT_BASE = np.arange(256, dtype=np.float32)

# Augraphy writes every input as PNG into ./augraphy_cache/ (~4 ms per image), only so that
# BleedThrough can read one of the last 30 back. We keep them in memory instead.
_recent_images: list[NDArray] = []
_max_recent_images = 30


class _Cv2WithoutImwrite:
    def __getattr__(self, name: str) -> Any:
        return getattr(cv2, name)

    @staticmethod
    def imwrite(*_args: Any, **_kwargs: Any) -> bool:
        return True


augraphy_pipeline_module.cv2 = _Cv2WithoutImwrite()
augraphy_pipeline_module.glob = lambda *_args, **_kwargs: []


def _remember_image(image: NDArray) -> None:
    if len(_recent_images) >= _max_recent_images:
        _recent_images.pop(0)
    _recent_images.append(image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def _get_worker_tmpdir() -> str:
    # Each DataLoader worker is a separate process; give it its own directory so
    # augraphy's ./augraphy_cache/ writes don't collide across workers.
    global _worker_tmpdir  # noqa: PLW0603
    if _worker_tmpdir is None:
        _worker_tmpdir = tempfile.mkdtemp(prefix=f"augraphy_{os.getpid()}_")
    return _worker_tmpdir


class FastLightingGradient(LightingGradient):
    """
    LightingGradient that computes the gaussian light mask directly at image size.
    Augraphy draws it on a canvas several times larger and rotates it, ~100 ms per image.
    """

    def generate_parallel_light_mask(  # noqa: PLR0913
        self,
        mask_size: tuple[int, int],
        position: tuple[int, int] | None = None,
        direction: int | None = None,
        max_brightness: int = 255,
        min_brightness: int = 0,
        mode: str = "gaussian",
        linear_decay_rate: float | None = None,
    ) -> NDArray:
        if mode != "gaussian":
            return super().generate_parallel_light_mask(
                mask_size,
                position,
                direction,
                max_brightness,
                min_brightness,
                mode,
                linear_decay_rate,
            )
        width, height = mask_size
        # Same random draws as augraphy
        if position is None:
            pos_x = random.randint(0, width)
            pos_y = random.randint(0, height)
        else:
            pos_x, pos_y = position
        if direction is None:
            direction = random.randint(0, 360)

        # Distance from the light strip after cv2's rotation by direction around the light
        angle = np.deg2rad(direction)
        dx = np.arange(width, dtype=np.float32) - pos_x
        dy = np.arange(height, dtype=np.float32) - pos_y
        distance = np.float32(np.sin(angle)) * dx[None, :] + np.float32(np.cos(angle)) * dy[:, None]
        radius = np.float32(height / 3)
        brightness = np.exp(np.float32(-0.5) * np.square(distance / radius))
        # Skips augraphy's median blur, which changes a smooth gradient by a few gray levels
        mask = (brightness * (max_brightness - min_brightness) + min_brightness).astype(np.uint8)
        return 255 - mask


class FastBrightness(Brightness):
    """Brightness using a 256-entry cv2.LUT instead of BGR->HSV->BGR conversion."""

    def __call__(  # noqa: PLR0913
        self,
        image: NDArray,
        layer: Any = None,
        mask: Any = None,
        keypoints: Any = None,
        bounding_boxes: Any = None,
        force: bool = False,
    ) -> Any:
        if not (force or self.should_run()):
            return None
        has_alpha = image.ndim > 2 and image.shape[2] == 4
        if has_alpha:
            image, image_alpha = image[:, :, :3], image[:, :, 3]

        value = random.uniform(self.brightness_range[0], self.brightness_range[1])
        lut = np.clip(_LUT_BASE * value, 0, 255).astype(np.uint8)
        image_output = cv2.LUT(image, lut)

        if has_alpha:
            image_output = np.dstack((image_output, image_alpha))
        if mask is not None or keypoints is not None or bounding_boxes is not None:
            return [image_output, mask, keypoints, bounding_boxes]
        return image_output


class FastSubtleNoise(SubtleNoise):
    """SubtleNoise using vectorized numpy RNG + saturated OpenCV uint8 add/subtract."""

    def __call__(  # noqa: PLR0913
        self,
        image: NDArray,
        layer: Any = None,
        mask: Any = None,
        keypoints: Any = None,
        bounding_boxes: Any = None,
        force: bool = False,
    ) -> Any:
        if not (force or self.should_run()):
            return None
        has_alpha = image.ndim > 2 and image.shape[2] == 4
        if has_alpha:
            image, image_alpha = image[:, :, :3], image[:, :, 3]

        r = int(self.subtle_range)
        noise = _rng.integers(-r, r + 1, size=image.shape[:2], dtype=np.int16)
        pos: NDArray = np.maximum(noise, 0).astype(np.uint8)
        neg: NDArray = np.maximum(-noise, 0).astype(np.uint8)
        if image.ndim == 3:
            pos = cv2.cvtColor(pos, cv2.COLOR_GRAY2BGR)
            neg = cv2.cvtColor(neg, cv2.COLOR_GRAY2BGR)
        image_output = cv2.subtract(cv2.add(image, pos), neg)

        if has_alpha:
            image_output = np.dstack((image_output, image_alpha))
        if mask is not None or keypoints is not None or bounding_boxes is not None:
            return [image_output, mask, keypoints, bounding_boxes]
        return image_output


class FastBleedThrough(BleedThrough):
    """BleedThrough using direct GaussianBlur + addWeighted on flipped grayscale from memory."""

    def __call__(  # noqa: PLR0913
        self,
        image: NDArray,
        layer: Any = None,
        mask: Any = None,
        keypoints: Any = None,
        bounding_boxes: Any = None,
        force: bool = False,
    ) -> Any:
        if not (force or self.should_run()):
            return None
        has_alpha = image.ndim > 2 and image.shape[2] == 4
        if has_alpha:
            image, image_alpha = image[:, :, :3], image[:, :, 3]

        ysize, xsize = image.shape[:2]
        if _recent_images:
            fg = _recent_images[random.randint(0, len(_recent_images) - 1)]
            if fg.shape[0] != ysize or fg.shape[1] != xsize:
                fg = cv2.resize(fg, (xsize, ysize), interpolation=cv2.INTER_AREA)
        else:
            fg = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Flip left-right only; top-bottom would invert notation unrealistically
        fg = cv2.flip(fg, 1)

        ox, oy = self.offsets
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

        fg = cv2.GaussianBlur(fg, self.ksize, self.sigmaX)
        if image.ndim == 3:
            fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)

        intensity = random.uniform(self.intensity_range[0], self.intensity_range[1])
        blend_alpha = float(np.clip(self.alpha * intensity, 0.0, 1.0))
        image_output = cv2.addWeighted(image, 1.0 - blend_alpha, fg, blend_alpha, 0)

        if has_alpha:
            image_output = np.dstack((image_output, image_alpha))
        if mask is not None or keypoints is not None or bounding_boxes is not None:
            return [image_output, mask, keypoints, bounding_boxes]
        return image_output


class FastDirtyScreen(DirtyScreen):
    """
    DirtyScreen with the same random draws, touching only the generated points and
    applying the ink_to_paper blend directly on dirty pixels in uint16 without OverlayBuilder.
    """

    def __call__(  # noqa: PLR0913
        self,
        image: NDArray,
        layer: Any = None,
        mask: Any = None,
        keypoints: Any = None,
        bounding_boxes: Any = None,
        force: bool = False,
    ) -> Any:
        if not (force or self.should_run()):
            return None
        image_output = image.copy()
        has_alpha = image_output.ndim > 2 and image_output.shape[2] == 4
        if has_alpha:
            image_output, image_alpha = image_output[:, :, :3], image_output[:, :, 3]
        ysize, xsize = image_output.shape[:2]
        max_box_size = max(ysize, xsize)

        merged = np.full(ysize * xsize, 255, dtype=np.uint8)
        for _ in range(10):
            n_clusters = random.randint(self.n_clusters[0], self.n_clusters[1])
            n_samples = [
                random.randint(self.n_samples[0], self.n_samples[1]) for _ in range(n_clusters)
            ]
            std = float(random.randint(self.std_range[0], self.std_range[1]))
            centers = _rng.uniform(0, max_box_size - 1, size=(n_clusters, 2)).astype(np.float32)
            points = np.repeat(centers, n_samples, axis=0)
            points += _rng.standard_normal(points.shape, dtype=np.float32) * np.float32(std)
            pts_i = points.astype(np.int32)
            inside = (
                (pts_i[:, 0] >= 0)
                & (pts_i[:, 1] >= 0)
                & (pts_i[:, 0] < xsize)
                & (pts_i[:, 1] < ysize)
            )
            pixels = np.unique(pts_i[inside, 1] * xsize + pts_i[inside, 0])
            if len(pixels) == 0:
                continue
            values = _rng.integers(
                self.value_range[0], self.value_range[1], size=len(pixels), dtype=np.uint16
            )
            merged[pixels] = ((merged[pixels].astype(np.uint16) * values + 127) // 255).astype(
                np.uint8
            )

        merged_2d = merged.reshape(ysize, xsize)
        dirty = merged_2d != 255
        if dirty.any():
            # Algebraically equivalent to OverlayBuilder("ink_to_paper", dirty_img, image):
            # out = (b * m + m * (255 - m)) / 255 on dirty pixels, unchanged elsewhere.
            m = merged_2d[dirty].astype(np.uint16)
            if image_output.ndim == 3:
                m = m[:, None]
            b = image_output[dirty].astype(np.uint16)
            image_output[dirty] = ((m * (b + 255 - m) + 127) // 255).astype(np.uint8)

        if has_alpha:
            image_output = np.dstack((image_output, image_alpha))
        if mask is not None or keypoints is not None or bounding_boxes is not None:
            return [image_output, mask, keypoints, bounding_boxes]
        return image_output


class FastNoiseTexturize(NoiseTexturize):
    """
    NoiseTexturize that matches the variance of Augraphy's multi-layer texture noise using
    two capped-size float32 layers and saturated OpenCV uint8 add/subtract.
    """

    def noise(self, width: int, height: int, channel: int, ratio: int, sigma: float) -> NDArray:
        ysize = min(
            height, random.randint(self.texture_height_range[0], self.texture_height_range[1])
        )
        xsize = min(width, random.randint(self.texture_width_range[0], self.texture_width_range[1]))
        result = _rng.standard_normal((ysize, xsize), dtype=np.float32) * np.float32(sigma)
        return cv2.resize(result, dsize=(width, height), interpolation=cv2.INTER_LINEAR)

    def __call__(  # noqa: PLR0913
        self,
        image: NDArray,
        layer: Any = None,
        mask: Any = None,
        keypoints: Any = None,
        bounding_boxes: Any = None,
        force: bool = False,
    ) -> Any:
        if not (force or self.should_run()):
            return None
        has_alpha = image.ndim > 2 and image.shape[2] == 4
        if has_alpha:
            image, image_alpha = image[:, :, :3], image[:, :, 3]

        sigma = float(random.randint(self.sigma_range[0], self.sigma_range[1]))
        turbulence = random.randint(self.turbulence_range[0], self.turbulence_range[1])
        rows, cols = image.shape[:2]

        n_layers = 0
        ratio = cols
        while ratio != 1:
            n_layers += 1
            ratio = (ratio // turbulence) or 1

        # Two layers scaled by sqrt(n_layers / 2) match the variance of n_layers independent draws
        active_layers = min(2, max(1, n_layers))
        layer_sigma = sigma * float(np.sqrt(n_layers / active_layers))
        noise_sum = self.noise(cols, rows, 0, cols, sigma=layer_sigma)
        for _ in range(active_layers - 1):
            noise_sum += self.noise(cols, rows, 0, cols, sigma=layer_sigma)

        pos: NDArray = np.clip(noise_sum, 0, 255).astype(np.uint8)
        neg: NDArray = np.clip(-noise_sum, 0, 255).astype(np.uint8)
        if image.ndim == 3:
            pos = cv2.cvtColor(pos, cv2.COLOR_GRAY2BGR)
            neg = cv2.cvtColor(neg, cv2.COLOR_GRAY2BGR)
        cut = cv2.subtract(cv2.add(image, pos), neg)

        if has_alpha:
            cut = np.dstack((cut, image_alpha))
        if mask is not None or keypoints is not None or bounding_boxes is not None:
            return [cut, mask, keypoints, bounding_boxes]
        return cut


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


class FastShadowCast(ShadowCast):
    """
    ShadowCast that draws and blurs the shadow mask in 1 channel at 1/8 resolution
    instead of running 12-iteration Chaikin smoothing and huge BGR Gaussian blurs.
    """

    def __call__(  # noqa: PLR0913
        self,
        image: NDArray,
        layer: Any = None,
        mask: Any = None,
        keypoints: Any = None,
        bounding_boxes: Any = None,
        force: bool = False,
    ) -> Any:
        if not (force or self.should_run()):
            return None

        has_alpha = image.ndim > 2 and image.shape[2] == 4
        if has_alpha:
            image, image_alpha = image[:, :, :3], image[:, :, 3]
        ysize, xsize = image.shape[:2]

        scale = 8
        sx = max(16, xsize // scale)
        sy = max(16, ysize // scale)

        shadow_iterations = random.randint(
            self.shadow_iterations_range[0], self.shadow_iterations_range[1]
        )
        shadow_mask_all = np.full((sy, sx), 255, dtype=np.uint8)

        for _ in range(shadow_iterations):
            if isinstance(self.shadow_width_range[0], float):
                sw = int(
                    sx * random.uniform(self.shadow_width_range[0], self.shadow_width_range[1])
                )
            else:
                sw = int(
                    random.randint(self.shadow_width_range[0], self.shadow_width_range[1]) / scale
                )
            if isinstance(self.shadow_height_range[0], float):
                sh = int(
                    sy * random.uniform(self.shadow_height_range[0], self.shadow_height_range[1])
                )
            else:
                sh = int(
                    random.randint(self.shadow_height_range[0], self.shadow_height_range[1]) / scale
                )
            sw = max(2, min(sw, sx))
            sh = max(2, min(sh, sy))

            xstart = random.randint(0, max(0, sx - sw))
            xend = xstart + sw - 1
            n_inner = random.randint(
                max(1, self.shadow_vertices_range[0]), max(1, self.shadow_vertices_range[1])
            )
            pts = np.empty((n_inner + 2, 2), dtype=np.float32)
            pts[0] = (xstart, 0)
            pts[-1] = (xend, 0)
            pts[1:-1, 0] = np.linspace(xstart, xend, n_inner, dtype=np.float32)
            pts[1:-1, 1] = _rng.integers(0, max(1, sh), size=n_inner).astype(np.float32)

            smooth_pts = _chaikin_smooth(pts, 3)
            poly = np.vstack(([[xstart, 0]], smooth_pts, [[xend, 0]])).astype(np.int32)

            shadow_mask = np.full((sy, sx), 255, dtype=np.uint8)
            cv2.fillPoly(shadow_mask, [poly], 0)

            k_full = random.randint(
                self.shadow_blur_kernel_range[0], self.shadow_blur_kernel_range[1]
            )
            # Augraphy blurs at 1/2..1/3 resolution; scale kernel proportionally to 1/8 resolution
            blur_intensity = random.randint(2, 3)
            k_small = max(3, int(k_full * blur_intensity / scale))
            if k_small % 2 == 0:
                k_small += 1
            shadow_mask = cv2.GaussianBlur(shadow_mask, (k_small, k_small), 0)
            shadow_mask_all = cv2.multiply(shadow_mask, shadow_mask_all, scale=1 / 255)

        shadow_side = (
            random.choice(["left", "right", "top", "bottom"])
            if self.shadow_side == "random"
            else self.shadow_side
        )
        if shadow_side == "right":
            shadow_mask_all = np.rot90(shadow_mask_all, 3)
        elif shadow_side == "left":
            shadow_mask_all = np.rot90(shadow_mask_all, 1)
        elif shadow_side == "bottom":
            shadow_mask_all = np.rot90(shadow_mask_all, 2)

        shadow_opacity = random.uniform(self.shadow_opacity_range[0], self.shadow_opacity_range[1])
        shadow_mask_all = np.rint(
            shadow_mask_all.astype(np.float32) * shadow_opacity + 255.0 * (1.0 - shadow_opacity)
        ).astype(np.uint8)
        mask_full = cv2.resize(shadow_mask_all, (xsize, ysize), interpolation=cv2.INTER_LINEAR)

        if image.ndim == 3:
            mask_full = cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR)
        image_output = cv2.multiply(image, mask_full, scale=1 / 255)

        if has_alpha:
            image_output = np.dstack((image_output, image_alpha))
        if mask is not None or keypoints is not None or bounding_boxes is not None:
            return [image_output, mask, keypoints, bounding_boxes]
        return image_output


def apply_augraphy(image: NDArray) -> NDArray:
    """Apply Augraphy document degradation. 5% no-op; returns input on any failure."""
    if np.random.random() < 0.05:
        return image

    try:
        pipeline = _build_pipeline()
    except ImportError:
        return image

    saved_cwd = os.getcwd()
    os.chdir(_get_worker_tmpdir())
    try:
        _remember_image(image)
        result = pipeline(image)
        augmented: NDArray = result["output"] if isinstance(result, dict) else result
        if augmented is None or augmented.shape[:2] != image.shape[:2]:
            return image
        if image.ndim == 2 and augmented.ndim == 3:
            augmented = cv2.cvtColor(augmented, cv2.COLOR_BGR2GRAY)
        if augmented.dtype != np.uint8:
            augmented = np.clip(augmented, 0, 255).astype(np.uint8)
        return augmented
    except Exception:
        return image
    finally:
        os.chdir(saved_cwd)


def _build_pipeline(rng: np.random.Generator | None = None) -> Any:
    try:
        import augraphy  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("augraphy is required: pip install augraphy") from exc

    r = rng.random if rng is not None else np.random.random

    ink_phase = []

    if r() < 0.20:
        ink_phase.append(augraphy.InkBleed(intensity_range=(0.2, 0.5), p=1.0))

    if r() < 0.50:
        ink_phase.append(augraphy.LowInkRandomLines(count_range=(5, 15), p=1.0))

    paper_phase: list[Any] = [FastBrightness(brightness_range=(0.5, 1.5), p=1.0)]

    if r() < 0.10:
        try:
            paper_phase.append(FastBleedThrough(intensity_range=(0.5, 1.0), alpha=0.2, p=1.0))
        except (AttributeError, TypeError):
            pass

    if r() < 0.25:
        try:
            paper_phase.append(
                FastLightingGradient(
                    light_position=None,
                    direction=None,
                    max_brightness=255,
                    min_brightness=0,
                    mode="gaussian",
                    transparency=0.92,
                    p=1.0,
                )
            )
        except (AttributeError, TypeError):
            pass

    post_phase = []

    if r() < 0.90:
        try:
            post_phase.append(FastDirtyScreen(clumsiness_range=(0.1, 1.0), p=1.0))
        except (AttributeError, TypeError):
            try:
                post_phase.append(FastDirtyScreen(p=1.0))
            except AttributeError:
                pass

    if r() < 0.60:
        try:
            post_phase.append(FastNoiseTexturize(sigma_range=(1, 2), p=1.0))
        except AttributeError:
            pass

    if r() < 0.33:
        try:
            post_phase.append(FastSubtleNoise(subtle_range=8, p=1.0))
        except AttributeError:
            pass

    if r() < 0.50:
        try:
            post_phase.append(augraphy.Jpeg(quality_range=(60, 95), p=1.0))
        except AttributeError:
            pass

    if r() < 0.20:
        try:
            if r() < 0.5:
                post_phase.append(augraphy.DirtyRollers(p=1.0))
            else:
                post_phase.append(augraphy.DirtyDrum(p=1.0))
        except AttributeError:
            pass

    if r() < 0.15:
        try:
            post_phase.append(FastShadowCast(p=1.0))
        except AttributeError:
            pass

    if r() < 0.05:
        post_phase.append(augraphy.LowInkRandomLines(count_range=(1, 3), p=1.0))

    return augraphy.AugraphyPipeline(
        ink_phase=ink_phase,
        paper_phase=paper_phase,
        post_phase=post_phase,
        log=False,
    )
