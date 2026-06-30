import cv2
import numpy as np


STRESS_TYPES = [
    "blur",
    "low_light",
    "glare",
    "occlusion",
    "camera_shake",
    "compression",
    "noise",
    "distance",
]


STRESS_LABELS = {
    "blur": "Gaussian Blur",
    "low_light": "Low Light",
    "glare": "Glare",
    "occlusion": "Occlusion",
    "camera_shake": "Camera Shake",
    "compression": "JPEG Compression",
    "noise": "Sensor Noise",
    "distance": "Distance / Resolution Loss",
}


def _normalize_level(level):
    try:
        level = int(level)
    except Exception:
        level = 1
    return max(1, min(level, 3))


def apply_gaussian_blur(frame, level=1):
    """Simulate soft focus and motion blur using Gaussian blur."""
    level = _normalize_level(level)
    kernel_sizes = {1: 5, 2: 13, 3: 25}
    kernel_size = kernel_sizes[level]
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)


def apply_low_light(frame, level=1):
    """Simulate poor lighting by reducing brightness and contrast."""
    level = _normalize_level(level)
    alpha_values = {1: 0.65, 2: 0.38, 3: 0.20}
    beta_values = {1: -8, 2: -22, 3: -40}
    return cv2.convertScaleAbs(frame, alpha=alpha_values[level], beta=beta_values[level])


def apply_glare(frame, level=1):
    """Simulate bright reflection, sunlight, or overexposed camera regions."""
    level = _normalize_level(level)
    output = frame.copy()
    overlay = frame.copy()

    height, width = frame.shape[:2]
    center = (int(width * 0.65), int(height * 0.35))

    radius_values = {
        1: int(min(width, height) * 0.14),
        2: int(min(width, height) * 0.24),
        3: int(min(width, height) * 0.36),
    }
    intensity_values = {1: 0.30, 2: 0.50, 3: 0.70}

    cv2.circle(overlay, center, radius_values[level], (255, 255, 255), -1)
    return cv2.addWeighted(overlay, intensity_values[level], output, 1 - intensity_values[level], 0)


def apply_occlusion(frame, level=1):
    """Simulate an object/person blocking part of the camera view."""
    level = _normalize_level(level)
    output = frame.copy()

    height, width = frame.shape[:2]
    scale_values = {1: 0.22, 2: 0.40, 3: 0.58}
    scale = scale_values[level]

    box_w = int(width * scale)
    box_h = int(height * scale)

    x1 = int(width * 0.36)
    y1 = int(height * 0.30)
    x2 = min(width, x1 + box_w)
    y2 = min(height, y1 + box_h)

    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 0), -1)
    return output


def apply_camera_shake(frame, level=1):
    """Simulate camera shake using translation and rotation."""
    level = _normalize_level(level)
    height, width = frame.shape[:2]

    angle_values = {1: 1.5, 2: 4.0, 3: 7.0}
    shift_values = {1: (7, 4), 2: (16, 10), 3: (28, 20)}

    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle_values[level], 1.0)
    shift_x, shift_y = shift_values[level]
    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y

    return cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def apply_compression(frame, level=1):
    """Simulate low bitrate CCTV/mobile-video compression artifacts."""
    level = _normalize_level(level)
    quality_values = {1: 45, 2: 25, 3: 12}
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality_values[level]]
    success, encoded = cv2.imencode(".jpg", frame, encode_param)
    if not success:
        return frame.copy()
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else frame.copy()


def apply_noise(frame, level=1):
    """Simulate sensor noise caused by weak lighting or cheap cameras."""
    level = _normalize_level(level)
    sigma_values = {1: 10, 2: 25, 3: 45}
    sigma = sigma_values[level]

    noise = np.random.normal(0, sigma, frame.shape).astype(np.float32)
    noisy = frame.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_distance(frame, level=1):
    """Simulate distance by shrinking details and upscaling back to original size."""
    level = _normalize_level(level)
    height, width = frame.shape[:2]
    scale_values = {1: 0.70, 2: 0.45, 3: 0.28}
    scale = scale_values[level]

    small_w = max(1, int(width * scale))
    small_h = max(1, int(height * scale))
    small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_stress(frame, stress_type, level=1):
    """Apply one selected visual stress to a frame."""
    if stress_type == "blur":
        return apply_gaussian_blur(frame, level)
    if stress_type == "low_light":
        return apply_low_light(frame, level)
    if stress_type == "glare":
        return apply_glare(frame, level)
    if stress_type == "occlusion":
        return apply_occlusion(frame, level)
    if stress_type == "camera_shake":
        return apply_camera_shake(frame, level)
    if stress_type == "compression":
        return apply_compression(frame, level)
    if stress_type == "noise":
        return apply_noise(frame, level)
    if stress_type == "distance":
        return apply_distance(frame, level)

    return frame.copy()


def get_available_stresses():
    """Return all stress types supported by FailScope CV."""
    return STRESS_TYPES.copy()


def get_stress_label(stress_type):
    """Convert internal stress name to readable display name."""
    return STRESS_LABELS.get(stress_type, stress_type)
