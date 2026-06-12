from typing import Dict, Iterable

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


METRIC_KEYS = ['EN', 'SSIM', 'VIF', 'Qabf_Edge', 'SCD', 'SF', 'SD']


def calculate_entropy(image: np.ndarray) -> float:
    histogram, _ = np.histogram(image, bins=256, range=(0, 255))
    histogram = histogram / float(np.sum(histogram))
    return float(-np.sum(histogram[histogram > 0] * np.log2(histogram[histogram > 0])))


def calculate_spatial_frequency(image: np.ndarray) -> float:
    image = image.astype(np.float64)
    row_diff = np.mean((image[:, 1:] - image[:, :-1]) ** 2)
    col_diff = np.mean((image[1:, :] - image[:-1, :]) ** 2)
    return float(np.sqrt(row_diff + col_diff))


def calculate_standard_deviation(image: np.ndarray) -> float:
    return float(np.std(image))


def calculate_single_cc(fused: np.ndarray, source: np.ndarray) -> float:
    fused_flat = fused.ravel()
    source_flat = source.ravel()
    if np.std(fused_flat) < 1e-8 or np.std(source_flat) < 1e-8:
        return 0.0
    return float(np.corrcoef(fused_flat, source_flat)[0, 1])


def calculate_scd(fused: np.ndarray, ir: np.ndarray, vis: np.ndarray) -> float:
    fused = fused.astype(np.float64)
    ir = ir.astype(np.float64)
    vis = vis.astype(np.float64)
    return calculate_single_cc(fused - vis, ir) + calculate_single_cc(fused - ir, vis)


def _gradient_magnitude_angle(image: np.ndarray):
    image = image.astype(np.float64)
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    angle = np.arctan2(grad_y, grad_x)
    return magnitude, angle


def _edge_preservation(source: np.ndarray, fused: np.ndarray) -> np.ndarray:
    source_mag, source_angle = _gradient_magnitude_angle(source)
    fused_mag, fused_angle = _gradient_magnitude_angle(fused)

    eps = 1e-12
    strength_ratio = np.minimum(source_mag / (fused_mag + eps), fused_mag / (source_mag + eps))
    angle_diff = np.mod(np.abs(source_angle - fused_angle), np.pi)
    angle_diff = np.minimum(angle_diff, np.pi - angle_diff)
    angle_similarity = 1.0 - np.clip(angle_diff / (np.pi / 2.0), 0.0, 1.0)

    q_strength = 1.0 / (1.0 + np.exp(-10.0 * (strength_ratio - 0.5)))
    q_angle = 1.0 / (1.0 + np.exp(-20.0 * (angle_similarity - 0.75)))
    return q_strength * q_angle


def calculate_qabf_edge(fused: np.ndarray, ir: np.ndarray, vis: np.ndarray) -> float:
    ir_mag, _ = _gradient_magnitude_angle(ir)
    vis_mag, _ = _gradient_magnitude_angle(vis)
    q_ir = _edge_preservation(ir, fused)
    q_vis = _edge_preservation(vis, fused)
    numerator = np.sum(q_ir * ir_mag + q_vis * vis_mag)
    denominator = np.sum(ir_mag + vis_mag) + 1e-12
    return float(numerator / denominator)


def calculate_single_ssim(fused: np.ndarray, source: np.ndarray) -> float:
    return float(ssim(source, fused, data_range=255))


def calculate_ssim(fused: np.ndarray, ir: np.ndarray, vis: np.ndarray) -> float:
    return 0.5 * (calculate_single_ssim(fused, ir) + calculate_single_ssim(fused, vis))


def calculate_single_vif(reference: np.ndarray, distorted: np.ndarray) -> float:
    """VIFp-style multi-scale approximation for grayscale uint8 images."""
    ref = reference.astype(np.float64) / 255.0
    dist = distorted.astype(np.float64) / 255.0
    sigma_nsq = 2.0 / (255.0 ** 2)
    eps = 1e-10
    numerator = 0.0
    denominator = 0.0

    for scale in range(4):
        if scale > 0:
            ref = cv2.GaussianBlur(ref, (5, 5), 1.0)[::2, ::2]
            dist = cv2.GaussianBlur(dist, (5, 5), 1.0)[::2, ::2]
        if min(ref.shape) < 8:
            break

        mu_ref = cv2.GaussianBlur(ref, (5, 5), 1.0)
        mu_dist = cv2.GaussianBlur(dist, (5, 5), 1.0)
        sigma_ref_sq = cv2.GaussianBlur(ref * ref, (5, 5), 1.0) - mu_ref * mu_ref
        sigma_dist_sq = cv2.GaussianBlur(dist * dist, (5, 5), 1.0) - mu_dist * mu_dist
        sigma_ref_dist = cv2.GaussianBlur(ref * dist, (5, 5), 1.0) - mu_ref * mu_dist

        sigma_ref_sq = np.maximum(sigma_ref_sq, 0.0)
        sigma_dist_sq = np.maximum(sigma_dist_sq, 0.0)
        gain = sigma_ref_dist / (sigma_ref_sq + eps)
        noise_var = sigma_dist_sq - gain * sigma_ref_dist

        gain[sigma_ref_sq < eps] = 0.0
        noise_var[sigma_ref_sq < eps] = sigma_dist_sq[sigma_ref_sq < eps]
        gain[gain < 0.0] = 0.0
        noise_var = np.maximum(noise_var, eps)

        numerator += np.sum(np.log1p((gain ** 2) * sigma_ref_sq / (noise_var + sigma_nsq)))
        denominator += np.sum(np.log1p(sigma_ref_sq / sigma_nsq))

    if denominator <= eps:
        return 1.0 if np.allclose(ref, dist) else 0.0
    value = numerator / denominator
    if not np.isfinite(value):
        return 0.0
    return float(max(value, 0.0))


def calculate_vif(fused: np.ndarray, ir: np.ndarray, vis: np.ndarray) -> float:
    vif_ir = calculate_single_vif(ir, fused)
    vif_vis = calculate_single_vif(vis, fused)
    return 0.5 * (vif_ir + vif_vis)


def compute_pair_metrics(fused: np.ndarray, ir: np.ndarray, vis: np.ndarray) -> Dict[str, float]:
    return {
        'EN': calculate_entropy(fused),
        'SSIM': calculate_ssim(fused, ir, vis),
        'VIF': calculate_vif(fused, ir, vis),
        'Qabf_Edge': calculate_qabf_edge(fused, ir, vis),
        'SCD': calculate_scd(fused, ir, vis),
        'SF': calculate_spatial_frequency(fused),
        'SD': calculate_standard_deviation(fused),
    }


def average_metrics(metric_list: Iterable[Dict[str, float]]) -> Dict[str, float]:
    metric_list = list(metric_list)
    if not metric_list:
        return {}
    return {key: float(np.mean([item[key] for item in metric_list])) for key in metric_list[0].keys()}


def validation_score(metrics: Dict[str, float]) -> float:
    en_term = min(metrics['EN'] / 8.0, 1.0)
    sf_term = min(metrics['SF'] / 15.0, 1.0)
    sd_term = min(metrics['SD'] / 60.0, 1.0)
    vif_term = min(metrics['VIF'], 1.0)
    scd_term = np.clip((metrics['SCD'] + 2.0) / 4.0, 0.0, 1.0)
    return float(
        0.25 * metrics['SSIM']
        + 0.20 * vif_term
        + 0.20 * metrics['Qabf_Edge']
        + 0.15 * scd_term
        + 0.08 * en_term
        + 0.07 * sf_term
        + 0.05 * sd_term
    )


def load_grayscale_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return image
