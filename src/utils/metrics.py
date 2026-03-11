"""
Evaluation metrics for EEG forward and inverse problems.
"""

import numpy as np


def relative_error(phi_pred: np.ndarray, phi_true: np.ndarray) -> float:
    """Relative L2 error:  ||pred - true|| / ||true||"""
    return np.linalg.norm(phi_pred - phi_true) / (np.linalg.norm(phi_true) + 1e-30)


def relative_difference_measure(phi_pred: np.ndarray, phi_true: np.ndarray) -> float:
    """RDM (Relative Difference Measure).

    RDM = || pred/||pred|| - true/||true|| ||

    Measures topographic similarity (shape, not amplitude).
    RDM = 0 means perfect topographic match.
    """
    p = phi_pred / (np.linalg.norm(phi_pred) + 1e-30)
    t = phi_true / (np.linalg.norm(phi_true) + 1e-30)
    return np.linalg.norm(p - t)


def magnitude_ratio(phi_pred: np.ndarray, phi_true: np.ndarray) -> float:
    """MAG (Magnitude Ratio): ||pred|| / ||true||

    MAG = 1 means perfect amplitude match.
    """
    return np.linalg.norm(phi_pred) / (np.linalg.norm(phi_true) + 1e-30)


def correlation_coefficient(phi_pred: np.ndarray, phi_true: np.ndarray) -> float:
    """Pearson correlation between predicted and true potentials."""
    return float(np.corrcoef(phi_pred.ravel(), phi_true.ravel())[0, 1])


def localization_error(pos_pred: np.ndarray, pos_true: np.ndarray) -> float:
    """Euclidean distance between predicted and true dipole positions (mm).

    Assumes positions are in metres; returns error in mm.
    """
    return float(np.linalg.norm(pos_pred - pos_true) * 1000)


def orientation_error(q_pred: np.ndarray, q_true: np.ndarray) -> float:
    """Angle between predicted and true dipole moment vectors (degrees)."""
    cos_angle = np.dot(q_pred, q_true) / (
        np.linalg.norm(q_pred) * np.linalg.norm(q_true) + 1e-30
    )
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))
