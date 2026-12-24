"""Physics-based geometric screening proxy (explicitly distinct from ESA ML models)."""

import math
from typing import Dict


def compute_simulated_risk_proxy(
    miss_distance_km: float,
    relative_speed_km_s: float,
    combined_hard_body_radius_km: float = 0.02,
    screening_sigma_km: float = 1.5,
) -> Dict[str, object]:
    """
    Compute a transparent geometric separation proxy for simulated 3D scenarios.

    IMPORTANT: This is NOT an ESA-trained ML prediction or calibrated collision probability.
    It is a deterministic Gaussian-like separation proxy derived solely from simulated
    miss distance and assumed isotropic covariance scale.
    """
    d = max(0.0, float(miss_distance_km))
    sigma = max(1e-4, float(screening_sigma_km))
    # Dimensionless normalized separation squared
    z2 = (d / sigma) ** 2
    # Log10-style bounded proxy in [-30, 0] solely for simulated screening comparison
    raw_proxy = -0.4342944819 * 0.5 * z2 - math.log10(max(1.0, sigma / combined_hard_body_radius_km))
    bounded_proxy = max(-30.0, min(-0.5, raw_proxy))

    if d < 1.0:
        level = "Critical"
    elif d < 3.0:
        level = "High"
    elif d < 8.0:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "proxy_score": round(bounded_proxy, 4),
        "screening_level": level,
        "miss_distance_km": round(d, 5),
        "relative_speed_km_s": round(float(relative_speed_km_s), 5),
        "metric_type": "SIMULATED_PHYSICS_RISK_PROXY",
        "disclaimer": (
            "Simulated geometric separation proxy only — NOT an ESA-trained ML prediction "
            "or calibrated collision probability."
        ),
    }
