from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CORE_TYPES = ["simple_housing", "pump_body", "turbocharger_complex", "manifold_thin_wall"]
MACHINES = ["CB-01", "CB-02", "CB-03", "CB-04"]


@dataclass(frozen=True)
class SandSpec:
    moisture_min: float = 0.10
    moisture_max: float = 0.35
    fines_max: float = 4.8
    adv_max: float = 7.2
    loi_max: float = 2.4
    permeability_min: float = 118.0
    target_strength: float = 210.0


def generate_history(n: int = 2600, seed: int = 14940) -> pd.DataFrame:
    """Create synthetic batches with hidden effects the models should rediscover."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n, freq="8h")
    core_type = rng.choice(CORE_TYPES, n, p=[0.35, 0.25, 0.24, 0.16])
    machine = rng.choice(MACHINES, n)
    reclaim_pct = rng.uniform(35, 88, n)
    virgin_pct = 100 - reclaim_pct
    resin_pct = rng.normal(1.25 + np.maximum(reclaim_pct - 60, 0) * 0.006, 0.10, n)
    part1_part2_ratio = rng.normal(52, 3.0, n)
    moisture = rng.normal(0.23 + np.maximum(reclaim_pct - 70, 0) * 0.004, 0.055, n)
    fines = rng.normal(2.7 + np.maximum(reclaim_pct - 55, 0) * 0.045, 0.55, n)
    adv = rng.normal(3.7 + np.maximum(reclaim_pct - 50, 0) * 0.06, 0.65, n)
    loi = rng.normal(1.15 + np.maximum(reclaim_pct - 58, 0) * 0.028, 0.32, n)
    temp_c = rng.normal(24 + np.maximum(reclaim_pct - 65, 0) * 0.09, 4.0, n)
    humidity = rng.normal(56, 12, n)
    grain_roundness = rng.normal(0.66 - np.maximum(reclaim_pct - 65, 0) * 0.0015, 0.035, n)
    permeability = rng.normal(152 - fines * 5.8 + grain_roundness * 18, 7.0, n)

    complex_core = core_type == "turbocharger_complex"
    thin_wall = core_type == "manifold_thin_wall"
    cb03 = machine == "CB-03"

    # Hidden plant effects: high reclaim can work, but only inside a narrower
    # moisture/ADV/resin window, and one machine drifts under high fines.
    strength_1h = (
        260
        + resin_pct * 52
        - np.maximum(reclaim_pct - 72, 0) * 3.6
        - np.maximum(moisture - 0.31, 0) * 360
        - np.maximum(adv - 6.3, 0) * 17
        - complex_core * 22
        - thin_wall * 12
        - cb03 * np.maximum(fines - 4.1, 0) * 18
        + rng.normal(0, 11, n)
    )
    gas_index = (
        42
        + resin_pct * 18
        + loi * 10
        + np.maximum(adv - 5.8, 0) * 4
        + complex_core * 7
        + rng.normal(0, 5, n)
    )
    bench_life_min = 45 - temp_c * 0.7 - humidity * 0.08 - resin_pct * 5 + rng.normal(0, 4, n)
    cycle_time_s = 72 + complex_core * 24 + thin_wall * 15 + np.maximum(moisture - 0.30, 0) * 95 + rng.normal(0, 6, n)
    energy_kwh = 18 + reclaim_pct * 0.06 + np.maximum(fines - 4.0, 0) * 1.8 + rng.normal(0, 1.4, n)
    defect_risk_score = (
        -7.0
        + np.maximum(reclaim_pct - 68, 0) * 0.135
        + np.maximum(fines - 3.9, 0) * 1.45
        + np.maximum(adv - 5.6, 0) * 1.05
        + np.maximum(gas_index - 69, 0) * 0.095
        + np.maximum(215 - strength_1h, 0) * 0.046
        + complex_core * 0.95
        + cb03 * np.maximum(fines - 3.8, 0) * 0.80
    )
    defect_probability = 1 / (1 + np.exp(-defect_risk_score))
    defect = rng.binomial(1, defect_probability)
    scrap_cost = defect * rng.normal(780, 160, n) + np.maximum(resin_pct - 1.25, 0) * 90
    carbon_kg = virgin_pct * 1.9 + reclaim_pct * 0.52 + energy_kwh * 0.21

    df = pd.DataFrame(
        {
            "date": dates,
            "core_type": core_type,
            "machine": machine,
            "reclaim_pct": reclaim_pct.round(2),
            "virgin_pct": virgin_pct.round(2),
            "resin_pct": resin_pct.round(3),
            "part1_part2_ratio": part1_part2_ratio.round(2),
            "moisture": moisture.round(3),
            "fines_pct": fines.round(2),
            "adv": adv.round(2),
            "loi": loi.round(2),
            "temperature_c": temp_c.round(1),
            "humidity_pct": humidity.round(1),
            "grain_roundness": grain_roundness.round(3),
            "permeability": permeability.round(1),
            "strength_1h": strength_1h.round(1),
            "gas_index": gas_index.round(1),
            "bench_life_min": bench_life_min.round(1),
            "cycle_time_s": cycle_time_s.round(1),
            "energy_kwh": energy_kwh.round(2),
            "defect": defect,
            "defect_probability": defect_probability.round(3),
            "scrap_cost": scrap_cost.round(2),
            "carbon_kg": carbon_kg.round(2),
        }
    )
    return df


def current_batches(seed: int = 2401) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = generate_history(12, seed=seed).tail(8).reset_index(drop=True)
    df["batch_id"] = [f"VF-{seed}-{i:02d}" for i in range(len(df))]
    df["production_order"] = rng.choice(["PUMP-18", "TURBO-7", "MAN-42", "HOUSE-5"], len(df))
    return df
