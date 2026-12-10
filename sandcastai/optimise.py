from __future__ import annotations

import pandas as pd

from sandcastai.models import FEATURES, SandModels


def optimise_blend(models: SandModels, base_row: pd.Series, max_reclaim: int = 88) -> pd.DataFrame:
    rows = []
    for reclaim in range(45, max_reclaim + 1):
        for resin in [1.05, 1.15, 1.25, 1.35, 1.45, 1.55]:
            row = base_row.copy()
            row["reclaim_pct"] = float(reclaim)
            row["virgin_pct"] = 100.0 - reclaim
            row["resin_pct"] = resin
            row["fines_pct"] = float(base_row["fines_pct"] + max(reclaim - base_row["reclaim_pct"], 0) * 0.025)
            row["adv"] = float(base_row["adv"] + max(reclaim - base_row["reclaim_pct"], 0) * 0.018)
            row["loi"] = float(base_row["loi"] + max(reclaim - base_row["reclaim_pct"], 0) * 0.008)
            resin_cost = resin * 42
            virgin_cost = (100 - reclaim) * 0.92
            landfill_saving = reclaim * 0.38
            carbon_kg = (100 - reclaim) * 1.9 + reclaim * 0.52 + float(base_row["energy_kwh"]) * 0.21
            candidate = row.to_dict()
            candidate.update(
                {
                    "reclaim_pct": reclaim,
                    "resin_pct": resin,
                    "batch_cost_index": round(resin_cost + virgin_cost - landfill_saving, 2),
                    "carbon_kg": round(carbon_kg, 1),
                }
            )
            rows.append(candidate)
    candidates = pd.DataFrame(rows)
    scored = models.score(candidates)
    out = scored[
        [
            "reclaim_pct",
            "resin_pct",
            "pred_strength_1h",
            "pred_defect_risk",
            "status",
            "batch_cost_index",
            "carbon_kg",
        ]
    ].copy()
    out["feasible"] = (out["pred_strength_1h"] >= 210) & (out["pred_defect_risk"] <= 0.35)
    return out.sort_values(["feasible", "batch_cost_index", "carbon_kg"], ascending=[False, True, True])


def recommend_route(models: SandModels, row: pd.Series) -> dict[str, object]:
    options = optimise_blend(models, row)
    feasible = options[options["feasible"]]
    best = feasible.iloc[0] if not feasible.empty else options.iloc[0]
    return {
        "reclaim_pct": int(best["reclaim_pct"]),
        "resin_pct": float(best["resin_pct"]),
        "pred_strength_1h": float(best["pred_strength_1h"]),
        "pred_defect_risk": float(best["pred_defect_risk"]),
        "batch_cost_index": float(best["batch_cost_index"]),
        "carbon_kg": float(best["carbon_kg"]),
        "feasible": bool(best["feasible"]),
    }


def route_table(models: SandModels, batches: pd.DataFrame) -> pd.DataFrame:
    scored = models.score(batches)
    recs = []
    for _, row in scored.iterrows():
        rec = recommend_route(models, row)
        recs.append(
            {
                "batch_id": row.get("batch_id", ""),
                "order": row.get("production_order", ""),
                "machine": row["machine"],
                "core_type": row["core_type"],
                "current_reclaim": row["reclaim_pct"],
                "current_risk": row["pred_defect_risk"],
                "recommended_reclaim": rec["reclaim_pct"],
                "recommended_resin": rec["resin_pct"],
                "route": "release to core shop" if rec["feasible"] else "hold for lab review",
            }
        )
    return pd.DataFrame(recs)


def feature_frame(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([{name: row[name] for name in FEATURES}])
