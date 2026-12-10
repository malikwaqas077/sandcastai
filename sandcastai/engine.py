from __future__ import annotations

from functools import cached_property

import pandas as pd

from sandcastai.data import SandSpec, current_batches, generate_history
from sandcastai.models import SandModels
from sandcastai.optimise import optimise_blend, route_table


class SandCastEngine:
    def __init__(self, seed: int = 14940):
        self.seed = seed

    @cached_property
    def history(self) -> pd.DataFrame:
        return generate_history(seed=self.seed)

    @cached_property
    def batches(self) -> pd.DataFrame:
        return current_batches()

    @cached_property
    def models(self) -> SandModels:
        return SandModels(self.history)

    @cached_property
    def spec(self) -> SandSpec:
        return SandSpec()

    def live_batch_scores(self) -> pd.DataFrame:
        return self.models.score(self.batches)

    def blend_options(self, batch_index: int = 0) -> pd.DataFrame:
        row = self.batches.iloc[batch_index]
        return optimise_blend(self.models, row)

    def routing_plan(self) -> pd.DataFrame:
        return route_table(self.models, self.batches)

    def certification_summary(self) -> pd.DataFrame:
        scored = self.live_batch_scores()
        return scored.assign(
            moisture_ok=lambda x: x["moisture"].between(self.spec.moisture_min, self.spec.moisture_max),
            fines_ok=lambda x: x["fines_pct"] <= self.spec.fines_max,
            adv_ok=lambda x: x["adv"] <= self.spec.adv_max,
            loi_ok=lambda x: x["loi"] <= self.spec.loi_max,
            permeability_ok=lambda x: x["permeability"] >= self.spec.permeability_min,
            certified=lambda x: x[
                ["moisture_ok", "fines_ok", "adv_ok", "loi_ok", "permeability_ok"]
            ].all(axis=1)
            & (x["pred_defect_risk"] < 0.35),
        )
