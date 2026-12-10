from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    "core_type",
    "machine",
    "reclaim_pct",
    "resin_pct",
    "part1_part2_ratio",
    "moisture",
    "fines_pct",
    "adv",
    "loi",
    "temperature_c",
    "humidity_pct",
    "grain_roundness",
    "permeability",
]
NUMERIC = [c for c in FEATURES if c not in {"core_type", "machine"}]
CATEGORICAL = ["core_type", "machine"]


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )


class SandModels:
    def __init__(self, df: pd.DataFrame):
        train, test = train_test_split(df, test_size=0.24, shuffle=False)
        self.train = train
        self.test = test
        self.strength = Pipeline(
            [
                ("prep", _preprocessor()),
                ("model", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, random_state=42)),
            ]
        )
        self.defect = Pipeline(
            [
                ("prep", _preprocessor()),
                ("model", HistGradientBoostingClassifier(max_iter=120, learning_rate=0.07, random_state=42)),
            ]
        )
        self.anomaly = Pipeline(
            [
                ("prep", _preprocessor()),
                ("model", IsolationForest(n_estimators=120, contamination=0.06, random_state=42)),
            ]
        )
        self.strength.fit(train[FEATURES], train["strength_1h"])
        self.defect.fit(train[FEATURES], train["defect"])
        self.anomaly.fit(train[FEATURES])
        self.metrics = self._metrics()

    def _metrics(self) -> dict[str, float]:
        strength_pred = self.strength.predict(self.test[FEATURES])
        defect_prob = self.defect.predict_proba(self.test[FEATURES])[:, 1]
        defect_pred = (defect_prob >= 0.5).astype(int)
        return {
            "strength_mae_mpa": round(float(mean_absolute_error(self.test["strength_1h"], strength_pred)), 1),
            "defect_auc": round(float(roc_auc_score(self.test["defect"], defect_prob)), 3),
            "defect_accuracy": round(float(accuracy_score(self.test["defect"], defect_pred)), 3),
            "test_batches": int(len(self.test)),
        }

    def score(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = rows.copy()
        out["pred_strength_1h"] = self.strength.predict(rows[FEATURES]).round(1)
        out["pred_defect_risk"] = self.defect.predict_proba(rows[FEATURES])[:, 1].round(3)
        out["anomaly_score"] = self.anomaly.decision_function(rows[FEATURES]).round(3)
        out["status"] = np.select(
            [
                out["pred_defect_risk"] >= 0.45,
                out["pred_strength_1h"] < 210,
                out["anomaly_score"] < -0.02,
            ],
            ["divert", "adjust resin", "lab check"],
            default="release",
        )
        return out

    def drivers(self) -> pd.DataFrame:
        prep = self.defect.named_steps["prep"]
        names = prep.get_feature_names_out()
        importances = self._permutation_importance()
        return (
            pd.DataFrame({"feature": names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(10)
            .assign(importance=lambda x: (x["importance"] / x["importance"].sum()).round(3))
        )

    def _permutation_importance(self) -> np.ndarray:
        base = roc_auc_score(self.test["defect"], self.defect.predict_proba(self.test[FEATURES])[:, 1])
        rng = np.random.default_rng(42)
        scores = []
        encoded_names = self.defect.named_steps["prep"].get_feature_names_out()
        for name in encoded_names:
            feature = name.split("__", 1)[1]
            source = feature.split("_", 1)[0] if feature.startswith(("core_type_", "machine_")) else feature
            if source in {"core", "machine"}:
                source = "core_type" if source == "core" else "machine"
            shuffled = self.test[FEATURES].copy()
            shuffled[source] = rng.permutation(shuffled[source].to_numpy())
            score = roc_auc_score(self.test["defect"], self.defect.predict_proba(shuffled)[:, 1])
            scores.append(max(base - score, 0.0))
        return np.array(scores)
