from sandcastai.engine import SandCastEngine


def test_models_learn_hidden_process_effects():
    engine = SandCastEngine()
    metrics = engine.models.metrics
    assert metrics["strength_mae_mpa"] < 18
    assert metrics["defect_auc"] > 0.78


def test_blend_optimizer_finds_feasible_route():
    engine = SandCastEngine()
    options = engine.blend_options(0)
    feasible = options[options["feasible"]]
    assert not feasible.empty
    best = feasible.iloc[0]
    assert best["pred_strength_1h"] >= 210
    assert best["pred_defect_risk"] <= 0.35


def test_batch_passport_contains_release_decision():
    engine = SandCastEngine()
    scores = engine.live_batch_scores()
    assert {"release", "adjust resin", "divert", "lab check"} >= set(scores["status"])
    assert "pred_defect_risk" in scores.columns


def test_certification_flags_lab_limits():
    engine = SandCastEngine()
    cert = engine.certification_summary()
    assert "certified" in cert.columns
    assert cert["certified"].dtype == bool
