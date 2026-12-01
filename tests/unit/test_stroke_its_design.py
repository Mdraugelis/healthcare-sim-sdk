"""Protect estimand matching, absorbing events and seed completeness."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from healthcare_sim_sdk.scenarios.stroke_prevention.run_its_design import (
    auc_sampling_se, estimate_effects, event_probabilities, run_replicate,
    summarize_study,
)
from healthcare_sim_sdk.scenarios.stroke_prevention.scenario import (
    CURRENT_RISKS, HAD_STROKE,
)


def settings():
    path = (Path(__file__).resolve().parents[2] / "healthcare_sim_sdk/scenarios/"
            "stroke_prevention/configs/its_design.yaml")
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    cfg.pop("hydra")
    return cfg


def test_level_and_mean_are_graded_against_different_truths():
    t = np.arange(52)
    oracle = np.where(t >= 26, 3 + 0.2 * (t - 26), 0)
    series = 100 + 0.5 * t - oracle
    result = estimate_effects(series, oracle, 26, 0.05)
    assert result["level_estimate"] == pytest.approx(3)
    assert result["mean_estimate"] == pytest.approx(5.5)
    assert result["level_bias"] == pytest.approx(0, abs=1e-10)
    assert result["mean_bias"] == pytest.approx(0, abs=1e-10)


def test_oracle_uses_probability_entering_step_and_masks_absorption():
    state = np.zeros((6, 3))
    state[CURRENT_RISKS] = [0.3, 0.3, 0.0]
    state[HAD_STROKE, 1] = 1
    probabilities = event_probabilities(state)
    assert probabilities[0] == pytest.approx(1 - 0.7 ** (1 / 52))
    np.testing.assert_array_equal(probabilities[1:], [0, 0])


def test_auc_sampling_se_matches_pairwise_placements_with_ties():
    labels = np.array([1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.1, 0.5, 0.9, 0.1, 0.2, 0.5, 0.8])
    pairs = (scores[:3, None] > scores[None, 3:]).astype(float)
    pairs += 0.5 * (scores[:3, None] == scores[None, 3:])
    variance = pairs.mean(axis=1).var(ddof=1) / 3
    variance += pairs.mean(axis=0).var(ddof=1) / 4
    assert auc_sampling_se(labels, scores) == pytest.approx(np.sqrt(variance))


@pytest.fixture(scope="module")
def replicate():
    cfg = settings()
    cfg["activation_week"] = 4
    cfg["stroke"]["n_weeks"] = 12
    return run_replicate((1500, 0.5, 0.1, 0), cfg)


def test_activation_week_is_unaffected_and_following_week_has_effect(replicate):
    np.testing.assert_array_equal(replicate["oracle"][:5], np.zeros(5))
    assert replicate["oracle"][5] > 0
    assert replicate["level_true"] == 0
    assert replicate["aligned"]["level_true"] == replicate["oracle"][5]
    assert replicate["checks"]["single_stroke"]
    assert all(replicate["checks"].values())


def test_random_case_samples_have_both_branches_and_predictions(replicate):
    assert len(replicate["cases"]) == 4
    for case in replicate["cases"]:
        branches = {r["branch"] for r in case["trajectory"]}
        assert branches == {"factual", "counterfactual"}
        assert len(case["predictions"]) == 2
        assert f"Patient {case['entity']}" in case["narrative"]


def test_summary_rejects_duplicate_or_missing_seeds(replicate):
    cfg = settings()
    cfg.update(n_seeds=2, populations=[1500], effectiveness_values=[0.5],
               seasonal_amplitudes=[0.1])
    with pytest.raises(ValueError, match="duplicate seed"):
        summarize_study([replicate, deepcopy(replicate)], cfg)
    with pytest.raises(ValueError, match="unexpected seed"):
        summarize_study([replicate], cfg)
