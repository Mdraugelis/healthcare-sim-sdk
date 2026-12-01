"""Rehearse the historical one-site ITS design on the corrected stroke model.

Run with ``python -m healthcare_sim_sdk.scenarios.stroke_prevention.run_its_design``.
The observer records the probabilities entering step(), before strokes resolve.
It changes neither the scenario nor its RNG use. No oracle enters an ITS fit.
"""

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import hydra
import numpy as np
import statsmodels.api as sm
from omegaconf import DictConfig

from healthcare_sim_sdk.core.engine import BranchedSimulationEngine
from healthcare_sim_sdk.core.rng import RNGPartitioner
from healthcare_sim_sdk.experiments.analysis.its import segmented_regression
from healthcare_sim_sdk.experiments.lifecycle import finalize_experiment
from healthcare_sim_sdk.experiments.runner import build, check, run_dir, runner_settings
from healthcare_sim_sdk.experiments.trace import TracingScenario
from healthcare_sim_sdk.experiments.uncertainty import (
    binomial_performance, summarize_metrics, summarize_values,
)
from healthcare_sim_sdk.ml.fidelity import auc_fidelity
from healthcare_sim_sdk.ml.model import ControlledMLModel
from healthcare_sim_sdk.population.temporal_dynamics import (
    annual_risk_to_hazard, hazard_to_timestep_probability,
)
from healthcare_sim_sdk.scenarios.stroke_prevention.scenario import (
    AR1_MODS, BASE_RISKS, CURRENT_RISKS, HAD_STROKE,
    StrokeConfig, StrokePreventionScenario,
)

logger = logging.getLogger(__name__)


def _numpy_json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not a JSON value: {type(value).__name__}")


def event_probabilities(state):
    """Probabilities used by the NEXT call to step, including absorption."""
    return np.where(state[HAD_STROKE] == 0,
                    hazard_to_timestep_probability(
                        annual_risk_to_hazard(state[CURRENT_RISKS]), 1 / 52), 0.0)


def auc_sampling_se(labels, scores):
    """DeLong placement-value SE on independent first-prediction labels."""
    positive = np.sort(scores[labels == 1])
    negative = np.sort(scores[labels == 0])
    if min(len(positive), len(negative)) < 2:
        raise ValueError("AUC sampling check needs both classes")
    pos_placement = (np.searchsorted(negative, positive, side="left")
                     + np.searchsorted(negative, positive, side="right")) / (
                         2 * len(negative))
    neg_placement = 1 - (
        np.searchsorted(positive, negative, side="left")
        + np.searchsorted(positive, negative, side="right")) / (2 * len(positive))
    return float(np.sqrt(pos_placement.var(ddof=1) / len(positive)
                         + neg_placement.var(ddof=1) / len(negative)))


def estimate_effects(series, oracle, break_index, alpha):
    """Grade the level and post-mean contrasts against their own estimands."""
    y, truth = np.asarray(series), np.asarray(oracle)
    t = np.arange(len(y))
    post = t >= break_index
    tau = np.maximum(t - break_index, 0)
    x = np.column_stack([np.ones(len(y)), t, post, tau])
    fit = sm.OLS(y, x).fit()
    level = segmented_regression(y, break_index)
    contrast = np.array([0, 0, -1, -float(tau[post].mean())])
    mean_test = fit.t_test(contrast)
    level_estimate = -level.level_change
    mean_estimate = float(np.asarray(mean_test.effect).item())
    return {
        "level_estimate": level_estimate,
        "level_true": float(truth[break_index]),
        "level_bias": level_estimate - float(truth[break_index]),
        "mean_estimate": mean_estimate,
        "mean_true": float(truth[post].mean()),
        "mean_bias": mean_estimate - float(truth[post].mean()),
        "level_se": level.level_change_se,
        "level_pvalue": level.level_change_pvalue,
        "mean_se": float(np.asarray(mean_test.sd).item()),
        "detected": (level.level_change_pvalue < alpha and level_estimate > 0),
        "rejected_two_sided": level.level_change_pvalue < alpha,
        "level_covered": bool(abs(level_estimate - truth[break_index])
                              <= fit.conf_int()[2, 1] - fit.params[2]),
        "mean_covered": bool(mean_test.conf_int()[0, 0] <= truth[post].mean()
                             <= mean_test.conf_int()[0, 1]),
        "ols_agrees": bool(np.allclose(
            [level.level_change, level.slope_change], fit.params[2:])),
    }


def _project(state, ids):
    probs = event_probabilities(state)
    return {
        "shape": list(state.shape), "finite": bool(np.isfinite(state).all()),
        "bounded": bool(np.all((state[CURRENT_RISKS] >= 0)
                               & (state[CURRENT_RISKS] <= 0.99))),
        "expected_events": float(probs.sum()),
        "event_variance": float(np.sum(probs * (1 - probs))),
        "modifier_mean": float(state[AR1_MODS].mean()),
        "modifier_sd": float(state[AR1_MODS].std(ddof=1)),
        "samples": state[:, ids].T.tolist(),
    }


def _stories(records, ids, results):
    """Four randomly selected patients, with complete sampled state histories."""
    population = records[0]["facts"]["samples"]
    stories = []
    for j, entity in enumerate(ids):
        trajectory = [
            {"week": r["timestep"], "branch": r["branch"],
             "stage": r["stage"], "state": r["facts"]["samples"][j]}
            for r in records if r["stage"] != "population"]
        starts = [t for t, iv in results.interventions.items()
                  if entity in iv.treated_indices]
        stroke = {
            branch: [t for t, out in outcomes.items() if out.events[entity]]
            for branch, outcomes in (
                ("factual", results.outcomes),
                ("counterfactual", results.counterfactual_outcomes))}
        predictions = [{"week": t, "score": float(p.scores[entity]),
                        "model_flag": int(p.labels[entity])}
                       for t, p in results.predictions.items()]
        modifiers = [r["state"][AR1_MODS] for r in trajectory]
        first = predictions[0]
        narrative = (
            f"Patient {entity} began with annual baseline risk "
            f"{population[j][BASE_RISKS]:.4f}. Their temporal modifier ranged "
            f"from {min(modifiers):.3f} to {max(modifiers):.3f}. "
            f"At week {first['week']} their score was {first['score']:.5f} "
            f"and model flag was {first['model_flag']}. "
            f"Treatment started at {starts or 'no week'}. "
            f"A factual stroke occurred at {stroke['factual'] or 'no week'}; "
            f"a counterfactual stroke at {stroke['counterfactual'] or 'no week'}. "
            "Treatment persists once started; a stroke ends follow-up.")
        stories.append({"entity": int(entity), "narrative": narrative,
                        "predictions": predictions, "trajectory": trajectory})
    return stories


def run_replicate(job, settings):
    """One verified engine run; return evidence to the serial registration gate."""
    n, effectiveness, amplitude, seed = job
    cfg = build(StrokeConfig, settings["stroke"], n_patients=n,
                intervention_effectiveness=effectiveness,
                seasonal_amplitude=amplitude)
    sc = StrokePreventionScenario(cfg, seed=seed)
    activation = settings["activation_week"]
    sc.time_config.prediction_schedule = list(
        range(activation, cfg.n_weeks, cfg.prediction_interval))
    ids = RNGPartitioner(seed + settings["trace_seed_offset"]).create_streams(
    ).population.choice(n, size=min(n, settings["trace_count"]), replace=False)
    traced = TracingScenario(
        sc, partial(_project, ids=ids),
        stages=("population", "step_before", "step_after", "intervene_after"))
    result = BranchedSimulationEngine(traced).run(n)
    records = traced.to_rows()
    before = {
        branch: [r["facts"] for r in records
                 if r["branch"] == branch and r["stage"] == "step_before"]
        for branch in ("factual", "counterfactual")}
    expected = {branch: np.array([r["expected_events"] for r in facts])
                for branch, facts in before.items()}
    oracle = expected["counterfactual"] - expected["factual"]
    analysis = result.to_analysis()
    exports = {b: analysis.to_time_series(branch=b) for b in before}
    counts = {b: ts["outcomes"] for b, ts in exports.items()}
    totals = {b: sum(out.events for out in outcomes.values())
              for b, outcomes in (("factual", result.outcomes),
                                  ("counterfactual", result.counterfactual_outcomes))}
    first = result.predictions[activation]
    auc_se = auc_sampling_se(first.metadata["true_labels"], first.scores)
    fidelity = auc_fidelity(first.metadata["true_labels"], first.scores,
                            cfg.target_auc, independent_cohort=True,
                            tolerance=settings["sanity_sigma"] * auc_se)
    true = first.metadata["true_labels"].astype(bool)
    flags = first.labels.astype(bool)
    confusion = {"tp": int((true & flags).sum()),
                 "fp": int((~true & flags).sum()),
                 "tn": int((~true & ~flags).sum()),
                 "fn": int((true & ~flags).sum())}
    starts = np.concatenate([iv.treated_indices
                             for iv in result.interventions.values()])
    # Zero effectiveness writes multiplier 1, so the scenario's 'already treated'
    # marker cannot distinguish prior assignments. Repeated null assignments are
    # harmless and are not counted as persistent treatment starts.
    unique_starts = np.unique(starts)
    checks = {
        "structure": all(r["facts"]["shape"] == [6, n]
                         and r["facts"]["finite"] and r["facts"]["bounded"]
                         for r in records),
        "observed_exports": all(ts["observed"].all() for ts in exports.values()),
        "single_stroke": all(np.isin(v, [0, 1]).all() for v in totals.values()),
        "outcome_shapes": all(
            out.events.shape == (n,) and np.isfinite(out.events).all()
            and np.array_equal(out.entity_ids, np.arange(n))
            for outcomes in (result.outcomes, result.counterfactual_outcomes)
            for out in outcomes.values()),
        "prediction_bounds": all(
            len(p.scores) == n and np.isfinite(p.scores).all()
            and ((p.scores >= 0) & (p.scores <= 1)).all()
            and np.isin(p.labels, [0, 1]).all()
            and len(p.metadata["true_labels"]) == n
            for p in result.predictions.values()),
        "scenario_hooks": all(all(v.values()) for v in result.validations.values()),
        "model_fitted": sc.model_status == "fitted",
        "auc_sampling_sanity": fidelity["status"] == "PASS",
        "confusion_identity": sum(confusion.values()) == n,
        "once_only_treatment": effectiveness == 0 or len(starts) == len(unique_starts),
        "no_early_effect": bool(np.array_equal(
            counts["factual"][:activation + 1],
            counts["counterfactual"][:activation + 1])
            and np.all(oracle[:activation + 1] == 0)),
        "cumulative_monotonicity": bool(np.all(
            totals["factual"] <= totals["counterfactual"])),
        "null_identity": effectiveness != 0 or bool(np.array_equal(
            counts["factual"], counts["counterfactual"])),
        "case_walkthroughs": len(ids) == settings["trace_count"],
    }
    residual_z = {}
    for branch, facts in before.items():
        variance = sum(f["event_variance"] for f in facts)
        residual_z[branch] = float((counts[branch].sum() - expected[branch].sum())
                                   / np.sqrt(variance))
    checks["event_rate_sanity"] = all(
        abs(z) <= settings["sanity_sigma"] for z in residual_z.values())
    final = next(r["facts"] for r in records if r["stage"] == "step_after"
                 and r["branch"] == "factual" and r["timestep"] == cfg.n_weeks - 1)
    expected_modifier = 1.0
    for week in range(cfg.n_weeks):
        target = 1 + amplitude * np.cos(2 * np.pi * week / 52)
        expected_modifier = cfg.ar1_rho * expected_modifier + (1 - cfg.ar1_rho) * target
    modifier_sd = cfg.ar1_sigma * np.sqrt(
        (1 - cfg.ar1_rho ** (2 * cfg.n_weeks)) / (1 - cfg.ar1_rho ** 2))
    checks["ar1_moments"] = bool(
        abs(final["modifier_mean"] - expected_modifier)
        <= settings["sanity_sigma"] * modifier_sd / np.sqrt(n)
        and abs(final["modifier_sd"] - modifier_sd)
        <= settings["sanity_sigma"] * modifier_sd / np.sqrt(2 * (n - 1)))
    estimates = estimate_effects(counts["factual"], oracle,
                                 activation, settings["alpha"])
    aligned = estimate_effects(counts["factual"], oracle,
                               activation + 1, settings["alpha"])
    checks["analysis_contrasts"] = estimates.pop("ols_agrees") and aligned.pop(
        "ols_agrees")
    row = {
        "seed": seed, "population": n, "effectiveness": effectiveness,
        "seasonal_amplitude": amplitude, **estimates,
        "first_affected_week_true": float(oracle[activation + 1]),
        "aligned": aligned, "auc": fidelity["achieved_auc"],
        "auc_diagnostic": fidelity, "auc_sampling_se": auc_se,
        "first_confusion_matrix": confusion,
        "model_fit": sc._classifier._fit_report,
        "first_model_flag_rate": float(first.labels.mean()),
        "ever_assigned_fraction": len(unique_starts) / n,
        "realized_prevented": float(totals["counterfactual"].sum()
                                    - totals["factual"].sum()),
        "event_residual_z": residual_z, "checks": checks,
        "ar1_terminal": {"mean": final["modifier_mean"],
                         "sd": final["modifier_sd"], "expected_mean": expected_modifier,
                         "unclipped_theory_sd": float(modifier_sd)},
        "series": {b: v.tolist() for b, v in counts.items()},
        "expected_events": {b: v.tolist() for b, v in expected.items()},
        "oracle": oracle.tolist(),
        "cases": _stories(records, ids, result),
    }
    # Ensure errors cannot become the string 'nan' in the experiment writer.
    return json.loads(json.dumps(row, default=_numpy_json, allow_nan=False))


def boundary_checks(settings):
    """Direct checks on copied state; no additional scenario/engine semantics."""
    cfg = build(StrokeConfig, settings["stroke"],
                n_patients=settings["boundary_population"])
    sc = StrokePreventionScenario(cfg, seed=settings["boundary_seed"])
    state = sc.create_population(cfg.n_patients)
    pred = sc.predict(state, 0)
    outcomes = {}
    for name, policy in settings["boundary_policies"].items():
        wrapper = StrokePreventionScenario(
            replace(cfg, treatment_threshold=policy["threshold"],
                    intervention_effectiveness=policy["effectiveness"]),
            seed=settings["boundary_seed"])
        changed, assigned = wrapper.intervene(state, pred, 0)
        outcomes[name] = (changed, assigned)
    # AUC=0.5 cannot be required to preserve a 3.7x PPV lift. Test a random
    # discrimination model separately, keeping the main study's policy fixed.
    streams = RNGPartitioner(settings["boundary_seed"]).create_streams()
    risks = state[CURRENT_RISKS]
    window = hazard_to_timestep_probability(
        annual_risk_to_hazard(risks), cfg.prediction_interval / 52)
    random_model = ControlledMLModel(mode="discrimination",
                                     target_auc=settings["random_target_auc"])
    training_labels = (streams.prediction.random(len(risks)) < window).astype(int)
    random_model.fit(
        training_labels, risks, streams.prediction,
        correlation_grid=np.array(settings["random_correlations"]),
        scale_grid=np.array(settings["random_scales"]),
        n_iterations=settings["random_fit_iterations"])
    labels = (streams.outcomes.random(len(risks)) < window).astype(int)
    scores = random_model.predict(risks, streams.prediction)
    diagnostic = auc_fidelity(labels, scores, settings["random_target_auc"],
                              independent_cohort=True,
                              tolerance=settings["random_auc_tolerance"])
    return {
        "threshold_zero": len(outcomes["everyone"][1].treated_indices) == len(risks),
        "threshold_one": len(outcomes["nobody"][1].treated_indices) == 0,
        "lower_threshold_more_flags": len(outcomes["everyone"][1].treated_indices)
        >= len(outcomes["nobody"][1].treated_indices),
        "zero_effect_state_identity": bool(np.array_equal(outcomes["zero"][0], state)),
        "max_effect_zero_risk": bool(np.all(
            event_probabilities(outcomes["maximum"][0]) == 0)),
        "effectiveness_monotone": bool(np.all(
            event_probabilities(outcomes["maximum"][0])
            <= event_probabilities(outcomes["everyone"][0]))),
        "random_model_auc": diagnostic["status"] == "PASS",
    }, diagnostic


def summarize_study(rows, settings):
    summaries, paired = [], []
    seeds = list(range(settings["seed"], settings["seed"] + settings["n_seeds"]))
    for n in settings["populations"]:
        for effect in settings["effectiveness_values"]:
            for amplitude in settings["seasonal_amplitudes"]:
                cell = [r for r in rows if (r["population"], r["effectiveness"],
                        r["seasonal_amplitude"]) == (n, effect, amplitude)]
                # Primary fit is aligned to the first affected outcome week.
                # Keep the original break-at-activation analysis as sensitivity.
                primary = [{**r, **r["aligned"]} for r in cell]
                keys = (
                    "level_true", "first_affected_week_true", "level_estimate",
                    "level_bias", "mean_true", "mean_estimate", "mean_bias",
                    "auc", "ever_assigned_fraction")
                stats = summarize_metrics(primary, keys, expected_seeds=seeds)
                summaries.append({
                    "population": n, "effectiveness": effect,
                    "seasonal_amplitude": amplitude, "statistics": stats,
                    "detection": binomial_performance(
                        sum(bool(r["detected"]) for r in primary), len(cell)),
                    "two_sided_rejection": binomial_performance(
                        sum(bool(r["rejected_two_sided"]) for r in primary), len(cell)),
                    "coverage": {key: binomial_performance(
                        sum(bool(r[f"{key}_covered"]) for r in primary), len(cell))
                        for key in ("level", "mean")},
                    "historical_break": summarize_metrics(
                        cell, keys, expected_seeds=seeds),
                })
            amplitudes = settings["seasonal_amplitudes"]
            if len(amplitudes) == 2:
                by_amplitude = {
                    a: {r["seed"]: r for r in rows
                        if (r["population"], r["effectiveness"],
                            r["seasonal_amplitude"]) == (n, effect, a)}
                    for a in amplitudes}
                paired.append({
                    "population": n, "effectiveness": effect,
                    "amplitude_difference": amplitudes[1] - amplitudes[0],
                    **{key: summarize_values(
                        by_amplitude[amplitudes[1]][s]["aligned"][key]
                        - by_amplitude[amplitudes[0]][s]["aligned"][key] for s in seeds)
                       for key in ("level_bias", "mean_bias")},
                })
    return {"cells": summaries, "paired_seasonality": paired}


def study_markdown(summary, boundaries, rows):
    """An inspectable run record; the repository document holds interpretation."""
    failed = [(r["population"], r["effectiveness"], r["seasonal_amplitude"],
               r["seed"], k) for r in rows for k, v in r["checks"].items() if not v]
    lines = ["# Corrected stroke ITS design rerun", "", "## Verification summary", "",
             f"Run checks: {'PASS' if not failed else 'FAIL'} across {len(rows)} runs.",
             f"Boundary checks: {boundaries}.", "",
             "## Design results", "",
             "Effects and biases are expected strokes prevented per week (C minus F).",
             "AI activates in week 26; the primary break is the first affected "
             "outcome week, 27. The historical break at 26 is retained in summary.json.",
             "Intervals on detection are exact 95% Monte Carlo intervals.", "",
             "| N | Efficacy | Seasonal A | Directional detection (95% CI) | Two-sided rejection | True effect at 27 | True post mean | Level bias (MCSE) | Mean bias (MCSE) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cell in summary["cells"]:
        s, d = cell["statistics"], cell["detection"]

        def bias(key):
            return f"{s[key]['mean']:+.3f} ({s[key]['mcse_mean']:.3f})"
        lines.append(
            f"| {cell['population']} | {cell['effectiveness']} | "
            f"{cell['seasonal_amplitude']} | {d['rate']:.1%} "
            f"({d['ci95_low']:.1%}–{d['ci95_high']:.1%}) | "
            f"{cell['two_sided_rejection']['rate']:.1%} | "
            f"{s['first_affected_week_true']['mean']:.3f} | "
            f"{s['mean_true']['mean']:.3f} | {bias('level_bias')} | {bias('mean_bias')} |")
    lines.extend(["", "## Paired seasonal bias differences", "",
                  "Differences use the same seed in both seasonality settings.", ""])
    for row in summary["paired_seasonality"]:
        lines.append(f"- N={row['population']}, efficacy={row['effectiveness']}: "
                     + "; ".join(f"{key} {row[key]['mean']:+.3f} "
                                 f"(MCSE {row[key]['mcse_mean']:.3f})"
                                 for key in ("level_bias", "mean_bias")))
    lines.extend(["", "## Case walkthroughs", ""])
    representative = next((r for r in rows if r["effectiveness"] > 0), rows[0])
    for case in representative["cases"]:
        lines.extend([case["narrative"], ""])
    lines.extend(["## Assumptions and limits", "",
                  "The simulation suggests, under these assumptions, how this "
                  "particular estimator behaves; it does not validate a clinical model.",
                  "This preserves the historical synthetic 0.3 annual-risk baseline "
                  "and raw-score threshold 0.005, with AUC 0.75 and a fitted reference "
                  "model per run. Patients form a closed cohort, strokes are absorbing, "
                  "and treatment persists without harms, capacity limits or nonadherence.",
                  "The oracle is the contrast of conditional event intensities along "
                  "the realized branch histories, not a noiseless population ATE. "
                  "Monte Carlo intervals condition on these inputs. Forty seeds "
                  "cannot certify a nominal 5% false-positive rate. Oracle data grade "
                  "the estimator and are unavailable in a real deployment.",
                  "This rerun covers one site and the historical OLS model; it does "
                  "not test staggered rollout, DiD, or an independent real control.", ""])
    return "\n".join(lines)


@hydra.main(version_base=None, config_path="configs", config_name="its_design")
def main(cfg: DictConfig):
    settings, out = runner_settings(cfg), run_dir()
    if settings["n_seeds"] < 2 or settings["trace_count"] < 3:
        raise ValueError("Use at least two seeds and three case traces")
    if not 2 <= settings["activation_week"] < settings["stroke"]["n_weeks"] - 3:
        raise ValueError("Activation must leave enough pre and post observations")
    for name in ("populations", "effectiveness_values", "seasonal_amplitudes"):
        values = settings[name]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{name} must be nonempty and unique")
    boundaries, random_diagnostic = boundary_checks(settings)
    jobs = [(n, e, a, seed) for n in settings["populations"]
            for e in settings["effectiveness_values"]
            for a in settings["seasonal_amplitudes"]
            for seed in range(settings["seed"], settings["seed"] + settings["n_seeds"])]
    worker = partial(run_replicate, settings=settings)
    rows = []
    if settings["workers"] == 1:
        for job in jobs:
            rows.append(worker(job))
            logger.info("Completed replicate %d/%d: %s", len(rows), len(jobs), job)
    else:
        with ProcessPoolExecutor(max_workers=settings["workers"]) as pool:
            for job, row in zip(jobs, pool.map(worker, jobs)):
                rows.append(row)
                logger.info("Completed replicate %d/%d: %s", len(rows), len(jobs), job)
    summary = summarize_study(rows, settings)
    checks = [check(k, f"All replicates: {k}", all(r["checks"][k] for r in rows))
              for k in rows[0]["checks"]]
    checks.extend(check(k, f"Boundary: {k}", bool(v)) for k, v in boundaries.items())
    checks.append(check("heldout_auc", "Mean first-prediction AUC per cell",
                        all(abs(c["statistics"]["auc"]["mean"]
                                - settings["stroke"]["target_auc"])
                            <= (settings["aggregate_auc_tolerance"]
                                + settings["sanity_sigma"]
                                * c["statistics"]["auc"]["mcse_mean"])
                            for c in summary["cells"]),
                        tolerance="configured fit tolerance plus configured sigma x MCSE"))
    evidence = {"summary": summary, "replicates": rows,
                "boundary_checks": boundaries, "random_model": random_diagnostic}
    (out / "study.md").write_text(study_markdown(summary, boundaries, rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (out / "runner_source.py").write_text(Path(__file__).read_text())
    finalize_experiment(
        out, settings, {"n_replicates": len(rows), "n_cells": len(summary["cells"])},
        evidence, validation_checks=checks, required_checks=[c.name for c in checks],
        require_validated=True)
    logger.info("Verification summary: PASS (%d checks). Study: %s", len(checks), out)


if __name__ == "__main__":
    main()
