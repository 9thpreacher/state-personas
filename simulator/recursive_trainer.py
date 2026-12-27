"""Recursive Theory-Guided Evolution & Out-of-Sample Admission Engine.

Runs an iterative scientific discovery loop over the 28-episode multi-nation corpus:
  Round k: Diagnose Top-3 error hotspots -> Propose next peer-reviewed theory module ->
           Calibrate module coupling strictly on past training splits [:t] ->
           Evaluate strictly Out-of-Sample on [t] (Brier, LogLoss, 4D Action RMSE, Accuracy) ->
           ADMIT if OOS error drops meaningfully, else REJECT & prune.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Set, Tuple

from simulator.engine import load_nation_card, predict_multidimensional_response
from simulator.historical_corpus import RichHistoricalEpisode, get_expanded_corpus
from simulator.models import EnvironmentState, TraitParameters


CANDIDATE_THEORIES: List[Dict[str, str]] = [
    {
        "id": "v2_econ_scarcity_signaling",
        "name": "经济压力指数 ESI + 前景/稀缺调制 + 补偿信号与缓冲垫阈值",
        "citation": "Kahneman & Tversky (1979); Mullainathan & Shafir (2013); Spence (1973); Drazen & Grilli (1993)",
        "weight_key": "scarcity_sensitivity",
        "grid": "0.45,0.65,0.80",
    },
    {
        "id": "v3_rival_asymmetry",
        "name": "施压方画像：实力不对称 + 对手痛感博弈因子",
        "citation": "Keohane & Nye (1977) Asymmetric Interdependence; Fearon (1995) Deterrence Signaling",
        "weight_key": "rival_weight",
        "grid": "0.35,0.55,0.75,0.95",
    },
    {
        "id": "v4_global_financial_cycle",
        "name": "全球美元流动性周期因子（跨国资本抽血防线）",
        "citation": "Hélène Rey (2015) Dilemma not Trilemma: The Global Financial Cycle",
        "weight_key": "gfc_weight",
        "grid": "0.35,0.55,0.75,0.95",
    },
    {
        "id": "v5_veto_and_momentum",
        "name": "制度否决点集中度 + 现状惯性偏置",
        "citation": "George Tsebelis (2002) Veto Players; Samuelson & Zeckhauser (1988) Status-Quo Bias",
        "weight_key": "inertia_weight",
        "grid": "0.15,0.30,0.50,0.70",
    },
    {
        "id": "neg_ctrl_media_chatter",
        "name": "对照组（伪科学过拟合陷阱）：媒体短期情绪噪音项",
        "citation": "Negative Control — uncorrelated noise expected to fail OOS admission gate",
        "weight_key": "noise_weight",
        "grid": "-1.2,0.0,1.2",
    },
]


def _log_loss(prob: float, outcome: int) -> float:
    p = max(1e-6, min(1.0 - 1e-6, prob))
    return -(outcome * math.log(p) + (1 - outcome) * math.log(1.0 - p))


def _action_rmse(pred: Dict[str, float], target: Dict[str, float]) -> float:
    keys = ("domestic_control", "industrial_mobilization", "external_counterstrike", "tactical_openness")
    sq = sum((pred[k] - target[k]) ** 2 for k in keys) / len(keys)
    return math.sqrt(sq)


def _load_nation_cards() -> Dict[str, TraitParameters]:
    return {iso: load_nation_card(iso) for iso in ("CHN", "USA", "JPN", "DEU")}


def _fit_weight_on_train(
    train_eps: List[RichHistoricalEpisode],
    cards: Dict[str, TraitParameters],
    active_theories: Set[str],
    base_weights: Dict[str, float],
    weight_key: str | None,
    grid_vals: List[float],
) -> float | None:
    """Tune one scalar theory weight strictly on training split [:t] minimizing Brier."""
    if not weight_key or not grid_vals:
        return None
    best_val = grid_vals[0]
    best_loss = float("inf")
    for val in grid_vals:
        trial_weights = dict(base_weights)
        trial_weights[weight_key] = val
        loss = 0.0
        for ep in train_eps:
            t = cards[ep.iso_code].copy()
            if weight_key == "scarcity_sensitivity":
                t.scarcity_sensitivity = val
            p, act, _ = predict_multidimensional_response(
                t, ep.observed_env, active_theories=active_theories, theory_weights=trial_weights
            )
            loss += (p - ep.actual_outcome) ** 2 + 0.25 * (_action_rmse(act, ep.actual_action_4d) ** 2)
        if loss < best_loss:
            best_loss = loss
            best_val = val
    return best_val


def evaluate_walk_forward(
    corpus: List[RichHistoricalEpisode],
    cards: Dict[str, TraitParameters],
    active_theories: Set[str],
    base_weights: Dict[str, float],
    tune_key: str | None = None,
    tune_grid: List[float] | None = None,
    warmup: int = 5,
) -> Dict[str, Any]:
    """Strict chronological Walk-Forward Out-of-Sample evaluation on corpus[warmup:]."""
    oos_rows = []
    tuned_history: List[float] = []

    for t_idx in range(warmup, len(corpus)):
        train_slice = corpus[:t_idx]
        test_ep = corpus[t_idx]

        step_weights = dict(base_weights)
        fitted = _fit_weight_on_train(
            train_slice, cards, active_theories, step_weights, tune_key, tune_grid or []
        )
        if fitted is not None and tune_key is not None:
            step_weights[tune_key] = fitted
            tuned_history.append(fitted)

        trait = cards[test_ep.iso_code].copy()
        if tune_key == "scarcity_sensitivity" and fitted is not None:
            trait.scarcity_sensitivity = fitted

        prob, pred_4d, _ = predict_multidimensional_response(
            trait, test_ep.observed_env, active_theories=active_theories, theory_weights=step_weights
        )
        brier = (prob - test_ep.actual_outcome) ** 2
        ll = _log_loss(prob, test_ep.actual_outcome)
        rmse = _action_rmse(pred_4d, test_ep.actual_action_4d)
        hit = (prob >= 0.5) == (test_ep.actual_outcome == 1)

        oos_rows.append(
            {
                "episode_id": test_ep.episode_id,
                "iso_code": test_ep.iso_code,
                "year": test_ep.year_label,
                "title": test_ep.title,
                "actual": test_ep.actual_outcome,
                "pred_prob": round(prob, 4),
                "brier": round(brier, 4),
                "log_loss": round(ll, 4),
                "rmse_4d": round(rmse, 4),
                "hit": hit,
                "pred_4d": pred_4d,
                "actual_4d": test_ep.actual_action_4d,
            }
        )

    n = max(1, len(oos_rows))
    mean_brier = sum(r["brier"] for r in oos_rows) / n
    mean_ll = sum(r["log_loss"] for r in oos_rows) / n
    mean_rmse = sum(r["rmse_4d"] for r in oos_rows) / n
    acc = sum(1 for r in oos_rows if r["hit"]) / n

    sorted_errors = sorted(oos_rows, key=lambda r: r["brier"], reverse=True)
    recommended_weight = round(sum(tuned_history) / len(tuned_history), 3) if tuned_history else None

    return {
        "oos_count": len(oos_rows),
        "oos_brier": round(mean_brier, 4),
        "oos_logloss": round(mean_ll, 4),
        "oos_4d_rmse": round(mean_rmse, 4),
        "oos_accuracy": round(acc, 4),
        "recommended_weight": recommended_weight,
        "top_3_errors": [
            {
                "episode_id": r["episode_id"],
                "year": r["year"],
                "actual": r["actual"],
                "pred_prob": r["pred_prob"],
                "brier": r["brier"],
            }
            for r in sorted_errors[:3]
        ],
        "rows": oos_rows,
    }


def run_recursive_evolution(corpus: List[RichHistoricalEpisode] | None = None) -> Dict[str, Any]:
    """Execute full Round 0 -> Round N recursive theory-selection & OOS verification loop."""
    eps = corpus or get_expanded_corpus()
    cards = _load_nation_cards()

    active_theories: Set[str] = {"v1_base_ocean"}
    accepted_weights: Dict[str, float] = {}
    rounds: List[Dict[str, Any]] = []
    rejected: List[str] = []

    # Round 0: Pure personality + Polity Tide + Credibility baseline
    base_eval = evaluate_walk_forward(eps, cards, active_theories, accepted_weights)
    rounds.append(
        {
            "round": 0,
            "theory_id": "v1_base_ocean",
            "theory_name": "基础底座：大五人格 OCEAN + 政体潮汐 + 双轨信用 + 创伤红线",
            "citation": "Digman (1990); Tsebelis / Political Circadian Rhythm",
            "status": "BASELINE",
            "calibrated_weight": None,
            "oos_brier": base_eval["oos_brier"],
            "oos_logloss": base_eval["oos_logloss"],
            "oos_4d_rmse": base_eval["oos_4d_rmse"],
            "oos_accuracy": base_eval["oos_accuracy"],
            "brier_delta": 0.0,
            "rmse_delta": 0.0,
            "top_3_errors": base_eval["top_3_errors"],
        }
    )

    best_eval = base_eval
    for idx, cand in enumerate(CANDIDATE_THEORIES, start=1):
        tid = cand["id"]
        trial_set = set(active_theories) | {tid}
        grid = [float(x) for x in cand["grid"].split(",")]

        cand_eval = evaluate_walk_forward(
            eps,
            cards,
            trial_set,
            accepted_weights,
            tune_key=cand["weight_key"],
            tune_grid=grid,
        )

        brier_gain = round(best_eval["oos_brier"] - cand_eval["oos_brier"], 4)
        rmse_gain = round(best_eval["oos_4d_rmse"] - cand_eval["oos_4d_rmse"], 4)

        # Strict OOS Admission Gate: must reduce OOS Brier meaningfully & not hurt 4D action accuracy
        admitted = brier_gain > 0.002 and rmse_gain >= -0.003
        status = "ACCEPTED" if admitted else "REJECTED"

        if admitted:
            active_theories = trial_set
            if cand_eval["recommended_weight"] is not None:
                accepted_weights[cand["weight_key"]] = cand_eval["recommended_weight"]
                if cand["weight_key"] == "scarcity_sensitivity":
                    for c in cards.values():
                        c.scarcity_sensitivity = cand_eval["recommended_weight"]
            best_eval = cand_eval
        else:
            rejected.append(tid)

        rounds.append(
            {
                "round": idx,
                "theory_id": tid,
                "theory_name": cand["name"],
                "citation": cand["citation"],
                "status": status,
                "calibrated_weight": {cand["weight_key"]: cand_eval["recommended_weight"]},
                "oos_brier": cand_eval["oos_brier"],
                "oos_logloss": cand_eval["oos_logloss"],
                "oos_4d_rmse": cand_eval["oos_4d_rmse"],
                "oos_accuracy": cand_eval["oos_accuracy"],
                "brier_delta": brier_gain,
                "rmse_delta": rmse_gain,
                "top_3_errors": cand_eval["top_3_errors"],
            }
        )

    return {
        "corpus_size": len(eps),
        "oos_evaluated_episodes": best_eval["oos_count"],
        "accepted_theories": sorted(active_theories),
        "rejected_theories": rejected,
        "accepted_weights": accepted_weights,
        "initial_metrics": {
            "oos_brier": rounds[0]["oos_brier"],
            "oos_logloss": rounds[0]["oos_logloss"],
            "oos_4d_rmse": rounds[0]["oos_4d_rmse"],
            "oos_accuracy": rounds[0]["oos_accuracy"],
        },
        "final_metrics": {
            "oos_brier": best_eval["oos_brier"],
            "oos_logloss": best_eval["oos_logloss"],
            "oos_4d_rmse": best_eval["oos_4d_rmse"],
            "oos_accuracy": best_eval["oos_accuracy"],
        },
        "total_brier_reduction_pct": round(
            100.0 * (rounds[0]["oos_brier"] - best_eval["oos_brier"]) / max(1e-6, rounds[0]["oos_brier"]),
            2,
        ),
        "rounds": rounds,
        "final_predictions": best_eval["rows"],
    }


def predict_behavior_from_stimulus(
    iso_code: str,
    external_shock: float,
    rival_power_ratio: float,
    rival_pain: float,
    misery_index: float,
    debt_service_ratio: float,
    fiscal_tightness: float,
    asset_wealth_drag: float,
    real_cushion: float,
    global_liquidity_squeeze: float = 0.45,
    trauma_trigger: bool = False,
    months_to_cycle_node: float = 12.0,
    evolution_report: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Use the recursively validated theory stack to predict 4D state behavior for any stimulus."""
    rep = evolution_report if evolution_report is not None else run_recursive_evolution()
    trait = load_nation_card(iso_code)
    weights = dict(rep["accepted_weights"])
    if "scarcity_sensitivity" in weights:
        trait.scarcity_sensitivity = float(weights["scarcity_sensitivity"])

    env = EnvironmentState(
        external_shock=external_shock,
        proxy_stress=round(0.40 * misery_index + 0.35 * debt_service_ratio + 0.25 * fiscal_tightness, 3),
        months_to_cycle_node=months_to_cycle_node,
        trauma_trigger=trauma_trigger,
        misery_index=misery_index,
        debt_service_ratio=debt_service_ratio,
        fiscal_tightness=fiscal_tightness,
        asset_wealth_drag=asset_wealth_drag,
        real_cushion=real_cushion,
        rival_power_ratio=rival_power_ratio,
        rival_pain=rival_pain,
        global_liquidity_squeeze=global_liquidity_squeeze,
    )
    prob, action_4d, bd = predict_multidimensional_response(
        trait,
        env,
        active_theories=set(rep["accepted_theories"]),
        theory_weights=weights,
    )
    stance = "强硬管控 / 国家动员反制为主" if prob >= 0.5 else "务实开放 / 阶段休战松绑为主"
    return {
        "iso_code": iso_code,
        "stance": stance,
        "hardline_probability": round(prob, 4),
        "predicted_4d_action": action_4d,
        "active_theories": rep["accepted_theories"],
        "diagnostics": {k: round(v, 4) for k, v in bd.items()},
    }


def print_evolution_report() -> None:
    report = run_recursive_evolution()
    print(f"=== 跨国多周期自动递归进化审计报告（样本池 {report['corpus_size']} 期 | 严格样本外测试 {report['oos_evaluated_episodes']} 期）===")
    im = report["initial_metrics"]
    fm = report["final_metrics"]
    print(
        f"演化起点 v1 -> 最终收敛模型: OOS Brier {im['oos_brier']:.4f} → {fm['oos_brier']:.4f} "
        f"(降幅 {report['total_brier_reduction_pct']:.1f}%) | "
        f"4D动作RMSE {im['oos_4d_rmse']:.4f} → {fm['oos_4d_rmse']:.4f} | "
        f"样本外命中率 {im['oos_accuracy']:.1%} → {fm['oos_accuracy']:.1%}"
    )
    print("-" * 108)
    for r in report["rounds"]:
        print(
            f"Round {r['round']} [{r['status']:8s}] {r['theory_id']:28s} | "
            f"OOS_Brier={r['oos_brier']:.4f} (Δ={r['brier_delta']:+.4f}) | "
            f"4D_RMSE={r['oos_4d_rmse']:.4f} (Δ={r['rmse_delta']:+.4f}) | Acc={r['oos_accuracy']:.1%}"
        )
        if r["top_3_errors"]:
            errs = ", ".join(f"{e['episode_id']}({e['brier']:.2f})" for e in r["top_3_errors"])
            print(f"    -> 当前残差 Top-3: {errs}")


if __name__ == "__main__":
    print_evolution_report()
