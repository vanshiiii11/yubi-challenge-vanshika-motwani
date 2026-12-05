"""Unified CLI for tuning, fast sample evaluation (`make run`), and full evaluation (`make full`)."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from src.agent.avellaneda_stoikov import AdaptiveASAgent
from src.agent.config import AgentConfig
from src.eval.runner import (
    environment_metadata,
    evaluate_agent_suite,
    format_leaderboard_table,
    run_ablations,
    run_regime_breakdown,
    run_stress_suite,
    run_tournament,
)
from src.risk.config import RiskConfig
from src.sim.config import SimConfig
from src.sim.engine import ExchangeSimulator
from src.tune.search import DEV_SEEDS, FRESH_TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS, tune_agent


def load_configs(
    sim_path: Path,
    agent_path: Path,
    risk_path: Path,
) -> tuple[SimConfig, AgentConfig, RiskConfig]:
    """Load JSON configs or instantiate defaults if not yet saved."""
    sim_cfg = SimConfig.model_validate_json(sim_path.read_text(encoding="utf-8")) if sim_path.exists() else SimConfig()
    agent_cfg = (
        AgentConfig.model_validate_json(agent_path.read_text(encoding="utf-8"))
        if agent_path.exists()
        else AgentConfig()
    )
    risk_cfg = (
        RiskConfig.model_validate_json(risk_path.read_text(encoding="utf-8"))
        if risk_path.exists()
        else RiskConfig()
    )
    return sim_cfg, agent_cfg, risk_cfg


def generate_sample_data(sim_cfg: SimConfig, agent_cfg: AgentConfig, risk_cfg: RiskConfig, out_csv: Path) -> None:
    """Generate a deterministic sample market & equity trace on sample seed 9000."""
    from src.eval.runner import build_adapter

    sample_seed = 9000  # strictly disjoint from TRAIN(1000s)/VAL(2000s)/TEST(3000s)
    sim = ExchangeSimulator(sim_cfg)
    adapter = build_adapter(AdaptiveASAgent("adaptive_as", agent_cfg), sim_cfg, risk_cfg)
    res = sim.run(seed=sample_seed, adapters=[adapter])
    ep = res.agent_results["adaptive_as"]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "mid_price", "fair_price", "equity", "cash", "inventory_lots", "regime"])
        for pt in ep.equity_curve:
            writer.writerow(
                [
                    f"{pt.timestamp:.3f}",
                    f"{pt.mid_price:.4f}",
                    f"{pt.fair_price:.4f}",
                    f"{pt.equity:.4f}",
                    f"{pt.cash:.4f}",
                    pt.inventory_lots,
                    pt.regime.value,
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Adversarial Market-Making Agent CLI")
    parser.add_argument(
        "mode",
        choices=["fast", "full", "fresh", "tune", "sample"],
        help="Execution mode: fast (make run), full (dev range), fresh (clean 4000..4054), tune, or sample.",
    )
    parser.add_argument("--sim-config", type=Path, default=Path("configs/sim_default.json"))
    parser.add_argument("--agent-config", type=Path, default=Path("configs/tuned_agent.json"))
    parser.add_argument("--risk-config", type=Path, default=Path("configs/risk_default.json"))
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()

    if args.mode == "tune":
        sim_cfg = SimConfig.model_validate_json(args.sim_config.read_text(encoding="utf-8")) if args.sim_config.exists() else SimConfig()
        risk_cfg = RiskConfig.model_validate_json(args.risk_config.read_text(encoding="utf-8")) if args.risk_config.exists() else RiskConfig()
        best_cfg, summary = tune_agent(
            sim_cfg=sim_cfg,
            risk_cfg=risk_cfg,
            output_path=args.agent_config,
            n_trials=args.trials,
        )
        print("Tuning complete:", json.dumps(summary, indent=2))
        print("Saved tuned config to", args.agent_config)
        return

    sim_cfg, agent_cfg, risk_cfg = load_configs(args.sim_config, args.agent_config, args.risk_config)

    if args.mode == "sample":
        out_csv = Path("data/sample_market_trace.csv")
        generate_sample_data(sim_cfg, agent_cfg, risk_cfg, out_csv)
        print(f"Generated sample trace at {out_csv}")
        return

    is_full = args.mode == "full"
    is_fresh = args.mode == "fresh"
    if is_fresh:
        eval_seeds = FRESH_TEST_SEEDS
        regime_seeds = FRESH_TEST_SEEDS[:15]
        tourney_seeds = FRESH_TEST_SEEDS[:20]
        stress_seeds = FRESH_TEST_SEEDS[:15]
        seed_label = f"FRESH_TEST={eval_seeds[0]}..{eval_seeds[-1]} (n={len(eval_seeds)})"
        report_name = "fresh_eval_report.json"
    elif is_full:
        eval_seeds = DEV_SEEDS
        regime_seeds = DEV_SEEDS[:15]
        tourney_seeds = DEV_SEEDS[:20]
        stress_seeds = DEV_SEEDS[:15]
        seed_label = f"DEV_VAL={eval_seeds[0]}..{eval_seeds[-1]} (n={len(eval_seeds)})"
        report_name = "dev_eval_report.json"
    else:
        eval_seeds = DEV_SEEDS[:10]
        regime_seeds = DEV_SEEDS[:4]
        tourney_seeds = DEV_SEEDS[:6]
        stress_seeds = DEV_SEEDS[:4]
        seed_label = f"DEV_FAST={eval_seeds[0]}..{eval_seeds[-1]} (n={len(eval_seeds)})"
        report_name = "fast_eval_report.json"

    meta = environment_metadata(
        sim_cfg,
        agent_cfg,
        risk_cfg,
        seed_summary=(
            f"TRAIN={TRAIN_SEEDS[0]}..{TRAIN_SEEDS[-1]}, "
            f"VAL={VAL_SEEDS[0]}..{VAL_SEEDS[-1]}, "
            f"{seed_label}"
        ),
    )
    print("\n=== ENVIRONMENT & REPRODUCIBILITY ===")
    print(json.dumps(meta, indent=2))

    # Generate deterministic sample trace on disjoint seed 9000
    generate_sample_data(sim_cfg, agent_cfg, risk_cfg, Path("data/sample_market_trace.csv"))

    # 1. Held-out test evaluation + ablations
    ablations = run_ablations(agent_cfg, sim_cfg, risk_cfg, eval_seeds)
    print(format_leaderboard_table(ablations, f"Held-Out Ablation Study ({len(eval_seeds)} Test Seeds)"))

    # 2. Full agent single-run throughput & latency stats
    full_agg, _, single_eps_sec = evaluate_agent_suite(
        "Adaptive A-S (Full)",
        lambda: AdaptiveASAgent("adaptive_as", agent_cfg),
        sim_cfg,
        risk_cfg,
        eval_seeds,
    )
    print(
        f"\n[Benchmark] Single-Agent Simulator Throughput: {single_eps_sec:,.0f} events/sec | "
        f"Agent Decision Latency p50={full_agg.p50_latency_us:.1f}us "
        f"p95={full_agg.p95_latency_us:.1f}us p99={full_agg.p99_latency_us:.1f}us | "
        f"95% CI PnL=[{full_agg.ci95_low_pnl:+.2f}, {full_agg.ci95_high_pnl:+.2f}]"
    )

    # 3. Regime breakdown
    regimes = run_regime_breakdown(
        lambda: AdaptiveASAgent("adaptive_as", agent_cfg),
        sim_cfg,
        risk_cfg,
        regime_seeds,
    )
    print(format_leaderboard_table(list(regimes.values()), f"Regime Breakdown ({len(regime_seeds)} Test Seeds/Regime)"))

    # 4. Multi-agent shared-book tournament + head-to-head
    leaderboard, h2h, tourney_eps_sec = run_tournament(agent_cfg, sim_cfg, risk_cfg, tourney_seeds)
    print(format_leaderboard_table(leaderboard, f"Shared-Book Tournament Leaderboard ({len(tourney_seeds)} Test Seeds)"))
    print(f"[Benchmark] Multi-Agent Tournament Throughput: {tourney_eps_sec:,.0f} events/sec")

    print("\n=== Head-to-Head vs Adaptive A-S ===")
    for opp_name, hero_m, opp_m in h2h:
        print(
            f"  vs {opp_name:<22} -> AdaptiveAS PnL={hero_m.mean_pnl:+7.2f} (Sharpe={hero_m.mean_sharpe:5.2f}, AS={hero_m.mean_adverse_selection:5.2f}) | "
            f"{opp_name} PnL={opp_m.mean_pnl:+7.2f} (Sharpe={opp_m.mean_sharpe:5.2f}, AS={opp_m.mean_adverse_selection:5.2f})"
        )

    # 5. Stress suite
    stress = run_stress_suite(agent_cfg, sim_cfg, risk_cfg, stress_seeds)
    print(f"\n=== Stress Suite ({len(stress_seeds)} Test Seeds/Scenario) ===")
    for s_name, hero_m, leg_m in stress:
        print(
            f"  {s_name:<24} -> AdaptiveAS PnL={hero_m.mean_pnl:+7.2f} (DD={hero_m.mean_max_drawdown:5.2f}, KS={hero_m.kill_switch_rate*100:4.0f}%) | "
            f"LegacyV1 PnL={leg_m.mean_pnl:+7.2f} (DD={leg_m.mean_max_drawdown:5.2f}, KS={leg_m.kill_switch_rate*100:4.0f}%)"
        )

    # Persist structured report
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "environment": meta,
        "throughput_single_events_per_sec": single_eps_sec,
        "throughput_tournament_events_per_sec": tourney_eps_sec,
        "ablations": [asdict(a) for a in ablations],
        "regimes": {k: asdict(v) for k, v in regimes.items()},
        "tournament_leaderboard": [asdict(r) for r in leaderboard],
        "head_to_head": [
            {"opponent": opp, "adaptive_as": asdict(h), "opponent_metrics": asdict(o)}
            for opp, h, o in h2h
        ],
        "stress_suite": [
            {"scenario": s, "adaptive_as": asdict(h), "legacy_v1": asdict(l)}
            for s, h, l in stress
        ],
    }
    (reports_dir / report_name).write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved report to reports/{report_name}")


if __name__ == "__main__":
    main()
