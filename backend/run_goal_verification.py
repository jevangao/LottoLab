"""LottoLab v3.0 终极全链路多轮盲测验收脚本 (Round 0 -> Round 4)
严格纪律：
  - 每一期 t 严格只允许可见 draws[:t]（完全屏蔽当期与未来开奖信息）
  - 所有超参、校准与权重 100% 源自 Dev 250 期
  - 最近 150 期（Test 盲考卷）全程零泄露，仅用于客观验收 Round 0 -> Round 4 的真实进步！
  - 每个轮次在 5 组独立随机种子上求均值±标准差，消除单种子偶然运气干扰！
"""
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from backend.benchmark_lab import (
    SCRATCH_DIR,
    calc_logloss_brier,
    evaluate_prob_sequence,
    precompute_matrices,
)
from backend.config import LOTTERIES, evaluate_ticket
from backend.database import clear_evolution_history, init_db, load_draws
from backend.evolution import run_evolution_step
from backend.strategies import build_context, build_prediction_from_probs, get_all_strategies, normalize_probs
from backend.strategies.ensemble import (
    OPTIMAL_PORTFOLIO_V3,
    OPTIMAL_WEIGHTS_V3,
    AdaptiveEnsembleStrategy,
    EvolvedChampionStrategy,
)


def _eval_multi_seed(
    lottery: str,
    draws: List[Dict[str, Any]],
    mm: np.ndarray,
    bm: np.ndarray,
    indices: List[int],
    mp_seq: np.ndarray,
    bp_seq: np.ndarray,
    n_seeds: int = 5,
    **kwargs,
) -> Dict[str, Any]:
    """用多组随机种子评测，汇报均值和标准差，杜绝凑运气"""
    runs = []
    for s_i in range(n_seeds):
        r = evaluate_prob_sequence(
            lottery,
            draws,
            mm,
            bm,
            indices,
            mp_seq,
            bp_seq,
            seed_base=5000 + s_i * 1009,
            **kwargs,
        )
        runs.append(r)

    def mean_sd(key):
        vals = [x[key] for x in runs]
        return round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)

    wr_m, wr_s = mean_sd("win_rate_pct")
    roi_m, roi_s = mean_sd("roi_pct")
    unp_m, _ = mean_sd("avg_unpopular")
    um_m, _ = mean_sd("avg_uniq_main")
    ub_m, _ = mean_sd("avg_uniq_back")

    return {
        "periods": runs[0]["periods"],
        "log_loss": runs[0]["log_loss"],
        "brier": runs[0]["brier"],
        "avg_pool_main": runs[0]["avg_pool_main"],
        "avg_pool_back": runs[0]["avg_pool_back"],
        "z_score": runs[0]["z_score"],
        "p_value": runs[0]["p_value"],
        "win_rate_mean": round(wr_m, 2),
        "win_rate_sd": round(wr_s, 2),
        "roi_mean": round(roi_m, 2),
        "roi_sd": round(roi_s, 2),
        "avg_unpopular": round(unp_m, 1),
        "avg_uniq_main": round(um_m, 2),
        "avg_uniq_back": round(ub_m, 2),
        "total_prize_avg": round(float(np.mean([x["total_prize"] for x in runs])), 1),
        "total_cost": runs[0]["total_cost"],
    }


def _run_hedge_blended_probs(
    lottery: str,
    mm: np.ndarray,
    bm: np.ndarray,
    eval_indices: List[int],
    v3_mp: Dict[str, np.ndarray],
    v3_bp: Dict[str, np.ndarray],
    member_ids: List[str],
) -> tuple[np.ndarray, np.ndarray]:
    """严格因果计算 85% 去冗余最优权重 + 15% Hedge 在线指数权重融合概率序列"""
    cfg = LOTTERIES[lottery]
    anchor_cfg = OPTIMAL_WEIGHTS_V3[lottery]
    anchor = np.array([anchor_cfg[sid] for sid in member_ids], dtype=np.float64)
    anchor /= anchor.sum()

    hw = np.ones(len(member_ids), dtype=np.float64)
    total_eval = len(eval_indices)
    out_mp = np.zeros((total_eval, cfg.main_max), dtype=np.float64)
    out_bp = np.zeros((total_eval, cfg.back_max), dtype=np.float64)

    for k, t in enumerate(eval_indices):
        hw_norm = hw / hw.sum()
        w = 0.85 * anchor + 0.15 * hw_norm
        w /= w.sum()
        mp = sum(w[i] * v3_mp[sid][k] for i, sid in enumerate(member_ids))
        bp = sum(w[i] * v3_bp[sid][k] for i, sid in enumerate(member_ids))
        out_mp[k] = normalize_probs(mp)
        out_bp[k] = normalize_probs(bp)

        # 用当期真实开奖结果更新下一期 Hedge 权重（绝对因果，无未来泄露）
        y_m, y_b = mm[t], bm[t]
        for i, sid in enumerate(member_ids):
            ll, _ = calc_logloss_brier(cfg, v3_mp[sid][k], v3_bp[sid][k], y_m, y_b)
            # 12 码池命中数
            top12 = np.argsort(-v3_mp[sid][k])[:12]
            hits = float(y_m[top12].sum())
            reward = 0.20 * hits - 1.5 * ll
            hw[i] = 0.94 * hw[i] * math.exp(0.25 * reward) + 0.06
        hw /= float(hw.mean()) or 1.0

    return out_mp, out_bp


def run_full_verification(lottery: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    draws = load_draws(lottery)
    cfg = LOTTERIES[lottery]
    mm, bm = precompute_matrices(lottery, draws)

    # 加载 Round 0 原始未优化信号包（用于严格同口径对比 Round 0 vs Round 1..4）
    with open(SCRATCH_DIR / f"signals_{lottery}.pkl", "rb") as fp:
        r0_pack = pickle.load(fp)
    with open(SCRATCH_DIR / f"round0_{lottery}.json", "r", encoding="utf-8") as fp:
        r0_json = json.load(fp)

    eval_indices = r0_pack["eval_indices"]
    dev_n = r0_pack["dev_n"]
    total_eval = len(eval_indices)
    dev_slice = slice(0, dev_n)
    test_slice = slice(dev_n, total_eval)
    dev_indices = eval_indices[dev_slice]
    test_indices = eval_indices[test_slice]

    # 重新收集 v3.0 重构校准后的全部 17 位基础流派 400 期零泄露信号
    all_strats = get_all_strategies()
    base_strats = [
        s for s in all_strats if not isinstance(s, (AdaptiveEnsembleStrategy, EvolvedChampionStrategy))
    ]
    strat_ids = [s.id for s in base_strats]
    non_rnd = [sid for sid in strat_ids if sid != "pure_random"]

    v3_mp = {sid: np.zeros((total_eval, cfg.main_max), dtype=np.float64) for sid in strat_ids}
    v3_bp = {sid: np.zeros((total_eval, cfg.back_max), dtype=np.float64) for sid in strat_ids}
    shared_cache: Dict[str, Any] = {}

    for k, t in enumerate(eval_indices):
        actual = draws[t]
        ctx = build_context(
            lottery=lottery,
            draws=draws[:t],
            target_issue=str(actual["issue"]),
            target_date=str(actual["draw_date"]),
            seed=20260 + k * 37,
            main_mat=mm[:t],
            back_mat=bm[:t],
            cache=shared_cache,
        )
        for s in base_strats:
            out = s.predict(ctx, n_tickets=1)
            v3_mp[s.id][k] = np.asarray(out["main_probs"], dtype=np.float64)
            v3_bp[s.id][k] = np.asarray(out["back_probs"], dtype=np.float64)

    # 1. 单流派升级前后对比（全部 16 个非随机流派 + 纯随机，在 Dev 250 与 Test 150 上）
    per_strategy_upgrade = []
    for sid in strat_ids:
        r0_dev_ll = r0_json["round0_dev"][sid]["log_loss"]
        r0_test_ll = r0_json["round0_test"][sid]["log_loss"]
        r0_test_br = r0_json["round0_test"][sid]["brier"]

        # v3.0 单流派 Test 150 LogLoss & Brier & 12码
        v3_dev_eval = evaluate_prob_sequence(
            lottery, draws, mm, bm, dev_indices, v3_mp[sid][dev_slice], v3_bp[sid][dev_slice],
            n_tickets=5, use_orthogonal=(sid != "pure_random"), back_spread=(sid != "pure_random"),
            diversity_weight=0.75, temperature=1.8, seed_base=5000
        )
        v3_test_eval = evaluate_prob_sequence(
            lottery, draws, mm, bm, test_indices, v3_mp[sid][test_slice], v3_bp[sid][test_slice],
            n_tickets=5, use_orthogonal=(sid != "pure_random"), back_spread=(sid != "pure_random"),
            diversity_weight=0.75, temperature=1.8, seed_base=6000
        )
        per_strategy_upgrade.append(
            {
                "id": sid,
                "name": r0_json["strat_meta"][sid]["name"],
                "group": r0_json["strat_meta"][sid]["group"],
                "r0_dev_ll": r0_dev_ll,
                "v3_dev_ll": v3_dev_eval["log_loss"],
                "r0_test_ll": r0_test_ll,
                "v3_test_ll": v3_test_eval["log_loss"],
                "delta_test_ll": round(v3_test_eval["log_loss"] - r0_test_ll, 5),
                "r0_test_brier": r0_test_br,
                "v3_test_brier": v3_test_eval["brier"],
                "r0_test_wr": r0_json["round0_test"][sid]["win_rate_pct"],
                "v3_test_wr": v3_test_eval["win_rate_pct"],
                "r0_test_roi": r0_json["round0_test"][sid]["roi_pct"],
                "v3_test_roi": v3_test_eval["roi_pct"],
                "v3_test_pool12": v3_test_eval["avg_pool_main"],
                "v3_test_p": v3_test_eval["p_value"],
            }
        )

    # 2. 五轮核心里程碑严格 5-Seed 对比 (Dev 250 + 独立盲考 Test 150)
    r0_eq_mp = np.mean([r0_pack["raw_mp"][sid] for sid in non_rnd], axis=0)
    r0_eq_bp = np.mean([r0_pack["raw_bp"][sid] for sid in non_rnd], axis=0)

    v3_eq_mp = np.mean([v3_mp[sid] for sid in non_rnd], axis=0)
    v3_eq_bp = np.mean([v3_bp[sid] for sid in non_rnd], axis=0)

    opt_w = OPTIMAL_WEIGHTS_V3[lottery]
    v3_opt_mp = sum(opt_w[sid] * v3_mp[sid] for sid in non_rnd)
    v3_opt_bp = sum(opt_w[sid] * v3_bp[sid] for sid in non_rnd)

    v3_hedge_mp, v3_hedge_bp = _run_hedge_blended_probs(lottery, mm, bm, eval_indices, v3_mp, v3_bp, non_rnd)
    opt_p = OPTIMAL_PORTFOLIO_V3[lottery]

    milestones = [
        (
            "Baseline_PureRandom",
            "对照组 · 纯随机机选 (5注)",
            v3_mp["pure_random"],
            v3_bp["pure_random"],
            dict(use_orthogonal=False, back_spread=False, temperature=1.0, unpopular_boost=0.0),
        ),
        (
            "Round0_RawNaive",
            "Round 0 · 优化前基线 (未校准等权 + 普通采样)",
            r0_eq_mp,
            r0_eq_bp,
            dict(use_orthogonal=False, back_spread=False, temperature=2.2, unpopular_boost=0.0),
        ),
        (
            "Round1_RefactoredEqual",
            "Round 1 · 16派源码重构与校准 (等权 + 普通采样)",
            v3_eq_mp,
            v3_eq_bp,
            dict(use_orthogonal=False, back_spread=False, temperature=1.8, unpopular_boost=0.0),
        ),
        (
            "Round2_OptimalWeights",
            "Round 2 · 去冗余16派最优权重+Hedge (普通采样)",
            v3_hedge_mp,
            v3_hedge_bp,
            dict(use_orthogonal=False, back_spread=False, temperature=1.8, unpopular_boost=0.0),
        ),
        (
            "Round3_OrthogonalSpread",
            "Round 3 · 最优权重 + 次模正交覆盖 + 最优后区分散",
            v3_hedge_mp,
            v3_hedge_bp,
            dict(use_orthogonal=True, back_spread=True, diversity_weight=opt_p["diversity_weight"], temperature=1.8, unpopular_boost=0.0),
        ),
        (
            "Round4_V3Ultimate",
            "Round 4 · v3.0 终极完全体 (+ 护后区博弈论防撞优化)",
            v3_opt_mp,
            v3_opt_bp,
            dict(
                use_orthogonal=True,
                back_spread=True,
                diversity_weight=opt_p["diversity_weight"],
                temperature=1.8,
                unpopular_boost=opt_p["unpopular_boost"],
            ),
        ),
    ]

    milestone_results = []
    for mid, label, m_seq, b_seq, kw in milestones:
        dev_m = _eval_multi_seed(lottery, draws, mm, bm, dev_indices, m_seq[dev_slice], b_seq[dev_slice], n_seeds=5, **kw)
        test_m = _eval_multi_seed(lottery, draws, mm, bm, test_indices, m_seq[test_slice], b_seq[test_slice], n_seeds=5, **kw)
        milestone_results.append({"id": mid, "label": label, "dev": dev_m, "test": test_m})

    # 3. 顺便重置并跑 3 代 v3.0 Walk-Forward 进化记录落盘到 SQLite（让前端进化实验室直接展示最新 16 派数据）
    clear_evolution_history(lottery)
    evo_res = run_evolution_step(lottery, draws, generations_to_run=3, train_periods=90, oos_periods=60, population_size=12)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "lottery": lottery,
        "name": cfg.name,
        "dev_range": r0_json["dev_range"],
        "test_range": r0_json["test_range"],
        "theo_uniform_test": r0_json["theo_uniform_test"],
        "optimal_weights": OPTIMAL_WEIGHTS_V3[lottery],
        "optimal_portfolio": OPTIMAL_PORTFOLIO_V3[lottery],
        "per_strategy_upgrade": per_strategy_upgrade,
        "milestones": milestone_results,
        "evolution_summary": {
            "active_gen": evo_res["active_champion"]["generation"] if evo_res["active_champion"] else 0,
            "total_gens": evo_res["total_generations"],
            "history_brief": [
                {
                    "gen": h["generation"],
                    "promoted": h["promoted"],
                    "train_roi": h["train_roi"],
                    "oos_roi": h["oos_roi"],
                    "oos_wr": h["oos_win_rate"],
                    "oos_ll": h["oos_log_loss"],
                }
                for h in evo_res["history"]
            ],
        },
        "elapsed_sec": elapsed,
    }
    with open(SCRATCH_DIR / f"final_v3_verification_{lottery}.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    return report


if __name__ == "__main__":
    init_db()
    for lot in ("ssq", "dlt"):
        rep = run_full_verification(lot)
        print(f"\n==================== {rep['name']} v3.0 终极零泄露多轮验收 (耗时 {rep['elapsed_sec']}s) ====================")
        print(f"独立盲考 Test 150期: {rep['test_range']} | 理论均匀下界 LL={rep['theo_uniform_test']['log_loss']} Brier={rep['theo_uniform_test']['brier']}")
        print("\n[里程碑 5-Seed 均值对比 — 终极独立盲考卷 Test 150 期]")
        for ms in rep["milestones"]:
            t = ms["test"]
            print(
                f"  {ms['label']:42s} | LL={t['log_loss']:.5f} Brier={t['brier']:.5f} | "
                f"期率={t['win_rate_mean']:5.2f}%±{t['win_rate_sd']:.2f} | ROI={t['roi_mean']:6.2f}%±{t['roi_sd']:.2f} | "
                f"唯一球={t['avg_uniq_main']:4.1f}+{t['avg_uniq_back']:4.1f} | 防撞={t['avg_unpopular']:4.1f} | 12码={t['avg_pool_main']:.3f}"
            )
        print("\n[核心单流派 Test 150 期升级前后对比 (按 ΔLL 降幅排序前 8)]")
        for s in sorted(rep["per_strategy_upgrade"], key=lambda x: x["delta_test_ll"])[:8]:
            print(
                f"  {s['name']:18s} | LL: {s['r0_test_ll']:.5f} -> {s['v3_test_ll']:.5f} ({s['delta_test_ll']:+.5f}) | "
                f"期率: {s['r0_test_wr']:4.1f}% -> {s['v3_test_wr']:4.1f}% | ROI: {s['r0_test_roi']:6.1f}% -> {s['v3_test_roi']:6.1f}%"
            )
