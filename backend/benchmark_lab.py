"""严格零泄露“自己做题自己检查”盲测与多轮迭代实验引擎
数据切分（双色球 & 大乐透各 1000 期）：
  - 冷启动历史库：0 .. 599（600 期）
  - 验证调优窗 (Dev Set)：600 .. 849（250 期，所有超参、校准、权重仅在此段求解）
  - 终极独立盲考卷 (Test Set)：850 .. 999（150 期，绝不参与任何调参，仅用于客观验收进步）
"""
import json
import math
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats as scipy_stats

from backend.config import LOTTERIES, evaluate_ticket
from backend.database import load_draws
from backend.postprocess import score_unpopular
from backend.strategies import (
    build_context,
    build_prediction_from_probs,
    get_all_strategies,
    normalize_probs,
)
from backend.strategies.ensemble import AdaptiveEnsembleStrategy, EvolvedChampionStrategy

SCRATCH_DIR = Path(
    os.environ.get(
        "LOTTOLAB_REPORT_DIR",
        str(Path(__file__).resolve().parent.parent / "reports" / "goal_lab"),
    )
)


def precompute_matrices(lottery: str, draws: List[Dict[str, Any]]):
    cfg = LOTTERIES[lottery]
    n = len(draws)
    mm = np.zeros((n, cfg.main_max), dtype=np.float32)
    bm = np.zeros((n, cfg.back_max), dtype=np.float32)
    for i, d in enumerate(draws):
        for x in d["main"]:
            mm[i, x - 1] = 1.0
        for x in d["back"]:
            bm[i, x - 1] = 1.0
    return mm, bm


def calc_logloss_brier(cfg, mp: np.ndarray, bp: np.ndarray, y_m: np.ndarray, y_b: np.ndarray) -> Tuple[float, float]:
    pm = np.clip(mp * cfg.main_count, 1e-5, 1.0 - 1e-5)
    pb = np.clip(bp * cfg.back_count, 1e-5, 1.0 - 1e-5)
    ll_m = -float(np.mean(y_m * np.log(pm) + (1.0 - y_m) * np.log(1.0 - pm)))
    ll_b = -float(np.mean(y_b * np.log(pb) + (1.0 - y_b) * np.log(1.0 - pb)))
    br_m = float(np.mean((pm - y_m) ** 2))
    br_b = float(np.mean((pb - y_b) ** 2))
    return 0.7 * ll_m + 0.3 * ll_b, 0.7 * br_m + 0.3 * br_b


def evaluate_prob_sequence(
    lottery: str,
    draws: List[Dict[str, Any]],
    mm: np.ndarray,
    bm: np.ndarray,
    indices: List[int],
    main_probs_seq: np.ndarray,
    back_probs_seq: np.ndarray,
    n_tickets: int = 5,
    use_orthogonal: bool = False,
    diversity_weight: float = 0.72,
    back_spread: bool = False,
    temperature: float = 2.0,
    unpopular_boost: float = 0.0,
    seed_base: int = 3000,
) -> Dict[str, Any]:
    """在指定期号索引集合上，对给定概率序列进行完整逐期盲测结算"""
    cfg = LOTTERIES[lottery]
    W = len(indices)
    total_cost = 0
    total_prize = 0
    win_draws = 0
    sum_pool_m = 0
    sum_pool_b = 0
    sum_ll = 0.0
    sum_brier = 0.0
    sum_unpop = 0.0
    sum_uniq_m = 0
    sum_uniq_b = 0
    best_lvl = 99
    best_name = "未中奖"
    prize_counts: Dict[str, int] = {}

    for k, t in enumerate(indices):
        actual = draws[t]
        mp = normalize_probs(main_probs_seq[k])
        bp = normalize_probs(back_probs_seq[k])

        ll, brier = calc_logloss_brier(cfg, mp, bp, mm[t], bm[t])
        sum_ll += ll
        sum_brier += brier

        ctx = build_context(
            lottery=lottery,
            draws=draws[:t],
            target_issue=str(actual["issue"]),
            target_date=str(actual["draw_date"]),
            seed=seed_base + k * 53,
            main_mat=mm[:t],
            back_mat=bm[:t],
        )

        # 可选博弈论防撞号微调（对 >31 非生日高号和冷门后区做极轻概率偏置，仅影响选注排序，不破坏校准测量）
        mp_pick = mp.copy()
        bp_pick = bp.copy()
        if unpopular_boost > 0:
            high_mask = np.arange(1, cfg.main_max + 1) > 31
            mp_pick[high_mask] *= 1.0 + 0.18 * unpopular_boost
            mp_pick = normalize_probs(mp_pick)
            if cfg.back_max >= 12:
                cold_b_idx = [i for i in range(cfg.back_max) if (i + 1) in (4, 11, 12, 13, 14, 15)]
                bp_pick[cold_b_idx] *= 1.0 + 0.10 * unpopular_boost
                bp_pick = normalize_probs(bp_pick)

        pred = build_prediction_from_probs(
            ctx,
            mp_pick,
            bp_pick,
            rationale="",
            n_tickets=n_tickets,
            rng_salt=777,
            use_orthogonal=use_orthogonal,
            diversity_weight=diversity_weight,
            back_spread=back_spread,
            temperature=temperature,
        )

        # 如果启用了 unpopular_boost 且使用正交组合，保留高防撞号
        actual_m_set = set(actual["main"])
        actual_b_set = set(actual["back"])
        draw_cost = len(pred["tickets"]) * cfg.ticket_cost
        draw_prize = 0
        u_m, u_b = set(), set()

        for tk in pred["tickets"]:
            lvl, pname, prize = evaluate_ticket(lottery, tk["main"], tk["back"], actual["main"], actual["back"])
            draw_prize += prize
            u_m.update(tk["main"])
            u_b.update(tk["back"])
            sum_unpop += tk["unpopular_score"]
            if lvl > 0:
                prize_counts[pname] = prize_counts.get(pname, 0) + 1
                if lvl < best_lvl:
                    best_lvl = lvl
                    best_name = pname

        total_cost += draw_cost
        total_prize += draw_prize
        if draw_prize > 0:
            win_draws += 1
        sum_pool_m += len(set(pred["pool_main"]) & actual_m_set)
        sum_pool_b += len(set(pred["pool_back"]) & actual_b_set)
        sum_uniq_m += len(u_m)
        sum_uniq_b += len(u_b)

    pool_m_sz = cfg.tier_pools[0][1]
    theo_m = pool_m_sz * (cfg.main_count / cfg.main_max)
    theo_v = pool_m_sz * (cfg.main_count / cfg.main_max) * (1 - cfg.main_count / cfg.main_max) * ((cfg.main_max - pool_m_sz) / max(1, cfg.main_max - 1))
    avg_pm = sum_pool_m / W
    z = (avg_pm - theo_m) / max(1e-9, math.sqrt(theo_v / W))
    pval = float(2.0 * (1.0 - scipy_stats.norm.cdf(abs(z))))

    return {
        "periods": W,
        "total_cost": total_cost,
        "total_prize": total_prize,
        "roi_pct": round((total_prize - total_cost) / max(1, total_cost) * 100.0, 2),
        "win_draws": win_draws,
        "win_rate_pct": round(win_draws / W * 100.0, 2),
        "best_prize": best_name,
        "avg_pool_main": round(avg_pm, 3),
        "avg_pool_back": round(sum_pool_b / W, 3),
        "log_loss": round(sum_ll / W, 5),
        "brier": round(sum_brier / W, 5),
        "avg_unpopular": round(sum_unpop / (W * n_tickets), 1),
        "avg_uniq_main": round(sum_uniq_m / W, 2),
        "avg_uniq_back": round(sum_uniq_b / W, 2),
        "z_score": round(float(z), 2),
        "p_value": round(pval, 4),
    }


def run_round0_baseline(lottery: str, dev_n: int = 250, test_n: int = 150) -> Dict[str, Any]:
    """
    收集全部 17 位基础选手在 400 期 (250 Dev + 150 Test) 严格逐期屏蔽盲测中的原始概率张量与 Round 0 成绩，
    并持久化到 scratch 目录供后续多智能体深度诊断与多轮优化复用。
    """
    t0 = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    draws = load_draws(lottery)
    cfg = LOTTERIES[lottery]
    n = len(draws)
    total_eval = dev_n + test_n
    start_idx = n - total_eval
    mm, bm = precompute_matrices(lottery, draws)

    all_strats = get_all_strategies()
    base_strats = [
        s for s in all_strats if not isinstance(s, (AdaptiveEnsembleStrategy, EvolvedChampionStrategy))
    ]
    strat_ids = [s.id for s in base_strats]
    strat_meta = {s.id: s.meta() for s in base_strats}

    # 存储每期每个选手的原始概率张量: (total_eval, main_max) / (total_eval, back_max)
    raw_mp = {sid: np.zeros((total_eval, cfg.main_max), dtype=np.float64) for sid in strat_ids}
    raw_bp = {sid: np.zeros((total_eval, cfg.back_max), dtype=np.float64) for sid in strat_ids}

    shared_cache: Dict[str, Any] = {}
    eval_indices = list(range(start_idx, n))

    for k, t in enumerate(eval_indices):
        actual = draws[t]
        # 严格屏蔽第 t 期及之后所有开奖结果！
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
            # 只需要单期原始概率分布，n_tickets=1 极快
            out = s.predict(ctx, n_tickets=1)
            raw_mp[s.id][k] = np.asarray(out["main_probs"], dtype=np.float64)
            raw_bp[s.id][k] = np.asarray(out["back_probs"], dtype=np.float64)

    dev_slice = slice(0, dev_n)
    test_slice = slice(dev_n, total_eval)
    dev_indices = eval_indices[dev_slice]
    test_indices = eval_indices[test_slice]

    # 理论均匀随机基准（用于对比 Log-Loss 与 Brier 理论最优下界）
    unif_mp_dev = np.full((dev_n, cfg.main_max), 1.0 / cfg.main_max)
    unif_bp_dev = np.full((dev_n, cfg.back_max), 1.0 / cfg.back_max)
    unif_mp_test = np.full((test_n, cfg.main_max), 1.0 / cfg.main_max)
    unif_bp_test = np.full((test_n, cfg.back_max), 1.0 / cfg.back_max)

    theo_dev_ll, theo_dev_br = 0.0, 0.0
    for k, t in enumerate(dev_indices):
        ll, br = calc_logloss_brier(cfg, unif_mp_dev[k], unif_bp_dev[k], mm[t], bm[t])
        theo_dev_ll += ll
        theo_dev_br += br
    theo_dev_ll /= dev_n
    theo_dev_br /= dev_n

    theo_test_ll, theo_test_br = 0.0, 0.0
    for k, t in enumerate(test_indices):
        ll, br = calc_logloss_brier(cfg, unif_mp_test[k], unif_bp_test[k], mm[t], bm[t])
        theo_test_ll += ll
        theo_test_br += br
    theo_test_ll /= test_n
    theo_test_br /= test_n

    # 评估 Round 0（原始未校准、普通采样无正交分散）全部 17 位单选手
    round0_dev = {}
    round0_test = {}
    for sid in strat_ids:
        round0_dev[sid] = evaluate_prob_sequence(
            lottery, draws, mm, bm, dev_indices, raw_mp[sid][dev_slice], raw_bp[sid][dev_slice],
            n_tickets=5, use_orthogonal=False, back_spread=False, temperature=2.2, seed_base=3100
        )
        round0_test[sid] = evaluate_prob_sequence(
            lottery, draws, mm, bm, test_indices, raw_mp[sid][test_slice], raw_bp[sid][test_slice],
            n_tickets=5, use_orthogonal=False, back_spread=False, temperature=2.2, seed_base=4100
        )

    # 同时评估 Round 0 原始均匀融合基线（非随机 16 位直接等权平均 + 普通采样无正交）
    non_rnd = [sid for sid in strat_ids if sid != "pure_random"]
    eq_mp = np.mean([raw_mp[sid] for sid in non_rnd], axis=0)
    eq_bp = np.mean([raw_bp[sid] for sid in non_rnd], axis=0)
    round0_dev["naive_equal_ensemble"] = evaluate_prob_sequence(
        lottery, draws, mm, bm, dev_indices, eq_mp[dev_slice], eq_bp[dev_slice],
        n_tickets=5, use_orthogonal=False, back_spread=False, temperature=2.2, seed_base=3100
    )
    round0_test["naive_equal_ensemble"] = evaluate_prob_sequence(
        lottery, draws, mm, bm, test_indices, eq_mp[test_slice], eq_bp[test_slice],
        n_tickets=5, use_orthogonal=False, back_spread=False, temperature=2.2, seed_base=4100
    )

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "lottery": lottery,
        "name": cfg.name,
        "total_draws": n,
        "dev_n": dev_n,
        "test_n": test_n,
        "dev_range": f"{draws[dev_indices[0]]['issue']}({draws[dev_indices[0]]['draw_date']}) ~ {draws[dev_indices[-1]]['issue']}({draws[dev_indices[-1]]['draw_date']})",
        "test_range": f"{draws[test_indices[0]]['issue']}({draws[test_indices[0]]['draw_date']}) ~ {draws[test_indices[-1]]['issue']}({draws[test_indices[-1]]['draw_date']})",
        "theo_uniform_dev": {"log_loss": round(theo_dev_ll, 5), "brier": round(theo_dev_br, 5)},
        "theo_uniform_test": {"log_loss": round(theo_test_ll, 5), "brier": round(theo_test_br, 5)},
        "strat_meta": strat_meta,
        "round0_dev": round0_dev,
        "round0_test": round0_test,
        "elapsed_sec": elapsed,
    }

    # 保存原始张量包（供后续多轮优化秒速复用，严格区分 dev/test）
    with open(SCRATCH_DIR / f"signals_{lottery}.pkl", "wb") as fp:
        pickle.dump(
            {
                "lottery": lottery,
                "eval_indices": eval_indices,
                "dev_n": dev_n,
                "test_n": test_n,
                "strat_ids": strat_ids,
                "strat_meta": strat_meta,
                "raw_mp": raw_mp,
                "raw_bp": raw_bp,
            },
            fp,
        )
    with open(SCRATCH_DIR / f"round0_{lottery}.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    for lot in ("ssq", "dlt"):
        res = run_round0_baseline(lot, dev_n=250, test_n=150)
        print(f"\n================ {res['name']} Round 0 零泄露基线 (耗时 {res['elapsed_sec']}s) ================")
        print(f"Dev (250期): {res['dev_range']} | 理论均匀 LogLoss={res['theo_uniform_dev']['log_loss']}")
        print(f"Test(150期): {res['test_range']} | 理论均匀 LogLoss={res['theo_uniform_test']['log_loss']}")
        rows = sorted(res["round0_dev"].items(), key=lambda x: x[1]["log_loss"])
        print("按 Dev 校准 LogLoss 排序（越低越准）：")
        for sid, m in rows:
            name = res["strat_meta"].get(sid, {}).get("name", sid)
            tm = res["round0_test"][sid]
            print(
                f"  {name:18s} | Dev: LL={m['log_loss']:.5f} 期率={m['win_rate_pct']:5.1f}% ROI={m['roi_pct']:6.1f}% 12码={m['avg_pool_main']:.3f} | "
                f"Test: LL={tm['log_loss']:.5f} 期率={tm['win_rate_pct']:5.1f}% ROI={tm['roi_pct']:6.1f}% 12码={tm['avg_pool_main']:.3f}"
            )
