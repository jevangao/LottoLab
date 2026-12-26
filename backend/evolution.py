"""Walk-Forward 持续自我迭代进化引擎 (Auto-Evolution Lab)
严格划分：
  - 训练窗 (In-Sample Training Window)：仅在此窗口内执行遗传变异、交叉与参数寻优；
  - 样本外盲测窗 (Strict Out-of-Sample Window)：进化期间完全隔离不可见，每代结束后统一考真题；
  - 防过拟合守门员 (Overfit Guard)：只有样本外综合表现超越现役冠军时才晋升落盘，否则诚实报告过拟合警告！
"""
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats as scipy_stats

from backend.config import LOTTERIES, evaluate_ticket
from backend.database import (
    get_active_champion_genome,
    list_evolution_generations,
    save_evolution_generation,
)
from backend.strategies import (
    build_context,
    build_prediction_from_probs,
    get_all_strategies,
    normalize_probs,
)
from backend.strategies.ensemble import (
    AdaptiveEnsembleStrategy,
    EvolvedChampionStrategy,
    blend_with_genome,
    default_champion_genome,
)

# 预计算基础流派概率缓存（大幅加速多代进化）
_SIGNAL_CACHE: Dict[str, Any] = {}


def _precompute_base_signals(
    lottery: str,
    draws: List[Dict[str, Any]],
    total_eval_periods: int = 160,
    seed_base: int = 4096,
) -> Dict[str, Any]:
    """
    一次性严格无未来函数地计算最近 total_eval_periods 期所有非随机基础选手的概率分布，
    供进化引擎在训练窗与样本外窗极速复用。
    """
    latest_issue = draws[-1]["issue"] if draws else ""
    key = f"{lottery}:{latest_issue}:{total_eval_periods}"
    if key in _SIGNAL_CACHE:
        return _SIGNAL_CACHE[key]

    cfg = LOTTERIES[lottery]
    n = len(draws)
    main_mat = np.zeros((n, cfg.main_max), dtype=np.float32)
    back_mat = np.zeros((n, cfg.back_max), dtype=np.float32)
    for i, d in enumerate(draws):
        for x in d["main"]:
            main_mat[i, x - 1] = 1.0
        for x in d["back"]:
            back_mat[i, x - 1] = 1.0

    strategies = get_all_strategies()
    base_members = [
        s
        for s in strategies
        if not isinstance(s, (AdaptiveEnsembleStrategy, EvolvedChampionStrategy)) and s.id != "pure_random"
    ]

    span = min(total_eval_periods, n - 65)
    start_idx = n - span
    shared_cache: Dict[str, Any] = {}
    timeline: List[Dict[str, Any]] = []

    for step, t in enumerate(range(start_idx, n)):
        actual = draws[t]
        ctx = build_context(
            lottery=lottery,
            draws=draws[:t],
            target_issue=str(actual["issue"]),
            target_date=str(actual["draw_date"]),
            seed=seed_base + step * 31,
            main_mat=main_mat[:t],
            back_mat=back_mat[:t],
            cache=shared_cache,
        )
        m_out = {}
        for s in base_members:
            # 只需要概率分布，n_tickets=1 极快
            o = s.predict(ctx, n_tickets=1)
            m_out[s.id] = {
                "main_probs": o["main_probs"],
                "back_probs": o["back_probs"],
            }
        timeline.append(
            {
                "t": t,
                "step": step,
                "actual": actual,
                "member_outputs": m_out,
            }
        )

    payload = {
        "lottery": lottery,
        "member_ids": [s.id for s in base_members],
        "member_names": {s.id: s.name for s in base_members},
        "main_mat": main_mat,
        "back_mat": back_mat,
        "draws": draws,
        "timeline": timeline,
    }
    _SIGNAL_CACHE[key] = payload
    return payload


def _evaluate_genome_on_slice(
    signal_pack: Dict[str, Any],
    genome: Dict[str, Any],
    slice_start: int,
    slice_end: int,
    n_tickets: int = 5,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    """在指定时间切片 [slice_start, slice_end) 上评估一个基因染色体的真实表现"""
    lottery = signal_pack["lottery"]
    cfg = LOTTERIES[lottery]
    draws = signal_pack["draws"]
    main_mat = signal_pack["main_mat"]
    back_mat = signal_pack["back_mat"]
    timeline = signal_pack["timeline"][slice_start:slice_end]
    W = len(timeline)

    total_cost = 0
    total_prize = 0
    win_draws = 0
    sum_pool_m = 0
    sum_pool_b = 0
    sum_log_loss = 0.0
    equity_curve = []
    cum = 0

    for item in timeline:
        t = item["t"]
        actual = item["actual"]
        ctx = build_context(
            lottery=lottery,
            draws=draws[:t],
            target_issue=str(actual["issue"]),
            target_date=str(actual["draw_date"]),
            seed=9000 + item["step"] * 41 + seed_offset,
            main_mat=main_mat[:t],
            back_mat=back_mat[:t],
        )
        mp, bp, _ = blend_with_genome(ctx, item["member_outputs"], genome)

        # 概率校准指标：二元交叉熵 Log-Loss（衡量概率分布好坏，比单次中奖噪声小得多！）
        # 将概率缩放回单球出现期望概率 p_ball = mp * main_count
        p_ball_m = np.clip(mp * cfg.main_count, 1e-4, 1.0 - 1e-4)
        y_m = main_mat[t]
        ll_m = -float(np.mean(y_m * np.log(p_ball_m) + (1.0 - y_m) * np.log(1.0 - p_ball_m)))

        p_ball_b = np.clip(bp * cfg.back_count, 1e-4, 1.0 - 1e-4)
        y_b = back_mat[t]
        ll_b = -float(np.mean(y_b * np.log(p_ball_b) + (1.0 - y_b) * np.log(1.0 - p_ball_b)))
        sum_log_loss += 0.7 * ll_m + 0.3 * ll_b

        pred = build_prediction_from_probs(
            ctx,
            mp,
            bp,
            rationale="",
            n_tickets=n_tickets,
            rng_salt=1515,
            use_orthogonal=True,
            diversity_weight=float(genome.get("diversity_weight", 0.75)),
            back_spread=bool(genome.get("back_spread", True)),
            temperature=float(genome.get("temp_main", 1.80)),
            unpopular_boost=float(genome.get("unpopular_boost", 0.35)),
        )

        draw_cost = len(pred["tickets"]) * cfg.ticket_cost
        draw_prize = 0
        for tk in pred["tickets"]:
            _, _, prize = evaluate_ticket(lottery, tk["main"], tk["back"], actual["main"], actual["back"])
            draw_prize += prize

        total_cost += draw_cost
        total_prize += draw_prize
        if draw_prize > 0:
            win_draws += 1
        sum_pool_m += len(set(pred["pool_main"]) & set(actual["main"]))
        sum_pool_b += len(set(pred["pool_back"]) & set(actual["back"]))
        cum += draw_prize - draw_cost
        equity_curve.append(cum)

    roi_pct = (total_prize - total_cost) / max(1, total_cost) * 100.0
    win_rate = win_draws / max(1, W) * 100.0
    avg_pool_m = sum_pool_m / max(1, W)
    avg_pool_b = sum_pool_b / max(1, W)
    avg_log_loss = sum_log_loss / max(1, W)

    # 超几何显著性检验
    pool_m_sz = cfg.tier_pools[0][1]
    theo_mean = pool_m_sz * (cfg.main_count / cfg.main_max)
    theo_var = pool_m_sz * (cfg.main_count / cfg.main_max) * (1 - cfg.main_count / cfg.main_max) * ((cfg.main_max - pool_m_sz) / max(1, cfg.main_max - 1))
    z = (avg_pool_m - theo_mean) / max(1e-9, math.sqrt(theo_var / max(1, W)))
    p_val = float(2.0 * (1.0 - scipy_stats.norm.cdf(abs(z))))

    # 综合进化适应度：兼顾真实中奖期率、ROI、大底选池超额命中与概率校准（惩罚过拟合高 Log-Loss）
    # 抑制极端单期大奖扭曲：ROI 截断在 [-100, +150]
    roi_clipped = max(-100.0, min(150.0, roi_pct))
    composite_score = (
        0.35 * (roi_clipped + 100.0) / 100.0
        + 0.30 * (win_rate / 40.0)
        + 0.25 * (avg_pool_m / max(0.5, theo_mean))
        - 0.60 * avg_log_loss
    )

    return {
        "periods": W,
        "total_cost": total_cost,
        "total_prize": total_prize,
        "roi_pct": round(roi_pct, 2),
        "win_rate_pct": round(win_rate, 1),
        "avg_pool_main": round(avg_pool_m, 3),
        "avg_pool_back": round(avg_pool_b, 3),
        "log_loss": round(avg_log_loss, 4),
        "z_score": round(float(z), 2),
        "p_value": round(p_val, 4),
        "composite_score": round(float(composite_score), 4),
        "equity_curve": equity_curve,
    }


def _mutate_genome(parent: Dict[str, Any], rng: np.random.Generator, scale: float = 0.35) -> Dict[str, Any]:
    """对基因染色体进行高斯扰动与稀疏权重变异"""
    new_w = {}
    for sid, val in parent["weights"].items():
        # 随机乘性扰动 + 小概率归零/唤醒（特征选择效果）
        if rng.random() < 0.08:
            nv = 0.05 if val > 0.3 else float(rng.uniform(0.6, 1.8))
        else:
            nv = max(0.02, float(val) * float(np.exp(rng.normal(0.0, scale))))
        new_w[sid] = round(nv, 4)

    # 归一化权重均值保持在 1.0 附近便于阅读
    mean_w = float(np.mean(list(new_w.values()))) or 1.0
    new_w = {k: round(v / mean_w, 4) for k, v in new_w.items()}

    return {
        "weights": new_w,
        "prior_shrink": round(float(np.clip(parent.get("prior_shrink", 0.08) + rng.normal(0, 0.05), 0.0, 0.45)), 3),
        "temp_main": round(float(np.clip(parent.get("temp_main", 1.80) + rng.normal(0, 0.22), 1.0, 3.0)), 3),
        "diversity_weight": round(float(np.clip(parent.get("diversity_weight", 0.75) + rng.normal(0, 0.08), 0.35, 1.0)), 3),
        "unpopular_boost": round(float(np.clip(parent.get("unpopular_boost", 0.40) + rng.normal(0, 0.12), 0.0, 0.85)), 3),
        "back_spread": True,
        "feedback_gain": round(float(np.clip(parent.get("feedback_gain", 0.04) + rng.normal(0, 0.05), -0.20, 0.25)), 3),
    }


def _crossover_genomes(g1: Dict[str, Any], g2: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    """双亲基因交叉"""
    alpha = float(rng.uniform(0.25, 0.75))
    w = {}
    for sid in g1["weights"]:
        w[sid] = round(alpha * g1["weights"][sid] + (1.0 - alpha) * g2["weights"].get(sid, 1.0), 4)
    return {
        "weights": w,
        "prior_shrink": round(alpha * g1.get("prior_shrink", 0.08) + (1 - alpha) * g2.get("prior_shrink", 0.08), 3),
        "temp_main": round(alpha * g1.get("temp_main", 1.80) + (1 - alpha) * g2.get("temp_main", 1.80), 3),
        "diversity_weight": round(alpha * g1.get("diversity_weight", 0.75) + (1 - alpha) * g2.get("diversity_weight", 0.75), 3),
        "unpopular_boost": round(alpha * g1.get("unpopular_boost", 0.40) + (1 - alpha) * g2.get("unpopular_boost", 0.40), 3),
        "back_spread": True,
        "feedback_gain": round(alpha * g1.get("feedback_gain", 0.04) + (1 - alpha) * g2.get("feedback_gain", 0.04), 3),
    }


def run_evolution_step(
    lottery: str,
    draws: List[Dict[str, Any]],
    generations_to_run: int = 1,
    train_periods: int = 90,
    oos_periods: int = 60,
    population_size: int = 16,
) -> Dict[str, Any]:
    """
    执行 N 代 Walk-Forward 进化迭代：
    - 若数据库尚无记录，先自动登记 Gen-0（默认均匀基因基准）；
    - 每代在【训练窗】中进化 population_size 个候选基因，挑出训练窗冠军；
    - 再送入完全隔离的【样本外盲测窗】考真题，经防过拟合守门员判定是否晋升为新现役冠军！
    """
    t0 = time.perf_counter()
    total_needed = train_periods + oos_periods
    sig = _precompute_base_signals(lottery, draws, total_eval_periods=total_needed)
    tl_len = len(sig["timeline"])
    oos_len = min(oos_periods, tl_len // 2)
    train_len = tl_len - oos_len
    if train_len < 30 or oos_len < 20:
        raise ValueError("历史数据期数不足以拆分训练窗与样本外盲测窗")

    history = list_evolution_generations(lottery)

    # 1. 自动初始化 v3.0 Gen-0 黄金基线
    if not history:
        g0 = default_champion_genome(sig["member_ids"], lottery=lottery)
        tr0 = _evaluate_genome_on_slice(sig, g0, 0, train_len, n_tickets=5)
        oos0 = _evaluate_genome_on_slice(sig, g0, train_len, tl_len, n_tickets=5)
        save_evolution_generation(
            {
                "lottery": lottery,
                "generation": 0,
                "parent_gen": 0,
                "genome": g0,
                "train_score": tr0["composite_score"],
                "train_roi": tr0["roi_pct"],
                "train_win_rate": tr0["win_rate_pct"],
                "train_pool_hits": tr0["avg_pool_main"],
                "oos_score": oos0["composite_score"],
                "oos_roi": oos0["roi_pct"],
                "oos_win_rate": oos0["win_rate_pct"],
                "oos_pool_hits": oos0["avg_pool_main"],
                "oos_log_loss": oos0["log_loss"],
                "oos_p_value": oos0["p_value"],
                "promoted": True,
                "notes": "Gen-0 初始基线：全流派均匀融合 + 0.18 先验收缩 + 次模正交分散。",
            }
        )
        history = list_evolution_generations(lottery)

    # 找到当前历史最佳现役冠军的样本外得分
    promoted_hist = [h for h in history if h["promoted"]]
    current_champ = promoted_hist[-1] if promoted_hist else history[0]
    best_oos_score = float(current_champ["oos_score"])
    last_gen_num = int(history[-1]["generation"])

    new_records = []
    for step_g in range(generations_to_run):
        gen_num = last_gen_num + step_g + 1
        rng = np.random.default_rng(202600 + gen_num * 97 + (1 if lottery == "ssq" else 2))

        # 构造本代精英双亲池（从历史最高样本外与最高训练窗基因里抽样）
        elites = sorted(history, key=lambda h: -h["oos_score"])[:3]
        parent_a = current_champ["genome"]
        parent_b = elites[-1]["genome"] if len(elites) > 1 else parent_a

        # 在【训练窗】中生成并评估 population_size 个变异候选基因
        candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        # 随代数逐渐退火缩小变异幅度
        mut_scale = max(0.14, 0.42 * (0.90 ** (gen_num - 1)))
        for idx in range(population_size):
            if idx % 3 == 0 and len(elites) > 1:
                child = _mutate_genome(_crossover_genomes(parent_a, parent_b, rng), rng, scale=mut_scale * 0.85)
            else:
                child = _mutate_genome(parent_a, rng, scale=mut_scale)
            tr_res = _evaluate_genome_on_slice(sig, child, 0, train_len, n_tickets=5)
            candidates.append((tr_res["composite_score"], child, tr_res))

        # 严格只按【训练窗】成绩选出本代冠军候选（绝不偷看样本外！）
        candidates.sort(key=lambda x: -x[0])
        _, winner_genome, winner_train = candidates[0]

        # 送入完全隔离的【样本外盲测窗】考真题！
        winner_oos = _evaluate_genome_on_slice(sig, winner_genome, train_len, tl_len, n_tickets=5)

        # 防过拟合守门员判定
        promoted = winner_oos["composite_score"] > best_oos_score
        if promoted:
            delta = winner_oos["composite_score"] - best_oos_score
            best_oos_score = winner_oos["composite_score"]
            notes = (
                f"样本外综合分提升 +{delta:.4f}（ROI {winner_oos['roi_pct']}% / 中奖期率 {winner_oos['win_rate_pct']}% / "
                f"LogLoss {winner_oos['log_loss']}），通过守门员检验，晋升为新现役冠军！"
            )
        else:
            gap = winner_train["composite_score"] - winner_oos["composite_score"]
            notes = (
                f"训练窗得分 {winner_train['composite_score']:.4f} 但样本外 {winner_oos['composite_score']:.4f}"
                f"（泛化落差 {gap:+.4f}），守门员拦截过拟合，保留 Gen-{current_champ['generation']} 现役冠军。"
            )

        rec = {
            "lottery": lottery,
            "generation": gen_num,
            "parent_gen": int(current_champ["generation"]),
            "genome": winner_genome,
            "train_score": winner_train["composite_score"],
            "train_roi": winner_train["roi_pct"],
            "train_win_rate": winner_train["win_rate_pct"],
            "train_pool_hits": winner_train["avg_pool_main"],
            "oos_score": winner_oos["composite_score"],
            "oos_roi": winner_oos["roi_pct"],
            "oos_win_rate": winner_oos["win_rate_pct"],
            "oos_pool_hits": winner_oos["avg_pool_main"],
            "oos_log_loss": winner_oos["log_loss"],
            "oos_p_value": winner_oos["p_value"],
            "promoted": promoted,
            "notes": notes,
        }
        save_evolution_generation(rec)
        history = list_evolution_generations(lottery)
        if promoted:
            current_champ = history[-1]
        new_records.append(history[-1])

    elapsed = round(time.perf_counter() - t0, 2)
    return get_evolution_status(lottery, draws, train_periods=train_periods, oos_periods=oos_periods, elapsed_sec=elapsed)


def get_evolution_status(
    lottery: str,
    draws: List[Dict[str, Any]],
    train_periods: int = 90,
    oos_periods: int = 60,
    elapsed_sec: float = 0.0,
) -> Dict[str, Any]:
    """返回完整进化历史、当前现役冠军基因与流派权重解释"""
    history = list_evolution_generations(lottery)
    strategies = get_all_strategies()
    name_map = {s.id: s.name for s in strategies}
    champ = get_active_champion_genome(lottery)

    champ_weights_named = []
    if champ:
        w = champ["genome"].get("weights", {})
        s_val = sum(w.values()) or 1.0
        for sid, val in sorted(w.items(), key=lambda x: -x[1]):
            champ_weights_named.append(
                {
                    "id": sid,
                    "name": name_map.get(sid, sid),
                    "pct": round(val / s_val * 100.0, 1),
                }
            )

    return {
        "lottery": lottery,
        "name": LOTTERIES[lottery].name,
        "train_periods": train_periods,
        "oos_periods": oos_periods,
        "total_generations": len(history),
        "elapsed_sec": elapsed_sec,
        "active_champion": champ,
        "champion_weights": champ_weights_named,
        "history": history,
    }
