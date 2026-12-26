"""严格无未来函数滚动回测引擎 (Walk-Forward Backtest v2.0) + Hedge 在线学习 + 当期竞技场推理"""
import math
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List

import numpy as np
from scipy import stats as scipy_stats

from backend.config import LOTTERIES, evaluate_ticket
from backend.fetcher import predict_next_issue
from backend.strategies import build_context, get_all_strategies
from backend.strategies.ensemble import AdaptiveEnsembleStrategy, EvolvedChampionStrategy


def _precompute_matrices(lottery: str, draws: List[Dict[str, Any]]):
    cfg = LOTTERIES[lottery]
    n = len(draws)
    main_mat = np.zeros((n, cfg.main_max), dtype=np.float32)
    back_mat = np.zeros((n, cfg.back_max), dtype=np.float32)
    for i, d in enumerate(draws):
        for x in d["main"]:
            main_mat[i, x - 1] = 1.0
        for x in d["back"]:
            back_mat[i, x - 1] = 1.0
    return main_mat, back_mat


def _hypergeom_mean_var(N_pop: int, K_draw: int, n_pool: int):
    mean = n_pool * (K_draw / N_pop)
    var = n_pool * (K_draw / N_pop) * (1 - K_draw / N_pop) * ((N_pop - n_pool) / max(1, N_pop - 1))
    return mean, var


def _calc_draw_log_loss(cfg, pred: Dict[str, Any], y_m: np.ndarray, y_b: np.ndarray) -> float:
    mp = np.asarray(pred["main_probs"], dtype=np.float64)
    bp = np.asarray(pred["back_probs"], dtype=np.float64)
    pm = np.clip(mp * cfg.main_count, 1e-4, 1.0 - 1e-4)
    pb = np.clip(bp * cfg.back_count, 1e-4, 1.0 - 1e-4)
    ll_m = -float(np.mean(y_m * np.log(pm) + (1.0 - y_m) * np.log(1.0 - pm)))
    ll_b = -float(np.mean(y_b * np.log(pb) + (1.0 - y_b) * np.log(1.0 - pb)))
    return 0.7 * ll_m + 0.3 * ll_b


def run_walk_forward_backtest(
    lottery: str,
    draws: List[Dict[str, Any]],
    periods: int = 60,
    n_tickets: int = 5,
    seed_base: int = 2026,
) -> Dict[str, Any]:
    """
    严格无未来函数滚动回测 (v2.0)：
    - 支持 15 位流派（含 Copula×Dirichlet、关联规则×互信息、量子游走、Hedge 在线裁判、自进化冠军体）
    - 新增 Log-Loss 概率校准分与 Hedge 权重在线演化追踪
    """
    t0 = time.perf_counter()
    cfg = LOTTERIES[lottery]
    total = len(draws)
    min_warmup = 60
    if total <= min_warmup + 5:
        raise ValueError(f"历史数据不足（当前 {total} 期，至少需要 {min_warmup + 10} 期）")

    W = max(10, min(periods, total - min_warmup))
    start_idx = total - W
    main_mat, back_mat = _precompute_matrices(lottery, draws)

    strategies = get_all_strategies()
    base_strategies = [
        s for s in strategies if not isinstance(s, (AdaptiveEnsembleStrategy, EvolvedChampionStrategy))
    ]
    hedge_strategy = next((s for s in strategies if isinstance(s, AdaptiveEnsembleStrategy)), None)
    evolved_strategy = next((s for s in strategies if isinstance(s, EvolvedChampionStrategy)), None)

    shared_cache: Dict[str, Any] = {}
    # Hedge 指数权重在线学习状态（初始化全 1.0，仅用过去真实结果更新）
    hedge_weights: Dict[str, float] = {s.id: 1.0 for s in base_strategies if s.id != "pure_random"}
    hedge_eta = 0.25  # Hedge 学习率

    stats: Dict[str, Dict[str, Any]] = {}
    for s in strategies:
        stats[s.id] = {
            "meta": s.meta(),
            "total_cost": 0,
            "total_prize": 0,
            "winning_draws": 0,
            "best_prize_level": 99,
            "best_prize_name": "未中奖",
            "prize_counts": {},
            "sum_ticket_main_hits": 0,
            "sum_ticket_back_hits": 0,
            "sum_pool_main_hits": 0,
            "sum_pool_back_hits": 0,
            "sum_unpopular": 0.0,
            "sum_log_loss": 0.0,
            "equity_curve": [],
            "cum_profit": 0,
            "max_drawdown": 0,
            "peak_profit": 0,
            "recent_hits_log": [],
        }

    issues_axis: List[str] = []
    dates_axis: List[str] = []

    for step, t in enumerate(range(start_idx, total)):
        actual = draws[t]
        issues_axis.append(str(actual["issue"]))
        dates_axis.append(str(actual["draw_date"]))

        ctx = build_context(
            lottery=lottery,
            draws=draws[:t],
            target_issue=str(actual["issue"]),
            target_date=str(actual["draw_date"]),
            seed=seed_base + step * 37,
            main_mat=main_mat[:t],
            back_mat=back_mat[:t],
            cache=shared_cache,
        )

        # 1. 运行基础流派选手
        member_outputs: Dict[str, Dict[str, Any]] = {}
        for s in base_strategies:
            member_outputs[s.id] = s.predict(ctx, n_tickets=n_tickets)

        # 2. 运行 Hedge 在线学习裁判（严格只使用截止 t-1 期的权重）
        if hedge_strategy is not None:
            member_outputs[hedge_strategy.id] = hedge_strategy.predict(
                ctx,
                n_tickets=n_tickets,
                member_outputs=member_outputs,
                hedge_weights=hedge_weights,
            )

        # 3. 运行多代自进化冠军融合体
        if evolved_strategy is not None:
            member_outputs[evolved_strategy.id] = evolved_strategy.predict(
                ctx,
                n_tickets=n_tickets,
                member_outputs=member_outputs,
            )

        # 4. 逐一按第 t 期真实开奖结算 + 更新 Hedge 在线学习权重
        actual_main_set = set(actual["main"])
        actual_back_set = set(actual["back"])
        y_m = main_mat[t]
        y_b = back_mat[t]

        for s in strategies:
            pred = member_outputs[s.id]
            st = stats[s.id]
            draw_cost = len(pred["tickets"]) * cfg.ticket_cost
            draw_prize = 0
            best_m_hit = 0
            best_b_hit = 0
            draw_best_lvl = 99
            draw_best_name = ""

            for tk in pred["tickets"]:
                lvl, pname, prize = evaluate_ticket(
                    lottery, tk["main"], tk["back"], actual["main"], actual["back"]
                )
                draw_prize += prize
                mh = len(set(tk["main"]) & actual_main_set)
                bh = len(set(tk["back"]) & actual_back_set)
                best_m_hit = max(best_m_hit, mh)
                best_b_hit = max(best_b_hit, bh)
                st["sum_unpopular"] += tk.get("unpopular_score", 70)
                if lvl > 0:
                    st["prize_counts"][pname] = st["prize_counts"].get(pname, 0) + 1
                    if lvl < draw_best_lvl:
                        draw_best_lvl = lvl
                        draw_best_name = pname

            pool_m_hits = len(set(pred["pool_main"]) & actual_main_set)
            pool_b_hits = len(set(pred["pool_back"]) & actual_back_set)
            ll = _calc_draw_log_loss(cfg, pred, y_m, y_b)

            st["total_cost"] += draw_cost
            st["total_prize"] += draw_prize
            st["sum_log_loss"] += ll
            if draw_prize > 0:
                st["winning_draws"] += 1
                if draw_best_lvl < st["best_prize_level"]:
                    st["best_prize_level"] = draw_best_lvl
                    st["best_prize_name"] = draw_best_name

            st["sum_ticket_main_hits"] += best_m_hit
            st["sum_ticket_back_hits"] += best_b_hit
            st["sum_pool_main_hits"] += pool_m_hits
            st["sum_pool_back_hits"] += pool_b_hits

            st["cum_profit"] += draw_prize - draw_cost
            st["peak_profit"] = max(st["peak_profit"], st["cum_profit"])
            st["max_drawdown"] = max(st["max_drawdown"], st["peak_profit"] - st["cum_profit"])
            st["equity_curve"].append(st["cum_profit"])

            if step >= W - 10:
                st["recent_hits_log"].append(
                    {
                        "issue": actual["issue"],
                        "prize": draw_prize,
                        "best_prize": draw_best_name or "未中奖",
                        "pool_hits": f"{pool_m_hits}+{pool_b_hits}",
                    }
                )

            # Hedge 指数权重在线更新：奖励池命中、惩罚高 Log-Loss，同时做衰减防权重塌缩
            if s.id in hedge_weights:
                reward = 0.25 * (pool_m_hits + 0.8 * pool_b_hits) - 1.2 * ll
                hedge_weights[s.id] = 0.92 * hedge_weights[s.id] * math.exp(hedge_eta * reward) + 0.08

        # 归一化 Hedge 权重防止数值溢出
        hw_mean = float(np.mean(list(hedge_weights.values()))) or 1.0
        for k in hedge_weights:
            hedge_weights[k] /= hw_mean

    pool_size_m = cfg.tier_pools[0][1]
    pool_size_b = cfg.tier_pools[0][2]
    theo_m_mean, theo_m_var = _hypergeom_mean_var(cfg.main_max, cfg.main_count, pool_size_m)
    theo_b_mean, _ = _hypergeom_mean_var(cfg.back_max, cfg.back_count, pool_size_b)
    se_m = math.sqrt(theo_m_var / W)

    leaderboard = []
    for s in strategies:
        st = stats[s.id]
        avg_pool_m = st["sum_pool_main_hits"] / W
        avg_pool_b = st["sum_pool_back_hits"] / W
        z_score = (avg_pool_m - theo_m_mean) / max(1e-9, se_m)
        p_value = float(2.0 * (1.0 - scipy_stats.norm.cdf(abs(z_score))))
        roi_pct = (st["total_prize"] - st["total_cost"]) / max(1, st["total_cost"]) * 100.0

        leaderboard.append(
            {
                **st["meta"],
                "total_cost": st["total_cost"],
                "total_prize": st["total_prize"],
                "net_profit": st["total_prize"] - st["total_cost"],
                "roi_pct": round(roi_pct, 2),
                "winning_draws": st["winning_draws"],
                "win_rate_pct": round(st["winning_draws"] / W * 100.0, 1),
                "best_prize_name": st["best_prize_name"],
                "prize_counts": st["prize_counts"],
                "avg_ticket_best_main": round(st["sum_ticket_main_hits"] / W, 2),
                "avg_pool_main_hits": round(avg_pool_m, 3),
                "avg_pool_back_hits": round(avg_pool_b, 3),
                "avg_unpopular": round(st["sum_unpopular"] / max(1, W * n_tickets), 1),
                "avg_log_loss": round(st["sum_log_loss"] / W, 4),
                "z_score": round(float(z_score), 2),
                "p_value": round(p_value, 4),
                "significant": p_value < 0.05,
                "max_drawdown": st["max_drawdown"],
                "equity_curve": st["equity_curve"],
                "recent_hits_log": st["recent_hits_log"],
            }
        )

    leaderboard.sort(key=lambda x: (-x["roi_pct"], -x["win_rate_pct"], -x["avg_pool_main_hits"]))
    for rank, item in enumerate(leaderboard, 1):
        item["rank"] = rank

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "lottery": lottery,
        "name": cfg.name,
        "periods": W,
        "n_tickets": n_tickets,
        "date_range": f"{dates_axis[0]} ~ {dates_axis[-1]}",
        "issue_range": f"{issues_axis[0]} ~ {issues_axis[-1]}",
        "issues": issues_axis,
        "theoretical": {
            "pool_label": cfg.tier_pools[0][0],
            "expected_pool_main_hits": round(theo_m_mean, 3),
            "expected_pool_back_hits": round(theo_b_mean, 3),
        },
        "elapsed_sec": elapsed,
        "leaderboard": leaderboard,
    }


def _next_draw_date(latest_date_str: str) -> str:
    try:
        dt = datetime.strptime(latest_date_str[:10], "%Y-%m-%d") + timedelta(days=2)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def run_live_arena(lottery: str, draws: List[Dict[str, Any]], n_tickets: int = 5) -> Dict[str, Any]:
    """基于全部历史数据，让全部 15 位流派选手为【下一期】同台交卷"""
    cfg = LOTTERIES[lottery]
    if len(draws) < 30:
        raise ValueError("历史数据不足 30 期")

    latest = draws[-1]
    target_issue = predict_next_issue(lottery, latest["issue"])
    target_date = _next_draw_date(latest["draw_date"])
    main_mat, back_mat = _precompute_matrices(lottery, draws)

    strategies = get_all_strategies()
    base_strategies = [
        s for s in strategies if not isinstance(s, (AdaptiveEnsembleStrategy, EvolvedChampionStrategy))
    ]
    hedge_strategy = next((s for s in strategies if isinstance(s, AdaptiveEnsembleStrategy)), None)
    evolved_strategy = next((s for s in strategies if isinstance(s, EvolvedChampionStrategy)), None)

    # 用最近 15 期热身算出真实 Hedge 在线学习权重
    warm_n = min(15, len(draws) - 45)
    hedge_weights: Dict[str, float] = {s.id: 1.0 for s in base_strategies if s.id != "pure_random"}
    if warm_n >= 5:
        warm_cache: Dict[str, Any] = {}
        for offset in range(warm_n):
            t = len(draws) - warm_n + offset
            w_ctx = build_context(
                lottery=lottery,
                draws=draws[:t],
                target_issue=str(draws[t]["issue"]),
                target_date=str(draws[t]["draw_date"]),
                seed=7000 + offset * 17,
                main_mat=main_mat[:t],
                back_mat=back_mat[:t],
                cache=warm_cache,
            )
            act_m = set(draws[t]["main"])
            act_b = set(draws[t]["back"])
            y_m = main_mat[t]
            y_b = back_mat[t]
            for s in base_strategies:
                if s.id not in hedge_weights:
                    continue
                out = s.predict(w_ctx, n_tickets=1)
                pm_h = len(set(out["pool_main"]) & act_m)
                pb_h = len(set(out["pool_back"]) & act_b)
                ll = _calc_draw_log_loss(cfg, out, y_m, y_b)
                reward = 0.25 * (pm_h + 0.8 * pb_h) - 1.2 * ll
                hedge_weights[s.id] = 0.92 * hedge_weights[s.id] * math.exp(0.25 * reward) + 0.08
        hm = float(np.mean(list(hedge_weights.values()))) or 1.0
        for k in hedge_weights:
            hedge_weights[k] /= hm

    seed = int("".join(ch for ch in target_issue if ch.isdigit()) or "2026")
    ctx = build_context(
        lottery=lottery,
        draws=draws,
        target_issue=target_issue,
        target_date=target_date,
        seed=seed,
        main_mat=main_mat,
        back_mat=back_mat,
    )

    member_outputs: Dict[str, Dict[str, Any]] = {}
    for s in base_strategies:
        member_outputs[s.id] = s.predict(ctx, n_tickets=n_tickets)

    if hedge_strategy is not None:
        member_outputs[hedge_strategy.id] = hedge_strategy.predict(
            ctx,
            n_tickets=n_tickets,
            member_outputs=member_outputs,
            hedge_weights=hedge_weights,
        )

    if evolved_strategy is not None:
        member_outputs[evolved_strategy.id] = evolved_strategy.predict(
            ctx,
            n_tickets=n_tickets,
            member_outputs=member_outputs,
        )

    consensus_m = np.zeros(cfg.main_max, dtype=np.float64)
    consensus_b = np.zeros(cfg.back_max, dtype=np.float64)
    vote_cnt = 0
    for s in strategies:
        if s.id == "pure_random":
            continue
        consensus_m += np.asarray(member_outputs[s.id]["main_probs"])
        consensus_b += np.asarray(member_outputs[s.id]["back_probs"])
        vote_cnt += 1
    consensus_m /= max(1, vote_cnt)
    consensus_b /= max(1, vote_cnt)

    contestants = []
    for s in strategies:
        out = member_outputs[s.id]
        avg_unpop = round(float(np.mean([tk["unpopular_score"] for tk in out["tickets"]])), 1)
        contestants.append(
            {
                **s.meta(),
                "avg_unpopular": avg_unpop,
                **out,
            }
        )

    return {
        "lottery": lottery,
        "name": cfg.name,
        "latest_issue": latest["issue"],
        "latest_date": latest["draw_date"],
        "latest_main": latest["main"],
        "latest_back": latest["back"],
        "target_issue": target_issue,
        "target_date": target_date,
        "consensus": {
            "main_probs": [round(float(x), 5) for x in consensus_m],
            "back_probs": [round(float(x), 5) for x in consensus_b],
            "top_main": (np.argsort(-consensus_m)[:12] + 1).tolist(),
            "top_back": (np.argsort(-consensus_b)[:4] + 1).tolist(),
        },
        "contestants": contestants,
    }
