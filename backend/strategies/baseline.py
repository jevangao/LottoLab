"""对照组选手：纯均匀随机（照妖镜） & 蒙特卡洛频率抽样"""
from typing import Any, Dict

import numpy as np

from backend.strategies import BaseStrategy, HistoryContext, build_prediction_from_probs, normalize_probs


class PureRandomStrategy(BaseStrategy):
    id = "pure_random"
    name = "纯随机机选"
    group = "对照组"
    tagline = "完全均匀分布抽样，用来检验其他流派是否真的能跑赢随机"
    color = "#94a3b8"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        cfg = ctx.cfg
        rng = np.random.default_rng(ctx.seed + 101)
        mp = rng.uniform(0.1, 1.0, size=cfg.main_max)
        bp = rng.uniform(0.1, 1.0, size=cfg.back_max)

        # 生成严格均匀独立的 n_tickets 注
        custom = []
        seen = set()
        while len(custom) < n_tickets:
            m = sorted((rng.choice(cfg.main_max, size=cfg.main_count, replace=False) + 1).tolist())
            b = sorted((rng.choice(cfg.back_max, size=cfg.back_count, replace=False) + 1).tolist())
            key = (tuple(m), tuple(b))
            if key not in seen:
                seen.add(key)
                custom.append((m, b))

        return build_prediction_from_probs(
            ctx,
            mp,
            bp,
            rationale="基准对照组：所有号码等概率独立抽样，无任何历史偏置。",
            n_tickets=n_tickets,
            custom_tickets=custom,
            rng_salt=101,
        )


class MonteCarloStrategy(BaseStrategy):
    id = "monte_carlo"
    name = "蒙特卡洛抽样"
    group = "对照组"
    tagline = "基于历史频率分布进行 600 次带随机扰动的蒙特卡洛模拟统计"
    color = "#64748b"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        cfg = ctx.cfg
        rng = np.random.default_rng(ctx.seed + 202)
        window = ctx.main_mat[-120:] if len(ctx.main_mat) > 120 else ctx.main_mat
        b_window = ctx.back_mat[-120:] if len(ctx.back_mat) > 120 else ctx.back_mat

        base_m = normalize_probs(window.sum(axis=0) + 2.0)
        base_b = normalize_probs(b_window.sum(axis=0) + 1.5)

        # 向量化 600 次蒙特卡洛模拟（Dirichlet 扰动后按 Gumbel-top-k 快速抽样）
        sims = 600
        alpha_m = np.maximum(0.5, base_m * 100.0)
        alpha_b = np.maximum(0.5, base_b * 40.0)
        sim_m = rng.dirichlet(alpha_m, size=sims)
        sim_b = rng.dirichlet(alpha_b, size=sims)

        top_m_idx = np.argpartition(-sim_m, cfg.main_count - 1, axis=1)[:, : cfg.main_count]
        top_b_idx = np.argpartition(-sim_b, cfg.back_count - 1, axis=1)[:, : cfg.back_count]

        counts_m = np.bincount(top_m_idx.ravel(), minlength=cfg.main_max).astype(np.float64)
        counts_b = np.bincount(top_b_idx.ravel(), minlength=cfg.back_max).astype(np.float64)
        from backend.strategies import calibrate_probs
        cal_m = calibrate_probs(counts_m + 3.0, temperature=2.2, shrink=0.55)
        cal_b = calibrate_probs(counts_b + 3.0, temperature=2.5, shrink=0.60)

        top3 = (np.argsort(-cal_m)[:3] + 1).tolist()
        return build_prediction_from_probs(
            ctx,
            cal_m,
            cal_b,
            rationale=f"v3.0 近 {len(window)} 期 600 次 Dirichlet-蒙特卡洛模拟 + 保序校准，高频落点前 3 为 {top3}。",
            n_tickets=n_tickets,
            rng_salt=202,
        )
