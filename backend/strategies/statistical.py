"""传统统计流派：冷热温均衡、遗漏均值回归、修正贝叶斯(Beta-Binomial)、一/二阶马尔可夫转移链"""
from typing import Any, Dict

import numpy as np

from backend.strategies import BaseStrategy, HistoryContext, build_prediction_from_probs, normalize_probs


def _current_omissions(mat: np.ndarray) -> np.ndarray:
    """向量化计算每个球当前的遗漏期数"""
    n, m = mat.shape
    if n == 0:
        return np.zeros(m, dtype=np.float64)
    rev = mat[::-1]
    has_hit = rev.any(axis=0)
    first_hit = np.argmax(rev > 0, axis=0)
    return np.where(has_hit, first_hit, n).astype(np.float64)


class HotWarmColdStrategy(BaseStrategy):
    id = "hot_warm_cold"
    name = "冷热温均衡派"
    group = "传统统计"
    tagline = "按近 30 期频率切分热/温/冷三层，抑制单一热度扎堆（类彩霸冷热均衡）"
    color = "#f59e0b"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        cfg = ctx.cfg
        w_m = ctx.main_mat[-30:] if len(ctx.main_mat) >= 30 else ctx.main_mat
        w_b = ctx.back_mat[-30:] if len(ctx.back_mat) >= 30 else ctx.back_mat

        freq_m = w_m.sum(axis=0)
        freq_b = w_b.sum(axis=0)
        exp_m = len(w_m) * cfg.main_count / cfg.main_max
        exp_b = len(w_b) * cfg.back_count / cfg.back_max

        # 给热/温/冷各段挑出段内代表，构成三层均衡打分
        order_m = np.argsort(-freq_m)
        third = cfg.main_max // 3
        hot_idx = order_m[:third]
        warm_idx = order_m[third : 2 * third]
        cold_idx = order_m[2 * third :]

        # 段内偏好：热段取稳热、温段取贴近期望、冷段取适度回补
        score_m = np.zeros(cfg.main_max, dtype=np.float64)
        score_m[hot_idx] = 1.15 + 0.35 * (freq_m[hot_idx] / max(1.0, freq_m.max()))
        score_m[warm_idx] = 1.25 - 0.15 * np.abs(freq_m[warm_idx] - exp_m) / max(1.0, exp_m)
        score_m[cold_idx] = 1.05 + 0.25 * (1.0 - freq_m[cold_idx] / max(1.0, exp_m))

        score_b = 1.0 + 0.35 * np.exp(-np.abs(freq_b - exp_b) / max(1.0, exp_b)) + 0.2 * (freq_b / max(1.0, freq_b.max()))

        # 构造结构化 2:2:2 (或 2:2:1) 均衡首注
        rng = np.random.default_rng(ctx.seed + 303)
        custom = []
        seen = set()
        split = (2, 2, 2) if cfg.main_count == 6 else (2, 2, 1)
        bp = normalize_probs(score_b)
        b_order = (np.argsort(-bp) + 1).tolist()

        for i in range(n_tickets):
            for _ in range(30):
                if i == 0:
                    hm = (hot_idx[: split[0]] + 1).tolist()
                    wm = (warm_idx[: split[1]] + 1).tolist()
                    cm = (cold_idx[: split[2]] + 1).tolist()
                    tb = sorted(b_order[: cfg.back_count])
                else:
                    hm = (rng.choice(hot_idx, size=split[0], replace=False) + 1).tolist()
                    wm = (rng.choice(warm_idx, size=split[1], replace=False) + 1).tolist()
                    cm = (rng.choice(cold_idx, size=split[2], replace=False) + 1).tolist()
                    tb = sorted((rng.choice(cfg.back_max, size=cfg.back_count, replace=False, p=bp) + 1).tolist())
                tm = sorted(hm + wm + cm)
                key = (tuple(tm), tuple(tb))
                if key not in seen:
                    seen.add(key)
                    custom.append((tm, tb))
                    break

        return build_prediction_from_probs(
            ctx,
            score_m,
            score_b,
            rationale=f"近 {len(w_m)} 期热/温/冷三层按 {split[0]}:{split[1]}:{split[2]} 均衡配比，兼顾热号惯性与冷号回补。",
            n_tickets=n_tickets,
            custom_tickets=custom,
            rng_salt=303,
        )


class OmissionReversionStrategy(BaseStrategy):
    id = "omission_reversion"
    name = "遗漏均值回归派"
    group = "传统统计"
    tagline = "计算「当前遗漏 / 历史平均遗漏」欲出比，专盯超期未出的深冷号"
    color = "#06b6d4"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        n = len(ctx.main_mat)
        cur_m = _current_omissions(ctx.main_mat)
        cur_b = _current_omissions(ctx.back_mat)

        freq_m = ctx.main_mat.sum(axis=0) + 1.0
        freq_b = ctx.back_mat.sum(axis=0) + 1.0
        avg_m = np.maximum(1.0, (n - freq_m) / freq_m)
        avg_b = np.maximum(1.0, (n - freq_b) / freq_b)

        ratio_m = cur_m / avg_m
        ratio_b = cur_b / avg_b

        # Sigmoid 平滑，防止极端单球独大
        score_m = 0.5 + 1.5 / (1.0 + np.exp(-(ratio_m - 1.0)))
        score_b = 0.5 + 1.5 / (1.0 + np.exp(-(ratio_b - 1.0)))

        top_cold = (np.argsort(-ratio_m)[:4] + 1).tolist()
        return build_prediction_from_probs(
            ctx,
            score_m,
            score_b,
            rationale=f"追踪超期遗漏回归压力，当前欲出比最高的前 4 主区冷号为 {top_cold}。",
            n_tickets=n_tickets,
            rng_salt=404,
        )


class BayesianBetaStrategy(BaseStrategy):
    id = "bayesian_beta"
    name = "修正贝叶斯派"
    group = "传统统计"
    tagline = "参考 KittenCN：Beta-Binomial 共轭先验 + 指数时间衰减后验更新"
    color = "#3b82f6"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        cfg = ctx.cfg
        n = len(ctx.main_mat)
        # 指数时间衰减权重（近期权重更高，半衰期约 45 期）
        decay = np.exp(-np.arange(n - 1, -1, -1, dtype=np.float64) / 65.0)
        eff_n = decay.sum()

        p0_m = cfg.main_count / cfg.main_max
        p0_b = cfg.back_count / cfg.back_max
        prior_strength = 18.0

        alpha_m = prior_strength * p0_m + (decay[:, None] * ctx.main_mat).sum(axis=0)
        beta_m = prior_strength * (1.0 - p0_m) + (eff_n - (decay[:, None] * ctx.main_mat).sum(axis=0))
        post_mean_m = alpha_m / (alpha_m + beta_m)
        post_std_m = np.sqrt(alpha_m * beta_m / (((alpha_m + beta_m) ** 2) * (alpha_m + beta_m + 1.0)))
        # 加入轻微 UCB 探索项，避免完全锁死旧热号
        score_m = post_mean_m + 0.6 * post_std_m

        alpha_b = 12.0 * p0_b + (decay[:, None] * ctx.back_mat).sum(axis=0)
        beta_b = 12.0 * (1.0 - p0_b) + (eff_n - (decay[:, None] * ctx.back_mat).sum(axis=0))
        post_mean_b = alpha_b / (alpha_b + beta_b)
        post_std_b = np.sqrt(alpha_b * beta_b / (((alpha_b + beta_b) ** 2) * (alpha_b + beta_b + 1.0)))
        score_b = post_mean_b + 0.6 * post_std_b

        top4 = (np.argsort(-score_m)[:4] + 1).tolist()
        return build_prediction_from_probs(
            ctx,
            score_m,
            score_b,
            rationale=f"Beta-Binomial 指数衰减后验估计（等效窗口 {eff_n:.0f} 期）+ UCB 置信上界，Top 候选 {top4}。",
            n_tickets=n_tickets,
            rng_salt=505,
        )


class MarkovChainStrategy(BaseStrategy):
    id = "markov_chain"
    name = "马尔可夫转移链"
    group = "传统统计"
    tagline = "一阶 + 二阶状态转移概率矩阵，捕捉上期号码到下期号码的条件跳转"
    color = "#8b5cf6"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        mm = ctx.main_mat
        bm = ctx.back_mat
        n = len(mm)
        if n < 5:
            return build_prediction_from_probs(
                ctx, np.ones(ctx.cfg.main_max), np.ones(ctx.cfg.back_max), "历史不足，退化为均匀分布", n_tickets
            )

        # 一阶转移矩阵 T1[i, j] = P(ball j at t | ball i at t-1) (带 Laplace 平滑)
        prev1_m = mm[:-1]
        next1_m = mm[1:]
        co1_m = prev1_m.T @ next1_m + 0.5
        denom1_m = prev1_m.sum(axis=0)[:, None] + 1.0
        trans1_m = co1_m / denom1_m

        # 二阶转移矩阵 T2[i, j] = P(ball j at t | ball i at t-2)
        prev2_m = mm[:-2]
        next2_m = mm[2:]
        co2_m = prev2_m.T @ next2_m + 0.5
        denom2_m = prev2_m.sum(axis=0)[:, None] + 1.0
        trans2_m = co2_m / denom2_m

        last1_m = mm[-1]
        last2_m = mm[-2]
        score_m = 0.7 * (last1_m @ trans1_m) / max(1.0, last1_m.sum()) + 0.3 * (last2_m @ trans2_m) / max(1.0, last2_m.sum())

        # 后区一阶 + 二阶
        co1_b = bm[:-1].T @ bm[1:] + 0.4
        trans1_b = co1_b / (bm[:-1].sum(axis=0)[:, None] + 1.0)
        co2_b = bm[:-2].T @ bm[2:] + 0.4
        trans2_b = co2_b / (bm[:-2].sum(axis=0)[:, None] + 1.0)
        score_b = 0.72 * (bm[-1] @ trans1_b) / max(1.0, bm[-1].sum()) + 0.28 * (bm[-2] @ trans2_b) / max(1.0, bm[-2].sum())

        top4 = (np.argsort(-score_m)[:4] + 1).tolist()
        return build_prediction_from_probs(
            ctx,
            score_m,
            score_b,
            rationale=f"基于最近两期开奖号触发 1-2 阶条件转移矩阵，转移强度最高的主区目标为 {top4}。",
            n_tickets=n_tickets,
            rng_salt=606,
        )
