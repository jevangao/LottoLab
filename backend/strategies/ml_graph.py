"""v3.0 重构版 AI / 图 / 演化流派（整合 Dev 250 期诊断修复）：
1. CooccurrenceGraphStrategy: 提高阻尼 α=0.88 + 去自环过度重号垄断 + 校准
2. MLRollingStrategy: Z-score 标准化 + 闭式岭概率回归 (α=2000, span=180, 0警告且极速)
3. GeneticOptimizerStrategy: 修复 prob_score 尺度失衡 + 精英 Jaccard 去重防克隆坍缩 + 温和单球反推
"""
from typing import Any, Dict, List, Tuple

import numpy as np

from backend.postprocess import score_unpopular
from backend.stats_engine import compute_ac_value
from backend.strategies import (
    BaseStrategy,
    HistoryContext,
    build_prediction_from_probs,
    calibrate_probs,
    normalize_probs,
)
from backend.strategies.statistical import _current_omissions


class CooccurrenceGraphStrategy(BaseStrategy):
    id = "cooccurrence_graph"
    name = "共现图 PageRank"
    group = "AI与演化"
    tagline = "v3.0 PMI 拓扑图 Personalized PageRank (α=0.88 抑制重号垄断) + 保序校准"
    color = "#ec4899"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        mm = ctx.main_mat
        bm = ctx.back_mat
        n, m_dim = mm.shape

        co = mm.T @ mm
        np.fill_diagonal(co, 0.0)
        p_i = (mm.sum(axis=0) + 1.0) / (n + 2.0)
        p_ij = (co + 0.5) / (n + 2.0)
        pmi = np.maximum(0.0, np.log(p_ij / (np.outer(p_i, p_i) + 1e-9)))
        adj = co / max(1.0, co.max()) + 0.85 * pmi
        row_sum = adj.sum(axis=1, keepdims=True)
        trans = adj / np.where(row_sum > 0, row_sum, 1.0)

        # 混合种子（0.65 上期 + 0.35 均匀）与高阻尼 α=0.88，彻底解除上期重号 40% 垄断
        last_vec = mm[-1].astype(np.float64)
        last_vec = last_vec / max(1.0, last_vec.sum())
        seed_vec = 0.65 * last_vec + 0.35 * (1.0 / m_dim)
        r = np.full(m_dim, 1.0 / m_dim, dtype=np.float64)
        alpha = 0.88
        for _ in range(10):
            r = alpha * (r @ trans) + (1.0 - alpha) * seed_vec
        r_cal = calibrate_probs(r, temperature=2.2, shrink=0.55)

        cross = mm.T @ bm + 1.0
        cross_norm = cross / (mm.sum(axis=0)[:, None] + 2.0)
        score_b = calibrate_probs((mm[-1] @ cross_norm) / max(1.0, mm[-1].sum()), temperature=1.5, shrink=0.55)

        top4 = (np.argsort(-r_cal)[:4] + 1).tolist()
        return build_prediction_from_probs(
            ctx,
            r_cal,
            score_b,
            rationale=f"v3.0 {m_dim} 节点 PMI 共现图 Personalized PageRank (α=0.88 抑制重号偏置 + 校准)，强关联节点 {top4}。",
            n_tickets=n_tickets,
            rng_salt=707,
            use_orthogonal=True,
            diversity_weight=0.75,
            back_spread=True,
        )


def _extract_ball_features(mat: np.ndarray, t: int) -> np.ndarray:
    sub = mat[:t]
    n, m = sub.shape
    f5 = sub[-5:].mean(axis=0) if n >= 5 else sub.mean(axis=0)
    f15 = sub[-15:].mean(axis=0) if n >= 15 else sub.mean(axis=0)
    f35 = sub[-35:].mean(axis=0) if n >= 35 else sub.mean(axis=0)
    f100 = sub[-100:].mean(axis=0) if n >= 100 else sub.mean(axis=0)

    omit = _current_omissions(sub)
    avg_omit = np.maximum(1.0, (n - sub.sum(axis=0)) / (sub.sum(axis=0) + 1.0))
    omit_ratio = np.clip(omit / avg_omit, 0.0, 5.0) / 5.0

    last_hit = sub[-1]
    left_n = np.concatenate([[0.0], last_hit[:-1]])
    right_n = np.concatenate([last_hit[1:], [0.0]])
    neighbor_act = 0.5 * (left_n + right_n)
    momentum = f5 - f35

    return np.column_stack([f5, f15, f35, f100, omit_ratio, last_hit, neighbor_act, momentum])


class MLRollingStrategy(BaseStrategy):
    id = "ml_rolling"
    name = "机器学习滑窗派"
    group = "AI与演化"
    tagline = "v3.0 Z-score 标准化 + 180 期滚动闭式岭概率回归 (α=2000, 零弃用警告) + 正交分散"
    color = "#10b981"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        mm = ctx.main_mat
        bm = ctx.back_mat
        n = len(mm)
        if n < 45:
            return build_prediction_from_probs(
                ctx, np.ones(ctx.cfg.main_max), np.ones(ctx.cfg.back_max), "样本不足 45 期", n_tickets
            )

        cache_key = f"ml_ridge_v3_{ctx.lottery}"
        cached = ctx.cache.get(cache_key)
        if cached is None or (n - cached["fit_n"]) >= 12 or n < cached["fit_n"]:
            train_span = min(180, n - 25)
            start_t = n - train_span
            Xm_list, ym_list, Xb_list, yb_list = [], [], [], []
            for t in range(start_t, n):
                Xm_list.append(_extract_ball_features(mm, t))
                ym_list.append(mm[t])
                Xb_list.append(_extract_ball_features(bm, t))
                yb_list.append(bm[t])

            Xm = np.vstack(Xm_list)
            ym = np.concatenate(ym_list).astype(np.float64)
            xm_mu, xm_sd = Xm.mean(axis=0), np.maximum(Xm.std(axis=0), 1e-6)
            Xms = (Xm - xm_mu) / xm_sd
            ym_mu = float(ym.mean())
            wm = np.linalg.solve(Xms.T @ Xms + 2000.0 * np.eye(Xms.shape[1]), Xms.T @ (ym - ym_mu))

            Xb = np.vstack(Xb_list)
            yb = np.concatenate(yb_list).astype(np.float64)
            xb_mu, xb_sd = Xb.mean(axis=0), np.maximum(Xb.std(axis=0), 1e-6)
            Xbs = (Xb - xb_mu) / xb_sd
            yb_mu = float(yb.mean())
            wb = np.linalg.solve(Xbs.T @ Xbs + 2000.0 * np.eye(Xbs.shape[1]), Xbs.T @ (yb - yb_mu))

            cached = {
                "fit_n": n,
                "span": train_span,
                "xm_mu": xm_mu,
                "xm_sd": xm_sd,
                "ym_mu": ym_mu,
                "wm": wm,
                "xb_mu": xb_mu,
                "xb_sd": xb_sd,
                "yb_mu": yb_mu,
                "wb": wb,
            }
            ctx.cache[cache_key] = cached

        fm = (_extract_ball_features(mm, n) - cached["xm_mu"]) / cached["xm_sd"]
        fb = (_extract_ball_features(bm, n) - cached["xb_mu"]) / cached["xb_sd"]
        pm = calibrate_probs(np.clip(cached["ym_mu"] + fm @ cached["wm"], 1e-4, 1.0), temperature=1.0, shrink=0.65)
        pb = calibrate_probs(np.clip(cached["yb_mu"] + fb @ cached["wb"], 1e-4, 1.0), temperature=1.0, shrink=0.65)

        top4 = (np.argsort(-pm)[:4] + 1).tolist()
        return build_prediction_from_probs(
            ctx,
            pm,
            pb,
            rationale=f"v3.0 标准化 8 维时序特征 + 近 {cached['span']} 期滚动闭式岭回归 (α=2000, 校准收缩 0.65)，前 4 为 {top4}。",
            n_tickets=n_tickets,
            rng_salt=808,
            use_orthogonal=True,
            diversity_weight=0.75,
            back_spread=True,
        )


class GeneticOptimizerStrategy(BaseStrategy):
    id = "genetic_optimizer"
    name = "多目标遗传算法"
    group = "AI与演化"
    tagline = "v3.0 修复尺度失衡 + 精英 Jaccard 去重防坍缩 + 形态/防撞帕累托进化 + 正交分散"
    color = "#14b8a6"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        cfg = ctx.cfg
        rng = np.random.default_rng(ctx.seed + 909)
        n = len(ctx.main_mat)

        w_m = ctx.main_mat[-60:] if n > 60 else ctx.main_mat
        w_b = ctx.back_mat[-60:] if n > 60 else ctx.back_mat
        p_m = normalize_probs(w_m.sum(axis=0) + 4.0)
        p_b = normalize_probs(w_b.sum(axis=0) + 2.5)

        hist_sums = np.array([sum(d["main"]) for d in ctx.draws[-100:]], dtype=float)
        mu_sum = float(hist_sums.mean()) if len(hist_sums) else sum(cfg.default_sum_range) / 2
        sd_sum = max(12.0, float(hist_sums.std())) if len(hist_sums) else 20.0
        latest_main = ctx.draws[-1]["main"] if ctx.draws else None

        def fitness(combo: List[int]) -> float:
            # 修复尺度失衡：均值归一到 [0, 1]，与其余多目标公平制衡
            prob_score = min(1.5, float(sum(p_m[x - 1] for x in combo)) * (cfg.main_max / cfg.main_count)) / 1.5
            sum_fit = float(np.exp(-0.5 * ((sum(combo) - mu_sum) / sd_sum) ** 2))
            odd = sum(1 for x in combo if x % 2 == 1)
            odd_fit = 1.0 - abs(odd - cfg.main_count / 2) / cfg.main_count
            ac = compute_ac_value(combo)
            ac_fit = min(1.0, ac / (7.0 if cfg.main_count == 6 else 5.0))
            unpop = score_unpopular(ctx.lottery, combo, [], latest_main)["score"] / 100.0
            return 0.30 * prob_score + 0.22 * sum_fit + 0.14 * odd_fit + 0.12 * ac_fit + 0.22 * unpop

        pop_size = 36
        generations = 14
        pop: List[List[int]] = [
            sorted((rng.choice(cfg.main_max, size=cfg.main_count, replace=False, p=p_m) + 1).tolist())
            for _ in range(pop_size)
        ]

        for _ in range(generations):
            scored = sorted(((fitness(ind), ind) for ind in pop), key=lambda x: -x[0])
            # 精英池 Jaccard 多样性去重：任意两精英重合球 <= k - 2，彻底消除早熟克隆坍缩！
            elites: List[List[int]] = []
            for _, ind in scored:
                s_ind = set(ind)
                if all(len(s_ind & set(e)) <= cfg.main_count - 2 for e in elites):
                    elites.append(ind)
                if len(elites) >= 10:
                    break
            if len(elites) < 4:
                elites = [ind for _, ind in scored[:6]]

            new_pop = list(elites)
            while len(new_pop) < pop_size:
                pa = elites[int(rng.integers(0, len(elites)))]
                pb = elites[int(rng.integers(0, len(elites)))]
                union = list(set(pa) | set(pb))
                if len(union) >= cfg.main_count:
                    child = sorted(rng.choice(union, size=cfg.main_count, replace=False).tolist())
                else:
                    child = list(pa)
                if rng.random() < 0.35:
                    avail = [x for x in range(1, cfg.main_max + 1) if x not in child]
                    child[int(rng.integers(0, cfg.main_count))] = int(rng.choice(avail))
                    child.sort()
                new_pop.append(child)
            pop = new_pop

        final_scored = sorted(((fitness(ind), ind) for ind in pop), key=lambda x: -x[0])
        # 统计去重后全种群基因频次 + Laplace 平滑，避免概率集中到极少数球
        gene_counts = np.zeros(cfg.main_max, dtype=np.float64)
        seen_u = set()
        for fit_val, ind in final_scored:
            k = tuple(ind)
            if k in seen_u:
                continue
            seen_u.add(k)
            for x in ind:
                gene_counts[x - 1] += fit_val
        gene_prob = normalize_probs(gene_counts + 0.6 * (gene_counts.mean() + 1e-4))
        score_m = calibrate_probs(0.25 * gene_prob + 0.50 * p_m + 0.25 * (1.0 / cfg.main_max), temperature=1.2, shrink=0.55)
        score_b = calibrate_probs(p_b, temperature=1.4, shrink=0.55)

        best_fit = final_scored[0][0]
        return build_prediction_from_probs(
            ctx,
            score_m,
            score_b,
            rationale=f"v3.0 Jaccard 去重多目标遗传进化（均衡和值 {mu_sum:.1f}+防撞+AC，最优适应度 {best_fit:.3f}）+ 温和概率反推与次模分散。",
            n_tickets=n_tickets,
            rng_salt=909,
            use_orthogonal=True,
            diversity_weight=0.75,
            back_spread=True,
            unpopular_boost=0.35,
        )
