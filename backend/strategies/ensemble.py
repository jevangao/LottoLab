"""v3.0 集成裁判与多代自进化冠军流派（整合 Dev 250 期三路专家最优权重与次模防撞策略）：
1. AdaptiveEnsembleStrategy: 85% 去冗余科学锚定权重 + 15% 在线 Hedge 动态微调 + 次模正交分散
2. EvolvedChampionStrategy: 黄金去冗余初始基因 + Walk-Forward 多代进化 + 护后区博弈论防撞优化
"""
from typing import Any, Dict, List, Optional

import numpy as np

from backend.database import get_active_champion_genome
from backend.strategies import (
    BaseStrategy,
    HistoryContext,
    build_prediction_from_probs,
    normalize_probs,
    select_sa_disjoint_portfolio,
)

# Dev 250 期严格零泄露求解出的双彩种 16 非随机流派推荐黄金配比 (0.70 相关性去冗余护栏 + 0.30 L2正则凸优化)
OPTIMAL_WEIGHTS_V3: Dict[str, Dict[str, float]] = {
    "ssq": {
        "seq_positional_nn": 0.1146,
        "bigdata_gbdt": 0.0922,
        "cyber_mystic": 0.0796,
        "quantum_walk": 0.0766,
        "meihua_yishu": 0.0763,
        "cooccurrence_graph": 0.0714,
        "ml_rolling": 0.0694,
        "markov_chain": 0.0636,
        "hot_warm_cold": 0.0597,
        "rule_miner_mi": 0.0592,
        "bvar_poisson": 0.0530,
        "omission_reversion": 0.0496,
        "copula_dirichlet": 0.0446,
        "genetic_optimizer": 0.0430,
        "bayesian_beta": 0.0281,
        "monte_carlo": 0.0191,
    },
    "dlt": {
        "ml_rolling": 0.1429,
        "meihua_yishu": 0.0933,
        "bigdata_gbdt": 0.0872,
        "cyber_mystic": 0.0779,
        "seq_positional_nn": 0.0775,
        "omission_reversion": 0.0641,
        "quantum_walk": 0.0624,
        "markov_chain": 0.0580,
        "cooccurrence_graph": 0.0549,
        "hot_warm_cold": 0.0499,
        "rule_miner_mi": 0.0471,
        "bvar_poisson": 0.0467,
        "copula_dirichlet": 0.0417,
        "monte_carlo": 0.0340,
        "bayesian_beta": 0.0337,
        "genetic_optimizer": 0.0287,
    },
}

OPTIMAL_PORTFOLIO_V3: Dict[str, Dict[str, Any]] = {
    "ssq": {
        "diversity_weight": 0.75,
        "unpopular_boost": 0.60,
        "temp_main": 1.80,
        "prior_shrink": 0.08,
        "feedback_gain": 0.04,
        "back_spread": True,
    },
    "dlt": {
        "diversity_weight": 0.90,
        "unpopular_boost": 0.30,
        "temp_main": 1.80,
        "prior_shrink": 0.08,
        "feedback_gain": 0.04,
        "back_spread": True,
    },
}


def default_champion_genome(member_ids: List[str], lottery: str = "ssq") -> Dict[str, Any]:
    """v3.0 黄金去冗余初始化基因（直接从科学求解的 16 派去冗余配比与最优正交防撞参数起步）"""
    opt_w = OPTIMAL_WEIGHTS_V3.get(lottery, {})
    opt_p = OPTIMAL_PORTFOLIO_V3.get(lottery, OPTIMAL_PORTFOLIO_V3["ssq"])
    # 转为均值约 1.0 的相对权重，便于进化引擎变异阅读
    raw = {sid: float(opt_w.get(sid, 1.0 / max(1, len(member_ids)))) for sid in member_ids}
    mean_v = float(np.mean(list(raw.values()))) or 1.0
    w = {sid: round(v / mean_v, 4) for sid, v in raw.items()}
    return {
        "weights": w,
        "prior_shrink": opt_p["prior_shrink"],
        "temp_main": opt_p["temp_main"],
        "diversity_weight": opt_p["diversity_weight"],
        "unpopular_boost": opt_p["unpopular_boost"],
        "back_spread": opt_p["back_spread"],
        "feedback_gain": opt_p["feedback_gain"],
    }


def blend_with_genome(
    ctx: HistoryContext,
    member_outputs: Dict[str, Dict[str, Any]],
    genome: Dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """根据基因染色体融合各基础选手概率，叠加轻度残差纠偏与正则收缩"""
    cfg = ctx.cfg
    weights_cfg: Dict[str, float] = genome.get("weights", {})
    ids = [sid for sid in weights_cfg.keys() if sid in member_outputs]
    if not ids:
        ids = list(member_outputs.keys())

    raw_w = np.array([max(0.0, float(weights_cfg.get(sid, 1.0))) for sid in ids], dtype=np.float64)
    if raw_w.sum() <= 1e-9:
        raw_w = np.ones(len(ids), dtype=np.float64)
    norm_w = raw_w / raw_w.sum()

    agg_m = np.zeros(cfg.main_max, dtype=np.float64)
    agg_b = np.zeros(cfg.back_max, dtype=np.float64)
    weight_pct: Dict[str, float] = {}
    for sid, w in zip(ids, norm_w):
        out = member_outputs[sid]
        agg_m += w * np.asarray(out["main_probs"], dtype=np.float64)
        agg_b += w * np.asarray(out["back_probs"], dtype=np.float64)
        weight_pct[sid] = round(float(w) * 100.0, 1)

    fb_gain = float(genome.get("feedback_gain", 0.0))
    if abs(fb_gain) > 1e-4 and len(ctx.main_mat) >= 12:
        recent10 = ctx.main_mat[-10:].mean(axis=0)
        long60 = ctx.main_mat[-60:].mean(axis=0) if len(ctx.main_mat) >= 60 else ctx.main_mat.mean(axis=0)
        agg_m = np.clip(agg_m + fb_gain * (long60 - recent10) * 0.15, 1e-5, None)

        r10_b = ctx.back_mat[-10:].mean(axis=0)
        l60_b = ctx.back_mat[-60:].mean(axis=0) if len(ctx.back_mat) >= 60 else ctx.back_mat.mean(axis=0)
        agg_b = np.clip(agg_b + fb_gain * (l60_b - r10_b) * 0.15, 1e-5, None)

    shrink = float(np.clip(genome.get("prior_shrink", 0.08), 0.0, 0.75))
    unif_m = np.full(cfg.main_max, 1.0 / cfg.main_max, dtype=np.float64)
    unif_b = np.full(cfg.back_max, 1.0 / cfg.back_max, dtype=np.float64)
    agg_m = (1.0 - shrink) * normalize_probs(agg_m) + shrink * unif_m
    agg_b = (1.0 - shrink) * normalize_probs(agg_b) + shrink * unif_b

    return normalize_probs(agg_m), normalize_probs(agg_b), weight_pct


class AdaptiveEnsembleStrategy(BaseStrategy):
    id = "adaptive_ensemble"
    name = "Hedge 在线学习裁判"
    group = "集成裁判"
    tagline = "v3.0 85% 去冗余黄金先验锚定 + 15% Hedge 在线指数权重弹性微调 + 次模正交分散"
    color = "#eab308"

    def __init__(self, base_strategies: List[BaseStrategy]):
        self.members = [s for s in base_strategies if s.id != "pure_random"]

    def predict(
        self,
        ctx: HistoryContext,
        n_tickets: int = 5,
        member_outputs: Optional[Dict[str, Dict[str, Any]]] = None,
        hedge_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        outputs = member_outputs or {}
        if not outputs:
            for s in self.members:
                outputs[s.id] = s.predict(ctx, n_tickets=n_tickets)

        ids = [s.id for s in self.members if s.id in outputs]
        anchor_cfg = OPTIMAL_WEIGHTS_V3.get(ctx.lottery, {})
        anchor = np.array([float(anchor_cfg.get(sid, 1.0 / max(1, len(ids)))) for sid in ids], dtype=np.float64)
        anchor = anchor / anchor.sum()

        if hedge_weights:
            hw = np.array([max(1e-4, float(hedge_weights.get(sid, 1.0))) for sid in ids], dtype=np.float64)
            hw = hw / hw.sum()
            weights = 0.85 * anchor + 0.15 * hw
            weights /= weights.sum()
        else:
            weights = anchor

        agg_m = np.zeros(ctx.cfg.main_max, dtype=np.float64)
        agg_b = np.zeros(ctx.cfg.back_max, dtype=np.float64)
        weight_map: Dict[str, float] = {}
        for sid, w in zip(ids, weights):
            agg_m += w * np.asarray(outputs[sid]["main_probs"], dtype=np.float64)
            agg_b += w * np.asarray(outputs[sid]["back_probs"], dtype=np.float64)
            weight_map[sid] = round(float(w) * 100.0, 1)

        name_map = {s.id: s.name for s in self.members}
        top3 = sorted(weight_map.items(), key=lambda x: -x[1])[:3]
        top_desc = "、".join(f"{name_map.get(k, k)}({v}%)" for k, v in top3)
        opt_p = OPTIMAL_PORTFOLIO_V3.get(ctx.lottery, OPTIMAL_PORTFOLIO_V3["ssq"])

        return build_prediction_from_probs(
            ctx,
            normalize_probs(agg_m),
            normalize_probs(agg_b),
            rationale=f"v3.0 混合在线裁判（85%去冗余先验 + 15% Hedge 动态微调，Top3：{top_desc}）+ 次模正交分散。",
            n_tickets=n_tickets,
            extra={"weights": weight_map},
            rng_salt=1111,
            use_orthogonal=True,
            diversity_weight=opt_p["diversity_weight"],
            back_spread=True,
            temperature=opt_p["temp_main"],
        )


class EvolvedChampionStrategy(BaseStrategy):
    id = "evolved_champion"
    name = "v3.0 终极融合进化体"
    group = "集成裁判"
    tagline = "v3.0 去冗余最优16派配比 + 多代Walk-Forward进化 + 护后区次模正交防撞联合优化"
    color = "#f43f5e"

    def __init__(self, base_strategies: List[BaseStrategy]):
        self.members = [s for s in base_strategies if s.id != "pure_random"]
        self.member_ids = [s.id for s in self.members]

    def predict(
        self,
        ctx: HistoryContext,
        n_tickets: int = 5,
        member_outputs: Optional[Dict[str, Dict[str, Any]]] = None,
        genome_override: Optional[Dict[str, Any]] = None,
        generation_label: Optional[int] = None,
    ) -> Dict[str, Any]:
        outputs = member_outputs or {}
        if not outputs:
            for s in self.members:
                outputs[s.id] = s.predict(ctx, n_tickets=n_tickets)

        opt_p = OPTIMAL_PORTFOLIO_V3.get(ctx.lottery, OPTIMAL_PORTFOLIO_V3["ssq"])
        gen_num = 0
        if genome_override is not None:
            genome = genome_override
            gen_num = generation_label if generation_label is not None else 0
        else:
            saved = get_active_champion_genome(ctx.lottery)
            # 只有当已保存的基因包含全部新流派（v3.0 16派）时才加载，否则自动用 v3.0 黄金基因
            if saved and len(saved["genome"].get("weights", {})) >= len(self.member_ids):
                genome = saved["genome"]
                gen_num = saved["generation"]
            else:
                genome = default_champion_genome(self.member_ids, ctx.lottery)
                gen_num = 0

        mp, bp, weight_pct = blend_with_genome(ctx, outputs, genome)
        name_map = {s.id: s.name for s in self.members}
        top3 = sorted(weight_pct.items(), key=lambda x: -x[1])[:3]
        top_desc = "、".join(f"{name_map.get(k, k)}({v}%)" for k, v in top3)

        unpop_b = float(genome.get("unpopular_boost", opt_p["unpopular_boost"]))
        # v4.1 升级：当 5 注以内的标准预算启用 SA 2-opt 严格零重叠互斥优化器
        custom_tks = None
        if n_tickets <= max(1, ctx.cfg.main_max // ctx.cfg.main_count) and unpop_b > 0:
            rng_sa = np.random.default_rng(ctx.seed + 1515)
            custom_tks = select_sa_disjoint_portfolio(
                ctx.cfg, mp, bp, n_tickets=n_tickets, rng=rng_sa, steps=180,
                unpopular_boost=unpop_b, latest_main=ctx.draws[-1]["main"] if ctx.draws else None,
            )
        rationale = (
            f"v4.1 第 Gen-{gen_num} 代终极融合体：16 派去冗余最优权重 + SA 2-opt 严格零重叠互斥防撞"
            f"（核心主导：{top_desc}）。"
        )
        return build_prediction_from_probs(
            ctx,
            mp,
            bp,
            rationale=rationale,
            n_tickets=n_tickets,
            custom_tickets=custom_tks,
            extra={"generation": gen_num, "weights": weight_pct, "genome": genome},
            rng_salt=1515,
            use_orthogonal=True,
            diversity_weight=float(genome.get("diversity_weight", opt_p["diversity_weight"])),
            back_spread=bool(genome.get("back_spread", True)),
            temperature=float(genome.get("temp_main", opt_p["temp_main"])),
            unpopular_boost=unpop_b,
        )
