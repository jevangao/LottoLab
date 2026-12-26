"""多流派选手统一基类、上下文封装、统一保序校准、次模正交防撞多注组合器与注册表 (v3.0)"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import LOTTERIES, LotteryConfig
from backend.postprocess import score_unpopular


@dataclass
class HistoryContext:
    """向量化的历史开奖上下文，所有选手严格只能读取截止到 t-1 期的数据"""
    lottery: str
    cfg: LotteryConfig
    draws: List[Dict[str, Any]]
    main_mat: np.ndarray  # shape: (N, main_max), 0/1
    back_mat: np.ndarray  # shape: (N, back_max), 0/1
    target_issue: str
    target_date: str
    seed: int
    cache: Dict[str, Any] = field(default_factory=dict)


def build_context(
    lottery: str,
    draws: List[Dict[str, Any]],
    target_issue: str,
    target_date: str,
    seed: int = 2026,
    main_mat: Optional[np.ndarray] = None,
    back_mat: Optional[np.ndarray] = None,
    cache: Optional[Dict[str, Any]] = None,
) -> HistoryContext:
    cfg = LOTTERIES[lottery]
    if main_mat is None or back_mat is None:
        n = len(draws)
        main_mat = np.zeros((n, cfg.main_max), dtype=np.float32)
        back_mat = np.zeros((n, cfg.back_max), dtype=np.float32)
        for i, d in enumerate(draws):
            for x in d["main"]:
                main_mat[i, x - 1] = 1.0
            for x in d["back"]:
                back_mat[i, x - 1] = 1.0
    return HistoryContext(
        lottery=lottery,
        cfg=cfg,
        draws=draws,
        main_mat=main_mat,
        back_mat=back_mat,
        target_issue=target_issue,
        target_date=target_date,
        seed=seed,
        cache=cache if cache is not None else {},
    )


def normalize_probs(scores: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mn = arr.min()
    if mn < 0:
        arr = arr - mn
    arr = arr + floor
    s = arr.sum()
    return arr / s if s > 0 else np.full_like(arr, 1.0 / len(arr))


def calibrate_probs(scores: np.ndarray, temperature: float = 1.0, shrink: float = 0.0) -> np.ndarray:
    """
    严格保序的概率校准函数（Temperature Scaling + Uniform Shrinkage）：
    不改变任何单球排序和 Top-K 选号，专门消除过自信尖峰与 Log-Loss 恶化。
    """
    p = normalize_probs(scores, floor=1e-6)
    if abs(temperature - 1.0) > 1e-6:
        lp = np.log(np.clip(p, 1e-6, 1.0)) / float(temperature)
        lp -= lp.max()
        p = np.exp(lp)
        p /= p.sum()
    if shrink > 0.0:
        sh = float(np.clip(shrink, 0.0, 0.99))
        p = (1.0 - sh) * p + sh * (1.0 / len(p))
        p /= p.sum()
    return p


def select_orthogonal_portfolio(
    cfg: LotteryConfig,
    mp: np.ndarray,
    bp: np.ndarray,
    n_tickets: int,
    rng: np.random.Generator,
    diversity_weight: float = 0.75,
    back_spread: bool = True,
    temperature: float = 1.8,
    candidate_pool_size: int = 100,
    unpopular_boost: float = 0.0,
    latest_main: Optional[List[int]] = None,
) -> List[Tuple[List[int], List[int]]]:
    """
    v3.0 概率加权次模正交 + 护后区博弈防撞组合优化器：
      1. 主区：在候选高概率组合池中贪心最大化「概率质量 + 次模未覆盖边际增益 - 重叠惩罚 + 博弈防撞号加分」；
      2. 后区（严格保护融合排序不被防撞覆写）：
         - 双色球 (back_count=1)：不放回依次覆盖 Top-n_tickets 互异蓝球；
         - 大乐透 (back_count=2)：采用 Disjoint Top-10 互异对分散 (b1,b2),(b3,b4),...,(b9,b10)，
           5 注覆盖 10/12 (83.3%) 后区球，显著拉升单期中奖期率！
    """
    sharp_m = normalize_probs(np.power(mp, temperature), floor=1e-6)
    main_order = (np.argsort(-mp) + 1).tolist()
    back_order = (np.argsort(-bp) + 1).tolist()

    # 1. 生成主区候选池（Top-K 首注 + 概率采样候选）
    candidates: List[List[int]] = [sorted(main_order[: cfg.main_count])]
    seen_c = {tuple(candidates[0])}
    for _ in range(candidate_pool_size):
        cand = sorted((rng.choice(cfg.main_max, size=cfg.main_count, replace=False, p=sharp_m) + 1).tolist())
        key = tuple(cand)
        if key not in seen_c:
            seen_c.add(key)
            candidates.append(cand)

    # 预计算候选防撞号分（仅当 unpopular_boost > 0 时计算，节省算力）
    unpop_scores: Dict[Tuple[int, ...], float] = {}
    if unpopular_boost > 1e-4:
        for cand in candidates:
            unpop_scores[tuple(cand)] = score_unpopular(cfg.code, cand, [], latest_main)["score"] / 100.0

    # 2. 次模贪心选择 n_tickets 组主区
    log_mp = np.log(np.clip(mp, 1e-6, 1.0))
    if unpopular_boost > 1e-4:
        # 第 1 注也考虑质量 + 防撞号综合最优
        best0 = max(
            range(len(candidates)),
            key=lambda i: float(sum(mp[x - 1] for x in candidates[i])) * (cfg.main_max / cfg.main_count)
            + 1.4 * unpopular_boost * unpop_scores[tuple(candidates[i])],
        )
        first_pick = candidates.pop(best0)
    else:
        first_pick = candidates.pop(0)

    selected_main: List[List[int]] = [first_pick]
    covered_balls = set(first_pick)
    chosen_sets = [set(first_pick)]
    remaining = candidates

    while len(selected_main) < n_tickets and remaining:
        best_idx = 0
        best_val = -1e9
        for idx, cand in enumerate(remaining):
            cset = set(cand)
            quality = float(sum(mp[x - 1] for x in cand)) * (cfg.main_max / cfg.main_count)
            new_balls = cset - covered_balls
            marginal_cov = float(sum(mp[x - 1] for x in new_balls)) * (cfg.main_max / cfg.main_count)
            max_overlap = max(len(cset & s) for s in chosen_sets) / cfg.main_count
            ll_bonus = 0.05 * float(sum(log_mp[x - 1] for x in cand)) / cfg.main_count
            unpop_bonus = 1.4 * unpopular_boost * unpop_scores.get(tuple(cand), 0.72) if unpopular_boost > 1e-4 else 0.0

            score = (
                (1.0 - 0.35 * diversity_weight) * quality
                + diversity_weight * (1.35 * marginal_cov - 0.85 * max_overlap)
                + ll_bonus
                + unpop_bonus
            )
            if score > best_val:
                best_val = score
                best_idx = idx

        picked = remaining.pop(best_idx)
        selected_main.append(picked)
        covered_balls.update(picked)
        chosen_sets.append(set(picked))

    # 3. 后区最优正交分散（严格保持融合概率排序）
    selected_back: List[List[int]] = []
    if back_spread:
        if cfg.back_count == 1:
            # 双色球：不放回轮流覆 Top-n_tickets 蓝球
            for i in range(n_tickets):
                selected_back.append([back_order[i % len(back_order)]])
        else:
            # 大乐透 v3.0 升级：Disjoint Top-10 互异对分散 (b1,b2), (b3,b4), (b5,b6), (b7,b8), (b9,b10)
            b_len = len(back_order)
            for i in range(n_tickets):
                b1 = back_order[(2 * i) % b_len]
                b2 = back_order[(2 * i + 1) % b_len]
                if b1 == b2:
                    b2 = back_order[(2 * i + 2) % b_len]
                selected_back.append(sorted([b1, b2]))
    else:
        sharp_b = normalize_probs(np.power(bp, 1.8), floor=1e-6)
        selected_back.append(sorted(back_order[: cfg.back_count]))
        for _ in range(n_tickets - 1):
            selected_back.append(sorted((rng.choice(cfg.back_max, size=cfg.back_count, replace=False, p=sharp_b) + 1).tolist()))

    return list(zip(selected_main, selected_back))


def build_prediction_from_probs(
    ctx: HistoryContext,
    main_probs: np.ndarray,
    back_probs: np.ndarray,
    rationale: str,
    n_tickets: int = 5,
    custom_tickets: Optional[List[Tuple[List[int], List[int]]]] = None,
    extra: Optional[Dict[str, Any]] = None,
    rng_salt: int = 0,
    use_orthogonal: bool = False,
    diversity_weight: float = 0.75,
    back_spread: bool = True,
    temperature: float = 1.8,
    unpopular_boost: float = 0.0,
) -> Dict[str, Any]:
    """根据主区/后区概率向量生成标准输出：梯度大底 + 单式推荐 + 防撞号评分"""
    cfg = ctx.cfg
    mp = normalize_probs(main_probs)
    bp = normalize_probs(back_probs)

    main_order = (np.argsort(-mp) + 1).tolist()
    back_order = (np.argsort(-bp) + 1).tolist()

    tiers = []
    for label, m_cnt, b_cnt in cfg.tier_pools:
        tiers.append(
            {
                "label": label,
                "main": sorted(main_order[:m_cnt]),
                "back": sorted(back_order[:b_cnt]),
            }
        )

    latest_main = ctx.draws[-1]["main"] if ctx.draws else None
    tickets = []
    if custom_tickets is not None:
        raw_tickets = custom_tickets[:n_tickets]
    elif use_orthogonal:
        rng = np.random.default_rng(ctx.seed + rng_salt)
        raw_tickets = select_orthogonal_portfolio(
            cfg=cfg,
            mp=mp,
            bp=bp,
            n_tickets=n_tickets,
            rng=rng,
            diversity_weight=diversity_weight,
            back_spread=back_spread,
            temperature=temperature,
            unpopular_boost=unpopular_boost,
            latest_main=latest_main,
        )
    else:
        rng = np.random.default_rng(ctx.seed + rng_salt)
        raw_tickets = []
        seen = set()
        t0_m = sorted(main_order[: cfg.main_count])
        t0_b = sorted(back_order[: cfg.back_count])
        raw_tickets.append((t0_m, t0_b))
        seen.add((tuple(t0_m), tuple(t0_b)))

        sharp_m = normalize_probs(np.power(mp, 2.2), floor=1e-6)
        sharp_b = normalize_probs(np.power(bp, 1.8), floor=1e-6)
        attempts = 0
        while len(raw_tickets) < n_tickets and attempts < 80:
            attempts += 1
            chosen_m = sorted(
                (rng.choice(cfg.main_max, size=cfg.main_count, replace=False, p=sharp_m) + 1).tolist()
            )
            chosen_b = sorted(
                (rng.choice(cfg.back_max, size=cfg.back_count, replace=False, p=sharp_b) + 1).tolist()
            )
            key = (tuple(chosen_m), tuple(chosen_b))
            if key not in seen:
                seen.add(key)
                raw_tickets.append((chosen_m, chosen_b))

    for m, b in raw_tickets:
        unpop = score_unpopular(ctx.lottery, m, b, latest_main)
        tickets.append(
            {
                "main": m,
                "back": b,
                "unpopular_score": unpop["score"],
                "sum": unpop["sum"],
                "span": unpop["span"],
                "ac": unpop["ac"],
            }
        )

    return {
        "main_probs": [round(float(x), 6) for x in mp],
        "back_probs": [round(float(x), 6) for x in bp],
        "pool_main": tiers[0]["main"],
        "pool_back": tiers[0]["back"],
        "tiers": tiers,
        "tickets": tickets,
        "rationale": rationale,
        "extra": extra or {},
    }


class BaseStrategy:
    id: str = ""
    name: str = ""
    group: str = ""
    tagline: str = ""
    color: str = "#6366f1"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        raise NotImplementedError

    def meta(self) -> Dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "group": self.group,
            "tagline": self.tagline,
            "color": self.color,
        }


def get_all_strategies() -> List[BaseStrategy]:
    from backend.strategies.baseline import MonteCarloStrategy, PureRandomStrategy
    from backend.strategies.ensemble import AdaptiveEnsembleStrategy, EvolvedChampionStrategy
    from backend.strategies.ml_graph import (
        CooccurrenceGraphStrategy,
        GeneticOptimizerStrategy,
        MLRollingStrategy,
    )
    from backend.strategies.mystic import CyberMysticStrategy
    from backend.strategies.oss_advanced import (
        CopulaDirichletStrategy,
        QuantumWalkStrategy,
        RuleMinerMIStrategy,
    )
    from backend.strategies.regression_and_meihua import (
        BigDataGBDTStrategy,
        BVARPoissonStrategy,
        MeihuaYishuStrategy,
        SeqPositionalNNStrategy,
    )
    from backend.strategies.statistical import (
        BayesianBetaStrategy,
        HotWarmColdStrategy,
        MarkovChainStrategy,
        OmissionReversionStrategy,
    )

    base = [
        PureRandomStrategy(),
        MonteCarloStrategy(),
        HotWarmColdStrategy(),
        OmissionReversionStrategy(),
        BayesianBetaStrategy(),
        MarkovChainStrategy(),
        BigDataGBDTStrategy(),
        BVARPoissonStrategy(),
        SeqPositionalNNStrategy(),
        MLRollingStrategy(),
        CooccurrenceGraphStrategy(),
        GeneticOptimizerStrategy(),
        CopulaDirichletStrategy(),
        RuleMinerMIStrategy(),
        QuantumWalkStrategy(),
        MeihuaYishuStrategy(),
        CyberMysticStrategy(),
    ]
    ensemble = AdaptiveEnsembleStrategy(base_strategies=base)
    evolved = EvolvedChampionStrategy(base_strategies=base)
    return base + [ensemble, evolved]


# v4.0 精锐低冗余核心组（基于 1000 期相关性聚类 + 校准 Log-Loss + 运算速度精选的 8 派互补代表）
ELITE_CORE_IDS = {
    "seq_positional_nn",
    "bigdata_gbdt",
    "ml_rolling",
    "markov_chain",
    "omission_reversion",
    "quantum_walk",
    "rule_miner_mi",
    "meihua_yishu",
}


def get_strategy_map() -> Dict[str, BaseStrategy]:
    return {s.id: s for s in get_all_strategies()}
