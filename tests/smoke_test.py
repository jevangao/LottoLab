"""LottoLab 离线冒烟测试（无网络依赖，适合本地与 GitHub Actions CI）"""
import math
from datetime import date, timedelta

import numpy as np

from backend.backtester import run_live_arena, run_walk_forward_backtest
from backend.config import LOTTERIES
from backend.postprocess import filter_combinations, generate_covering_wheel, score_unpopular
from backend.strategies import get_all_strategies


def make_synthetic_draws(lottery: str, count: int = 120, seed: int = 42):
    cfg = LOTTERIES[lottery]
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 1)
    draws = []
    for i in range(count):
        m = sorted((rng.choice(cfg.main_max, size=cfg.main_count, replace=False) + 1).tolist())
        b = sorted((rng.choice(cfg.back_max, size=cfg.back_count, replace=False) + 1).tolist())
        draws.append(
            {
                "lottery": lottery,
                "issue": str(2025001 + i),
                "draw_date": (start + timedelta(days=i * 2)).strftime("%Y-%m-%d"),
                "main": m,
                "back": b,
                "sales": "0",
                "pool_money": "0",
            }
        )
    return draws


def main() -> None:
    strategies = get_all_strategies()
    assert len(strategies) == 19, f"Expected 19 strategies, got {len(strategies)}"

    for lot in ("ssq", "dlt"):
        cfg = LOTTERIES[lot]
        draws = make_synthetic_draws(lot, count=120, seed=100 if lot == "ssq" else 200)

        # 1. 竞技场全 19 位流派推理校验
        arena = run_live_arena(lot, draws, n_tickets=5)
        assert len(arena["contestants"]) == 19
        for c in arena["contestants"]:
            assert len(c["tickets"]) == 5, f"{lot}/{c['id']} ticket count != 5"
            assert math.isclose(sum(c["main_probs"]), 1.0, abs_tol=1e-2)
            assert math.isclose(sum(c["back_probs"]), 1.0, abs_tol=1e-2)
            for tk in c["tickets"]:
                assert len(set(tk["main"])) == cfg.main_count
                assert len(set(tk["back"])) == cfg.back_count
                assert all(cfg.main_min <= x <= cfg.main_max for x in tk["main"])
                assert all(cfg.back_min <= x <= cfg.back_max for x in tk["back"])

        # 2. 校验大乐透 Disjoint Top-10 后区分散
        evo = next(c for c in arena["contestants"] if c["id"] == "evolved_champion")
        if lot == "dlt":
            uniq_back = {b for tk in evo["tickets"] for b in tk["back"]}
            assert len(uniq_back) == 10, f"DLT disjoint top-10 expected 10 unique back balls, got {len(uniq_back)}"
        else:
            uniq_back = {b for tk in evo["tickets"] for b in tk["back"]}
            assert len(uniq_back) == 5, f"SSQ top-5 expected 5 unique blue balls, got {len(uniq_back)}"

        # 3. 无未来函数滚动回测冒烟
        bt = run_walk_forward_backtest(lot, draws, periods=15, n_tickets=5)
        assert len(bt["leaderboard"]) == 19
        assert all(not math.isnan(r["avg_log_loss"]) for r in bt["leaderboard"])

        # 4. 旋转矩阵 / 条件缩水 / 防撞号评分
        pool_m = list(range(1, 13))
        pool_b = list(range(1, 4))
        wheel = generate_covering_wheel(lot, pool_m, pool_b, guarantee_t=4)
        assert wheel["wheel_count"] > 0 and wheel["coverage_rate"] > 95.0

        flt = filter_combinations(lot, pool_m, pool_b, sum_range=cfg.default_sum_range, span_range=cfg.default_span_range)
        assert flt["total_before"] > 0

        unpop = score_unpopular(lot, draws[-1]["main"], draws[-1]["back"], draws[-2]["main"])
        assert 5 <= unpop["score"] <= 99

        print(f"[OK] {lot.upper()} 19 strategies, arena, walk-forward backtest, wheel ({wheel['coverage_rate']}%), filter & unpopular check passed.")

    print("[ALL PASSED] LottoLab v3.0 smoke tests succeeded.")


if __name__ == "__main__":
    main()
