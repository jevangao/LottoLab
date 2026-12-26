"""统计分析与随机性科学体检引擎"""
from typing import Any, Dict, List

import numpy as np
from scipy import stats as scipy_stats

from backend.config import LOTTERIES


def compute_ac_value(nums: List[int]) -> int:
    """计算 AC 值（算术复杂性）"""
    s = sorted(nums)
    diffs = set()
    n = len(s)
    for i in range(n):
        for j in range(i + 1, n):
            diffs.add(s[j] - s[i])
    return len(diffs) - (n - 1)


def count_consecutive_pairs(nums: List[int]) -> int:
    s = sorted(nums)
    return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)


def zone_distribution(lottery: str, main_nums: List[int]) -> List[int]:
    cfg = LOTTERIES[lottery]
    counts = [0, 0, 0]
    for x in main_nums:
        for idx, (lo, hi) in enumerate(cfg.zones):
            if lo <= x <= hi:
                counts[idx] += 1
                break
    return counts


def analyze_history(lottery: str, draws: List[Dict[str, Any]], window: int = 50) -> Dict[str, Any]:
    """生成完整统计仪表盘数据 + 随机性卡方检验报告"""
    cfg = LOTTERIES[lottery]
    total = len(draws)
    if total == 0:
        return {"error": "暂无开奖数据"}

    w_draws = draws[-window:] if window > 0 else draws
    w_len = len(w_draws)

    # 主区频次、当前遗漏、最大遗漏
    main_stats = []
    main_expected = w_len * cfg.main_count / cfg.main_max
    latest_main_set = set(draws[-1]["main"])

    for num in range(cfg.main_min, cfg.main_max + 1):
        freq_w = sum(1 for d in w_draws if num in d["main"])
        freq_all = sum(1 for d in draws if num in d["main"])

        cur_omit = 0
        for d in reversed(draws):
            if num in d["main"]:
                break
            cur_omit += 1

        max_omit = 0
        run = 0
        for d in draws:
            if num in d["main"]:
                max_omit = max(max_omit, run)
                run = 0
            else:
                run += 1
        max_omit = max(max_omit, run)

        avg_omit = round((total - freq_all) / max(1, freq_all), 2)
        if freq_w >= main_expected * 1.18:
            temp = "hot"
        elif freq_w <= main_expected * 0.82:
            temp = "cold"
        else:
            temp = "warm"

        main_stats.append(
            {
                "num": num,
                "freq": freq_w,
                "freq_all": freq_all,
                "expected": round(main_expected, 2),
                "current_omission": cur_omit,
                "max_omission": max_omit,
                "avg_omission": avg_omit,
                "reversion_ratio": round(cur_omit / max(1.0, avg_omit), 2),
                "temp": temp,
                "in_latest": num in latest_main_set,
            }
        )

    # 后区频次与遗漏
    back_stats = []
    back_expected = w_len * cfg.back_count / cfg.back_max
    latest_back_set = set(draws[-1]["back"])
    for num in range(cfg.back_min, cfg.back_max + 1):
        freq_w = sum(1 for d in w_draws if num in d["back"])
        freq_all = sum(1 for d in draws if num in d["back"])
        cur_omit = 0
        for d in reversed(draws):
            if num in d["back"]:
                break
            cur_omit += 1
        max_omit = 0
        run = 0
        for d in draws:
            if num in d["back"]:
                max_omit = max(max_omit, run)
                run = 0
            else:
                run += 1
        max_omit = max(max_omit, run)
        avg_omit = round((total - freq_all) / max(1, freq_all), 2)
        if freq_w >= back_expected * 1.2:
            temp = "hot"
        elif freq_w <= back_expected * 0.8:
            temp = "cold"
        else:
            temp = "warm"
        back_stats.append(
            {
                "num": num,
                "freq": freq_w,
                "freq_all": freq_all,
                "expected": round(back_expected, 2),
                "current_omission": cur_omit,
                "max_omission": max_omit,
                "avg_omission": avg_omit,
                "reversion_ratio": round(cur_omit / max(1.0, avg_omit), 2),
                "temp": temp,
                "in_latest": num in latest_back_set,
            }
        )

    # 近 30 期走势形态
    trend_draws = draws[-30:]
    trend_series = []
    for idx, d in enumerate(trend_draws):
        m = d["main"]
        prev_main = trend_draws[idx - 1]["main"] if idx > 0 else (draws[-31]["main"] if len(draws) > 30 else [])
        odd_cnt = sum(1 for x in m if x % 2 == 1)
        trend_series.append(
            {
                "issue": d["issue"],
                "draw_date": d["draw_date"],
                "main": m,
                "back": d["back"],
                "sum": sum(m),
                "span": max(m) - min(m),
                "ac": compute_ac_value(m),
                "odd": odd_cnt,
                "even": len(m) - odd_cnt,
                "consecutive": count_consecutive_pairs(m),
                "repeat_prev": len(set(m) & set(prev_main)),
                "zones": zone_distribution(lottery, m),
            }
        )

    # 卡方随机性检验 (全量历史数据)
    obs_main = np.array([s["freq_all"] for s in main_stats], dtype=float)
    exp_main = np.full_like(obs_main, obs_main.sum() / len(obs_main))
    chi2_main, p_main = scipy_stats.chisquare(obs_main, f_exp=exp_main)

    obs_back = np.array([s["freq_all"] for s in back_stats], dtype=float)
    exp_back = np.full_like(obs_back, obs_back.sum() / len(obs_back))
    chi2_back, p_back = scipy_stats.chisquare(obs_back, f_exp=exp_back)

    # 和值正态分布统计
    all_sums = np.array([sum(d["main"]) for d in draws], dtype=float)
    all_spans = np.array([max(d["main"]) - min(d["main"]) for d in draws], dtype=float)

    if p_main > 0.05 and p_back > 0.05:
        verdict = "主区与后区均通过卡方均匀性检验 (p > 0.05)，历史开奖高度符合独立均匀随机分布。"
    else:
        verdict = "样本期段内某区出现轻微频率波动 (p <= 0.05)，属于有限样本下的统计涨落，值得观察但不可误判为必然规律。"

    return {
        "lottery": lottery,
        "name": cfg.name,
        "total_draws": total,
        "window": w_len,
        "latest": draws[-1],
        "main_stats": main_stats,
        "back_stats": back_stats,
        "trend": trend_series,
        "summary": {
            "avg_sum": round(float(all_sums.mean()), 1),
            "std_sum": round(float(all_sums.std()), 1),
            "avg_span": round(float(all_spans.mean()), 1),
            "top_hot_main": sorted(main_stats, key=lambda x: (-x["freq"], x["current_omission"]))[:5],
            "top_cold_main": sorted(main_stats, key=lambda x: (-x["current_omission"], x["freq"]))[:5],
            "top_omit_back": sorted(back_stats, key=lambda x: -x["current_omission"])[:3],
        },
        "randomness_test": {
            "main_chi2": round(float(chi2_main), 3),
            "main_p": round(float(p_main), 4),
            "back_chi2": round(float(chi2_back), 3),
            "back_p": round(float(p_back), 4),
            "verdict": verdict,
        },
    }
