"""彩种配置、奖级规则与全局常量"""
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class LotteryConfig:
    code: str
    name: str
    main_min: int
    main_max: int
    main_count: int
    back_min: int
    back_max: int
    back_count: int
    ticket_cost: int
    # 梯度大底配置: (档位名, 主区球数, 后区球数)
    tier_pools: Tuple[Tuple[str, int, int], ...]
    # 默认过滤推荐区间
    default_sum_range: Tuple[int, int]
    default_span_range: Tuple[int, int]
    # 三区划分边界 (闭区间)
    zones: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]


LOTTERIES: Dict[str, LotteryConfig] = {
    "ssq": LotteryConfig(
        code="ssq",
        name="双色球",
        main_min=1,
        main_max=33,
        main_count=6,
        back_min=1,
        back_max=16,
        back_count=1,
        ticket_cost=2,
        tier_pools=(
            ("12+3 大底", 12, 3),
            ("9+2 精选", 9, 2),
            ("7+2 小复式", 7, 2),
        ),
        default_sum_range=(75, 130),
        default_span_range=(15, 31),
        zones=((1, 11), (12, 22), (23, 33)),
    ),
    "dlt": LotteryConfig(
        code="dlt",
        name="超级大乐透",
        main_min=1,
        main_max=35,
        main_count=5,
        back_min=1,
        back_max=12,
        back_count=2,
        ticket_cost=2,
        tier_pools=(
            ("12+4 大底", 12, 4),
            ("9+3 精选", 9, 3),
            ("7+3 小复式", 7, 3),
        ),
        default_sum_range=(60, 125),
        default_span_range=(15, 33),
        zones=((1, 12), (13, 24), (25, 35)),
    ),
}


def evaluate_ticket(lottery: str, pred_main: List[int], pred_back: List[int],
                    true_main: List[int], true_back: List[int]) -> Tuple[int, str, int]:
    """
    判定单注中奖等级与参考奖金 (元)
    返回: (奖级 0表示未中奖, 奖级名称, 参考奖金)
    """
    m = len(set(pred_main) & set(true_main))
    b = len(set(pred_back) & set(true_back))

    if lottery == "ssq":
        if m == 6 and b == 1:
            return 1, "一等奖", 5_000_000
        if m == 6 and b == 0:
            return 2, "二等奖", 150_000
        if m == 5 and b == 1:
            return 3, "三等奖", 3_000
        if (m == 5 and b == 0) or (m == 4 and b == 1):
            return 4, "四等奖", 200
        if (m == 4 and b == 0) or (m == 3 and b == 1):
            return 5, "五等奖", 10
        if b == 1 and m in (0, 1, 2):
            return 6, "六等奖", 5
        return 0, "未中奖", 0

    if lottery == "dlt":
        if m == 5 and b == 2:
            return 1, "一等奖", 10_000_000
        if m == 5 and b == 1:
            return 2, "二等奖", 150_000
        if m == 5 and b == 0:
            return 3, "三等奖", 10_000
        if m == 4 and b == 2:
            return 4, "四等奖", 3_000
        if m == 4 and b == 1:
            return 5, "五等奖", 300
        if m == 3 and b == 2:
            return 6, "六等奖", 200
        if m == 4 and b == 0:
            return 7, "七等奖", 100
        if (m == 3 and b == 1) or (m == 2 and b == 2):
            return 8, "八等奖", 15
        if (m == 3 and b == 0) or (m == 1 and b == 2) or (m == 2 and b == 1) or (m == 0 and b == 2):
            return 9, "九等奖", 5
        return 0, "未中奖", 0

    raise ValueError(f"Unsupported lottery: {lottery}")
