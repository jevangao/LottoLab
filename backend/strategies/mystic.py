"""赛博玄学派：干支五行 × 河图洛书九宫 × 梅花时间起卦（纯图一乐，跟 AI 和纯随机同台 PK）"""
from datetime import date, datetime
from typing import Any, Dict

import numpy as np

from backend.strategies import BaseStrategy, HistoryContext, build_prediction_from_probs

TIANGAN = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
DIZHI = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]
GAN_WUXING = ["木", "木", "火", "火", "土", "土", "金", "金", "水", "水"]
ZHI_WUXING = ["水", "土", "木", "木", "土", "火", "火", "土", "金", "金", "土", "水"]

# 五行相生链：木 -> 火 -> 土 -> 金 -> 水 -> 木
WUXING_SHENG = {"木": "火", "火": "土", "土": "金", "金": "水", "水": "木"}
# 河图尾数五行：1/6水, 2/7火, 3/8木, 4/9金, 5/0土
TAIL_WUXING = {1: "水", 6: "水", 2: "火", 7: "火", 3: "木", 8: "木", 4: "金", 9: "金", 5: "土", 0: "土"}
BAGUA = ["坤", "乾", "兑", "离", "震", "巽", "坎", "艮"]


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return date.today()


def _day_ganzhi(d: date) -> tuple[str, str, str, str]:
    """根据公历日期计算精准日柱干支（基准：2000-01-07 为甲子日）"""
    ref = date(2000, 1, 7)
    delta = (d - ref).days
    gan_i = delta % 10
    zhi_i = delta % 12
    return TIANGAN[gan_i], DIZHI[zhi_i], GAN_WUXING[gan_i], ZHI_WUXING[zhi_i]


class CyberMysticStrategy(BaseStrategy):
    id = "cyber_mystic"
    name = "赛博玄学 · 干支九宫"
    group = "赛博玄学"
    tagline = "参考彩票神算与 lottery_easy：日柱干支五行 + 河图尾数 + 洛书九宫 + 梅花起卦"
    color = "#f97316"

    def predict(self, ctx: HistoryContext, n_tickets: int = 5) -> Dict[str, Any]:
        cfg = ctx.cfg
        d = _parse_date(ctx.target_date)
        gan, zhi, g_wx, z_wx = _day_ganzhi(d)
        sheng_wx = WUXING_SHENG[g_wx]  # 日主所生为旺相喜神

        # 梅花易数起卦（年数+月+日 取上卦，加期号尾数取下卦，总和取动爻）
        issue_num = int("".join(ch for ch in str(ctx.target_issue) if ch.isdigit()) or "1")
        upper_g = (d.year + d.month + d.day) % 8
        lower_g = (d.year + d.month + d.day + (issue_num % 100)) % 8
        dong_yao = (d.year + d.month + d.day + issue_num) % 6 + 1

        # 洛书九宫飞星主宫 (1~9)
        luoshu_palace = ((d.year + d.month * 3 + d.day + issue_num) % 9) + 1
        fav_palaces = {luoshu_palace, (luoshu_palace % 9) + 1, ((luoshu_palace + 3) % 9) + 1}

        # v3.0：解耦近期热度乘子，保持纯正交历法信号并温和化阶跃幅度
        score_m = np.full(cfg.main_max, 1.0, dtype=np.float64)
        for num in range(1, cfg.main_max + 1):
            tail = num % 10
            wx = TAIL_WUXING[tail]
            if wx == g_wx:
                score_m[num - 1] += 0.16
            elif wx == sheng_wx:
                score_m[num - 1] += 0.13
            elif wx == z_wx:
                score_m[num - 1] += 0.08
            palace = ((num - 1) % 9) + 1
            if palace in fav_palaces:
                score_m[num - 1] += 0.12
            if (num % 6) + 1 == dong_yao or (num % 8) in (upper_g, lower_g):
                score_m[num - 1] += 0.07

        score_b = np.full(cfg.back_max, 1.0, dtype=np.float64)
        for num in range(1, cfg.back_max + 1):
            wx = TAIL_WUXING[num % 10]
            if wx in (g_wx, sheng_wx):
                score_b[num - 1] += 0.15
            if ((num - 1) % 9) + 1 in fav_palaces:
                score_b[num - 1] += 0.11
            if (num % 6) + 1 == dong_yao:
                score_b[num - 1] += 0.07

        from backend.strategies import calibrate_probs
        score_m = calibrate_probs(score_m, temperature=1.0, shrink=0.55)
        score_b = calibrate_probs(score_b, temperature=1.0, shrink=0.55)

        rationale = (
            f"日柱【{gan}{zhi}日】（干{g_wx}/支{z_wx}，旺{sheng_wx}）；"
            f"梅花起卦得【{BAGUA[upper_g]}上{BAGUA[lower_g]}下·第{dong_yao}爻动】；"
            f"洛书主落【{luoshu_palace}宫】，按河图尾数五行加权落号。"
        )
        return build_prediction_from_probs(
            ctx,
            score_m,
            score_b,
            rationale=rationale,
            n_tickets=n_tickets,
            extra={
                "ganzhi": f"{gan}{zhi}",
                "wuxing": f"{g_wx}/{z_wx}→{sheng_wx}",
                "gua": f"{BAGUA[upper_g]}上{BAGUA[lower_g]}下(动{dong_yao}爻)",
                "palace": luoshu_palace,
            },
            rng_salt=1010,
        )
