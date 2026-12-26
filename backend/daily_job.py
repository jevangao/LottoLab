"""v3.1 一键每日任务：探测/同步官方数据 -> 失败飞书告警 -> 结算对账 -> 出本期 5 注并锁定 -> 飞书推卡片

支持模式：
  python -m backend.daily_job --mode pick --lottery auto     # 开奖日前出本期 5 注并推送飞书
  python -m backend.daily_job --mode settle --lottery auto   # 开奖后自动结算对账并推送飞书
  python -m backend.daily_job --mode check                   # 仅探测福彩/体彩接口连通性
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.backtester import run_live_arena
from backend.config import LOTTERIES, evaluate_ticket
from backend.database import init_db, load_draws, save_lock, settle_pending_locks
from backend.fetcher import fetch_dlt, fetch_ssq, sync_lottery
from backend.llm_player import get_llm_status, predict_with_llm
from backend.notify import _load_dotenv_if_needed, send_feishu_alert, send_feishu_card
from backend.postprocess import build_budget_plan

BJ_TZ = timezone(timedelta(hours=8))
LEDGER_PATH = Path(__file__).resolve().parent.parent / "ledger" / "picks.json"


def _fmt_balls(main: List[int], back: List[int]) -> str:
    m_str = " ".join(f"{x:02d}" for x in main)
    b_str = " ".join(f"{x:02d}" for x in back)
    return f"**{m_str}**  +  `{b_str}`"


def _load_ledger() -> Dict[str, Any]:
    if not LEDGER_PATH.exists():
        return {"records": []}
    try:
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"records": []}


def _save_ledger(ledger: Dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _today_lotteries() -> List[str]:
    """按北京时间星期几判断当天开奖彩种：一/三/六=大乐透，二/四/日=双色球"""
    wd = datetime.now(BJ_TZ).weekday()  # Mon=0 .. Sun=6
    if wd in (1, 3, 6):
        return ["ssq"]
    if wd in (0, 2, 5):
        return ["dlt"]
    return []


def check_connectivity() -> Dict[str, Dict[str, Any]]:
    """逐个探测福彩（双色球）与体彩（大乐透）官方 API 是否可达"""
    result: Dict[str, Dict[str, Any]] = {}
    for code, fn in (("ssq", fetch_ssq), ("dlt", fetch_dlt)):
        name = LOTTERIES[code].name
        try:
            items = fn(count=3)
            if not items:
                raise RuntimeError("返回数据为空")
            latest = items[0]
            result[code] = {
                "ok": True,
                "name": name,
                "latest_issue": latest["issue"],
                "latest_date": latest["draw_date"],
            }
            print(f"[CHECK OK] {name} ({code}): 最新第 {latest['issue']} 期 ({latest['draw_date']})")
        except Exception as e:
            result[code] = {
                "ok": False,
                "name": name,
                "error": f"{type(e).__name__}: {e}",
            }
            print(f"[CHECK FAIL] {name} ({code}): {type(e).__name__}: {e}")
    return result


def _settle_ledger(lottery: str, draws: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """用真实开奖数据结算 JSON 账本里尚未结算的记录"""
    draw_map = {str(d["issue"]): d for d in draws}
    ledger = _load_ledger()
    newly_settled: List[Dict[str, Any]] = []
    changed = False

    for rec in ledger["records"]:
        if rec["lottery"] != lottery or rec.get("settled"):
            continue
        issue = str(rec["target_issue"])
        if issue not in draw_map:
            continue
        actual = draw_map[issue]
        total_prize = 0
        best_lvl = 99
        best_name = "未中奖"
        for tk in rec["tickets"]:
            lvl, pname, prize = evaluate_ticket(lottery, tk["main"], tk["back"], actual["main"], actual["back"])
            total_prize += prize
            if lvl > 0 and lvl < best_lvl:
                best_lvl = lvl
                best_name = pname
        rec["settled"] = True
        rec["actual_main"] = actual["main"]
        rec["actual_back"] = actual["back"]
        rec["actual_date"] = actual["draw_date"]
        rec["best_prize_level"] = 0 if best_lvl == 99 else best_lvl
        rec["best_prize_name"] = best_name
        rec["total_prize"] = total_prize
        rec["settled_at"] = datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
        newly_settled.append(rec)
        changed = True

    if changed:
        _save_ledger(ledger)
    return newly_settled


def _ledger_summary(lottery: str) -> Dict[str, Any]:
    ledger = _load_ledger()
    settled = [r for r in ledger["records"] if r["lottery"] == lottery and r.get("settled")]
    total_cost = sum(int(r.get("total_cost", 10)) for r in settled)
    total_prize = sum(int(r.get("total_prize", 0)) for r in settled)
    win_cnt = sum(1 for r in settled if int(r.get("total_prize", 0)) > 0)
    return {
        "settled_count": len(settled),
        "win_count": win_cnt,
        "total_cost": total_cost,
        "total_prize": total_prize,
        "net": total_prize - total_cost,
    }


def _sync_or_alert(lottery: str) -> bool:
    name = LOTTERIES[lottery].name
    try:
        info = sync_lottery(lottery, count=500)
        print(f"[SYNC OK] {name}: 拉取 {info['fetched']} 期，最新 {info['latest_issue']} ({info['latest_date']})")
        return True
    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[SYNC FAIL] {name}: {err_msg}")
        now_str = datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M")
        send_feishu_alert(
            title=f"⚠️ {name}官方接口连不上，需要开电脑",
            lines=[
                f"**时间**：{now_str}（北京时间）",
                f"**彩种**：{name} ({lottery.upper()})",
                f"**失败原因**：`{err_msg}`",
                "",
                "云端机器暂时连不上官方开奖接口，麻烦你方便时打开电脑运行一次：",
                "`python -m backend.daily_job --mode pick --lottery " + lottery + "`",
            ],
        )
        return False


def run_pick(lottery: str, dry_run: bool = False, budget: int = 10) -> None:
    name = LOTTERIES[lottery].name
    if not _sync_or_alert(lottery):
        return

    draws = load_draws(lottery)
    newly_settled = _settle_ledger(lottery, draws)
    settle_pending_locks(lottery)

    arena = run_live_arena(lottery, draws, n_tickets=5)
    target_issue = arena["target_issue"]
    champion = next(c for c in arena["contestants"] if c["id"] == "evolved_champion")
    pure_random = next(c for c in arena["contestants"] if c["id"] == "pure_random")

    seed = int("".join(ch for ch in target_issue if ch.isdigit()) or "2026")
    plan = build_budget_plan(
        lottery=lottery,
        budget=budget,
        main_probs=champion["main_probs"],
        back_probs=champion["back_probs"],
        pool_main=champion["pool_main"],
        pool_back=champion["pool_back"],
        latest_main=arena["latest_main"],
        seed=seed,
    )

    # 若配置了真实大模型，顺便让大模型独立交卷锁定到账本里同台真盘 PK
    llm_res = predict_with_llm(lottery, target_issue, draws, n_tickets=5) if get_llm_status()["configured"] else None

    ledger = _load_ledger()
    exists = any(r["lottery"] == lottery and str(r["target_issue"]) == str(target_issue) for r in ledger["records"])
    if not exists and not dry_run:
        record = {
            "lottery": lottery,
            "target_issue": str(target_issue),
            "target_date": arena["target_date"],
            "strategy_id": champion["id"],
            "strategy_name": champion["name"],
            "budget": plan["budget"],
            "tickets": plan["tickets"],
            "pool_main": champion["pool_main"],
            "pool_back": champion["pool_back"],
            "total_cost": plan["cost"],
            "locked_at": datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "settled": False,
        }
        ledger["records"].append(record)
        _save_ledger(ledger)
        save_lock(
            lottery=lottery,
            target_issue=target_issue,
            strategy_id=champion["id"],
            strategy_name=champion["name"],
            group_name=champion["group"],
            tickets=plan["tickets"],
            pool_main=champion["pool_main"],
            pool_back=champion["pool_back"],
            rationale=plan["strategy_reason"],
        )
        # 同步锁定纯随机对照与大模型选手（若可用）
        save_lock(
            lottery=lottery,
            target_issue=target_issue,
            strategy_id=pure_random["id"],
            strategy_name=pure_random["name"],
            group_name=pure_random["group"],
            tickets=pure_random["tickets"],
            pool_main=pure_random["pool_main"],
            pool_back=pure_random["pool_back"],
            rationale="未来真盘对照基准",
        )
        if llm_res and llm_res.get("ok") and llm_res.get("tickets"):
            save_lock(
                lottery=lottery,
                target_issue=target_issue,
                strategy_id=llm_res["id"],
                strategy_name=llm_res["name"],
                group_name=llm_res["group"],
                tickets=llm_res["tickets"],
                pool_main=sorted({x for tk in llm_res["tickets"] for x in tk["main"]})[:12],
                pool_back=sorted({x for tk in llm_res["tickets"] for x in tk["back"]})[:4],
                rationale=llm_res["rationale"],
            )

    lines: List[str] = []
    if newly_settled:
        s = newly_settled[-1]
        lines.append(
            f"📋 **上期对账 {s['target_issue']}**：开奖 {_fmt_balls(s['actual_main'], s['actual_back'])} → **{s['best_prize_name']}**（¥{s['total_prize']}/¥{s['total_cost']}）"
        )
        lines.append("")

    lines.append(f"🎯 **{plan['mode_name']}（¥{plan['cost']} · {plan['ticket_count']}注）**")
    for i, tk in enumerate(plan["tickets"], 1):
        lines.append(f"{i}. {_fmt_balls(tk['main'], tk['back'])}  ·  避撞 **{tk['unpopular_score']}**")

    lines.append("")
    lines.append(f"💡 {plan['strategy_reason']}")
    lines.append(f"覆盖：**{plan['uniq_main']}** 个主球 + **{plan['uniq_back']}** 个后球 · 均值避撞 **{plan['avg_unpopular']}**")
    if llm_res and llm_res.get("ok"):
        lines.append(f"🤖 **{llm_res['name']} 已同期锁盘**：{llm_res['rationale']}")

    stat = _ledger_summary(lottery)
    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
        {"tag": "hr"},
        {
            "tag": "note",
            "elements": [
                {
                    "tag": "plain_text",
                    "content": (
                        f"累计实盘（{stat['settled_count']} 期）：中奖 {stat['win_count']} 期 · "
                        f"¥{stat['total_prize']}/¥{stat['total_cost']} · 净值 ¥{stat['net']}｜理性娱乐"
                    ),
                }
            ],
        },
    ]
    send_feishu_card(
        title=f"🎰 {name} 第 {target_issue} 期 · 选号卡（¥{plan['cost']}）",
        elements=elements,
        color="red" if lottery == "ssq" else "blue",
    )


def run_settle(lottery: str) -> None:
    name = LOTTERIES[lottery].name
    if not _sync_or_alert(lottery):
        return
    draws = load_draws(lottery)
    newly_settled = _settle_ledger(lottery, draws)
    settle_pending_locks(lottery)
    if not newly_settled:
        print(f"[SETTLE] {name}: 暂无新结算的锁定记录")
        return

    s = newly_settled[-1]
    stat = _ledger_summary(lottery)
    lines = [
        f"**开奖号码**：{_fmt_balls(s['actual_main'], s['actual_back'])}",
        f"**本期战绩**：**{s['best_prize_name']}** ｜ 奖金 **¥{s['total_prize']}** / 成本 ¥{s['total_cost']}",
        "",
        f"**累计实盘（{stat['settled_count']} 期）**：中奖 {stat['win_count']} 期 · 投入 ¥{stat['total_cost']} · 奖金 ¥{stat['total_prize']} · 净值 ¥{stat['net']}",
    ]
    send_feishu_card(
        title=f"📊 {name} 第 {s['target_issue']} 期 · 开奖自动对账",
        elements=[
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
        ],
        color="green" if s["total_prize"] > 0 else "grey",
    )


def main() -> None:
    _load_dotenv_if_needed()
    parser = argparse.ArgumentParser(description="LottoLab 自动出号、对账与飞书推送任务")
    parser.add_argument("--mode", choices=["check", "pick", "settle"], default="check")
    parser.add_argument("--lottery", choices=["auto", "ssq", "dlt", "all"], default="auto")
    parser.add_argument("--budget", type=int, default=int(os.environ.get("LOTTO_BUDGET", "10")), help="预算档位 10/20/40")
    parser.add_argument("--dry-run", action="store_true", help="不写入账本")
    args = parser.parse_args()

    init_db()

    if args.mode == "check":
        res = check_connectivity()
        failed = [v for v in res.values() if not v["ok"]]
        if failed:
            now_str = datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M")
            lines = [f"**探测时间**：{now_str}（北京时间）", ""]
            for code, info in res.items():
                if info["ok"]:
                    lines.append(f"✅ **{info['name']}**：可达（最新第 {info['latest_issue']} 期）")
                else:
                    lines.append(f"❌ **{info['name']}**：连不上（`{info['error']}`）")
            lines.append("")
            lines.append("云端机器连不上对应官方接口，需要时请开电脑本地同步。")
            send_feishu_alert(title="⚠️ 官方开奖接口连通性告警", lines=lines)
        return

    if args.lottery == "auto":
        targets = _today_lotteries()
        if not targets:
            print("[AUTO] 今日无双色球/大乐透开奖，跳过。")
            return
    elif args.lottery == "all":
        targets = ["ssq", "dlt"]
    else:
        targets = [args.lottery]

    for lot in targets:
        if args.mode == "pick":
            run_pick(lot, dry_run=args.dry_run, budget=args.budget)
        else:
            run_settle(lot)


if __name__ == "__main__":
    main()
