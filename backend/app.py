"""LottoLab FastAPI 主服务"""
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.backtester import run_live_arena, run_walk_forward_backtest
from backend.config import LOTTERIES
from backend.database import (
    clear_evolution_history,
    count_draws,
    init_db,
    list_locks,
    load_draws,
    save_lock,
    settle_pending_locks,
)
from backend.evolution import get_evolution_status, run_evolution_step
from backend.fetcher import sync_lottery
from backend.llm_player import get_llm_status, predict_with_llm
from backend.postprocess import (
    build_budget_plan,
    check_history_hits,
    filter_combinations,
    generate_covering_wheel,
    score_unpopular,
)
from backend.stats_engine import analyze_history
from backend.strategies import ELITE_CORE_IDS

app = FastAPI(title="LottoLab v4.0 · 省心选号与多流派实盘竞技场", version="4.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

# 简单内存缓存（避免切换 Tab 重复算回测）
_BACKTEST_CACHE: Dict[str, Any] = {}


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def _ensure_lottery(lottery: str) -> str:
    if lottery not in LOTTERIES:
        raise HTTPException(status_code=400, detail=f"不支持的彩种: {lottery}，可选 ssq / dlt")
    return lottery


def _ensure_data(lottery: str) -> List[Dict[str, Any]]:
    draws = load_draws(lottery)
    if len(draws) < 30:
        sync_lottery(lottery, count=500)
        draws = load_draws(lottery)
    return draws


@app.get("/")
def serve_home():
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="前端页面尚未生成")
    return FileResponse(str(FRONTEND_INDEX))


@app.get("/api/overview")
def api_overview(lottery: str = Query("ssq"), window: int = Query(50, ge=10, le=500)):
    _ensure_lottery(lottery)
    draws = _ensure_data(lottery)
    stats = analyze_history(lottery, draws, window=window)
    cfg = LOTTERIES[lottery]
    stats["config"] = {
        "main_max": cfg.main_max,
        "main_count": cfg.main_count,
        "back_max": cfg.back_max,
        "back_count": cfg.back_count,
        "default_sum_range": list(cfg.default_sum_range),
        "default_span_range": list(cfg.default_span_range),
    }
    return stats


@app.post("/api/sync")
def api_sync(lottery: str = Query("ssq"), count: int = Query(500, ge=50, le=1000)):
    _ensure_lottery(lottery)
    try:
        res = sync_lottery(lottery, count=count)
        # 清空对应回测缓存
        for k in list(_BACKTEST_CACHE.keys()):
            if k.startswith(f"{lottery}:"):
                _BACKTEST_CACHE.pop(k, None)
        res["total_in_db"] = count_draws(lottery)
        return res
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"拉取官方开奖数据失败: {e}")


@app.get("/api/arena")
def api_arena(lottery: str = Query("ssq"), n_tickets: int = Query(5, ge=1, le=10)):
    _ensure_lottery(lottery)
    draws = _ensure_data(lottery)
    return run_live_arena(lottery, draws, n_tickets=n_tickets)


@app.get("/api/today")
def api_today(lottery: str = Query("ssq"), budget: int = Query(10)):
    """v4.0 首页聚合接口：一键返回今日推荐方案（按预算自适应）、上期对账、防撞体检与大模型状态"""
    _ensure_lottery(lottery)
    draws = _ensure_data(lottery)
    settle_pending_locks(lottery)

    arena = run_live_arena(lottery, draws, n_tickets=5)
    champion = next(c for c in arena["contestants"] if c["id"] == "evolved_champion")
    pure_random = next(c for c in arena["contestants"] if c["id"] == "pure_random")

    seed = int("".join(ch for ch in arena["target_issue"] if ch.isdigit()) or "2026")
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

    locks = list_locks(lottery, limit=120)
    champ_locks = [l for l in locks if l["strategy_id"] == "evolved_champion"]
    last_settled = next((l for l in champ_locks if l["settled"]), None)
    cur_locked = any(str(l["target_issue"]) == str(arena["target_issue"]) and l["strategy_id"] == "evolved_champion" for l in locks)

    settled_all = [l for l in champ_locks if l["settled"]]
    total_cost = sum(int(l["total_cost"]) for l in settled_all)
    total_prize = sum(int(l["total_prize"]) for l in settled_all)
    win_cnt = sum(1 for l in settled_all if int(l["total_prize"]) > 0)

    # 汇总本期前 3 条防撞点评（去重）
    reason_bag: List[str] = []
    for tk in plan["tickets"]:
        for r in tk.get("reasons", []):
            if r not in reason_bag:
                reason_bag.append(r)

    cfg = LOTTERIES[lottery]
    return {
        "lottery": lottery,
        "name": cfg.name,
        "latest": {
            "issue": arena["latest_issue"],
            "draw_date": arena["latest_date"],
            "main": arena["latest_main"],
            "back": arena["latest_back"],
        },
        "target_issue": arena["target_issue"],
        "target_date": arena["target_date"],
        "is_locked": cur_locked,
        "plan": plan,
        "pool_main": champion["pool_main"],
        "pool_back": champion["pool_back"],
        "consensus_main": arena["consensus"]["top_main"][:12],
        "consensus_back": arena["consensus"]["top_back"][:3],
        "unpopular_tips": reason_bag[:4],
        "pure_random_sample": pure_random["tickets"][0],
        "last_settled": last_settled,
        "ledger_summary": {
            "settled_count": len(settled_all),
            "win_count": win_cnt,
            "total_cost": total_cost,
            "total_prize": total_prize,
            "net": total_prize - total_cost,
        },
        "llm_status": get_llm_status(),
        "elite_core_ids": sorted(ELITE_CORE_IDS),
        "config": {
            "main_max": cfg.main_max,
            "main_count": cfg.main_count,
            "back_max": cfg.back_max,
            "back_count": cfg.back_count,
            "default_sum_range": list(cfg.default_sum_range),
            "default_span_range": list(cfg.default_span_range),
        },
    }


@app.get("/api/llm/predict")
def api_llm_predict(lottery: str = Query("ssq"), force: bool = Query(False)):
    _ensure_lottery(lottery)
    draws = _ensure_data(lottery)
    arena = run_live_arena(lottery, draws, n_tickets=5)
    return predict_with_llm(lottery, arena["target_issue"], draws, n_tickets=5, force=force)


@app.get("/api/locks/leaderboard")
def api_locks_leaderboard(lottery: str = Query("ssq")):
    """真实未来实盘锁定排行榜（严格区分于历史回测榜）"""
    _ensure_lottery(lottery)
    settle_pending_locks(lottery)
    locks = list_locks(lottery, limit=500)
    pending_issues = sorted({str(l["target_issue"]) for l in locks if not l["settled"]})

    agg: Dict[str, Dict[str, Any]] = {}
    for l in locks:
        if not l["settled"]:
            continue
        sid = l["strategy_id"]
        if sid not in agg:
            agg[sid] = {
                "strategy_id": sid,
                "strategy_name": l["strategy_name"],
                "group_name": l["group_name"],
                "periods": 0,
                "win_draws": 0,
                "total_cost": 0,
                "total_prize": 0,
                "sum_pool_main": 0,
                "sum_pool_back": 0,
                "best_prize_level": 99,
                "best_prize_name": "未中奖",
            }
        a = agg[sid]
        a["periods"] += 1
        cost = int(l["total_cost"])
        prize = int(l["total_prize"])
        a["total_cost"] += cost
        a["total_prize"] += prize
        a["sum_pool_main"] += int(l["pool_main_hits"])
        a["sum_pool_back"] += int(l["pool_back_hits"])
        if prize > 0:
            a["win_draws"] += 1
            lvl = int(l["best_prize_level"]) or 99
            if lvl < a["best_prize_level"]:
                a["best_prize_level"] = lvl
                a["best_prize_name"] = l["best_prize_name"]

    board = []
    for a in agg.values():
        p = max(1, a["periods"])
        roi = (a["total_prize"] - a["total_cost"]) / max(1, a["total_cost"]) * 100.0
        board.append(
            {
                **a,
                "win_rate_pct": round(a["win_draws"] / p * 100.0, 1),
                "roi_pct": round(roi, 2),
                "avg_pool_main": round(a["sum_pool_main"] / p, 2),
                "avg_pool_back": round(a["sum_pool_back"] / p, 2),
            }
        )
    board.sort(key=lambda x: (-x["roi_pct"], -x["win_rate_pct"], -x["avg_pool_main"]))
    for idx, r in enumerate(board, 1):
        r["rank"] = idx

    return {
        "lottery": lottery,
        "pending_issues": pending_issues,
        "total_locks": len(locks),
        "settled_locks": sum(1 for l in locks if l["settled"]),
        "leaderboard": board,
        "recent_locks": locks[:30],
    }


@app.get("/api/backtest")
def api_backtest(
    lottery: str = Query("ssq"),
    periods: int = Query(60, ge=15, le=200),
    n_tickets: int = Query(5, ge=1, le=10),
    subset: str = Query("all"),
    force: bool = Query(False),
):
    _ensure_lottery(lottery)
    draws = _ensure_data(lottery)
    latest_issue = draws[-1]["issue"] if draws else ""
    cache_key = f"{lottery}:{latest_issue}:{periods}:{n_tickets}"
    if not force and cache_key in _BACKTEST_CACHE:
        res = _BACKTEST_CACHE[cache_key]
    else:
        res = run_walk_forward_backtest(lottery, draws, periods=periods, n_tickets=n_tickets)
        _BACKTEST_CACHE[cache_key] = res

    if subset == "elite":
        keep = ELITE_CORE_IDS | {"pure_random", "adaptive_ensemble", "evolved_champion"}
        filtered = [r for r in res["leaderboard"] if r["id"] in keep]
        return {**res, "subset": "elite", "leaderboard": filtered}
    return {**res, "subset": "all"}


class WheelRequest(BaseModel):
    lottery: str = "ssq"
    pool_main: List[int]
    pool_back: List[int]
    guarantee_t: int = Field(4, ge=2, le=5)
    max_tickets: int = Field(80, ge=5, le=200)


@app.post("/api/tools/wheel")
def api_wheel(req: WheelRequest):
    _ensure_lottery(req.lottery)
    try:
        return generate_covering_wheel(
            lottery=req.lottery,
            pool_main=req.pool_main,
            pool_back=req.pool_back,
            guarantee_t=req.guarantee_t,
            max_tickets=req.max_tickets,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class FilterRequest(BaseModel):
    lottery: str = "ssq"
    pool_main: List[int]
    pool_back: List[int]
    dan_main: List[int] = []
    sum_min: Optional[int] = None
    sum_max: Optional[int] = None
    span_min: Optional[int] = None
    span_max: Optional[int] = None
    odd_counts: Optional[List[int]] = None
    consec_rule: str = "any"
    max_repeat_prev: Optional[int] = None
    min_ac: int = 0
    min_unpopular: int = 0
    limit: int = 80


@app.post("/api/tools/filter")
def api_filter(req: FilterRequest):
    _ensure_lottery(req.lottery)
    draws = _ensure_data(req.lottery)
    latest_main = draws[-1]["main"] if draws else None
    sum_range = (req.sum_min, req.sum_max) if req.sum_min is not None and req.sum_max is not None else None
    span_range = (req.span_min, req.span_max) if req.span_min is not None and req.span_max is not None else None
    try:
        return filter_combinations(
            lottery=req.lottery,
            pool_main=req.pool_main,
            pool_back=req.pool_back,
            dan_main=req.dan_main,
            sum_range=sum_range,
            span_range=span_range,
            odd_counts=req.odd_counts,
            consec_rule=req.consec_rule,
            max_repeat_prev=req.max_repeat_prev,
            min_ac=req.min_ac,
            min_unpopular=req.min_unpopular,
            latest_main=latest_main,
            limit=req.limit,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class HitCheckRequest(BaseModel):
    lottery: str = "ssq"
    pool_main: List[int]
    pool_back: List[int]
    recent_n: int = 0


@app.post("/api/tools/hit-check")
def api_hit_check(req: HitCheckRequest):
    _ensure_lottery(req.lottery)
    draws = _ensure_data(req.lottery)
    try:
        return check_history_hits(
            lottery=req.lottery,
            pool_main=req.pool_main,
            pool_back=req.pool_back,
            draws=draws,
            recent_n=req.recent_n,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class UnpopularRequest(BaseModel):
    lottery: str = "ssq"
    main: List[int]
    back: List[int] = []


@app.post("/api/tools/unpopular")
def api_unpopular(req: UnpopularRequest):
    _ensure_lottery(req.lottery)
    draws = _ensure_data(req.lottery)
    latest_main = draws[-1]["main"] if draws else None
    return score_unpopular(req.lottery, req.main, req.back, latest_main)


class LockArenaRequest(BaseModel):
    lottery: str = "ssq"
    strategy_ids: Optional[List[str]] = None  # 为空则锁定全部 11 位选手


@app.post("/api/locks/lock-arena")
def api_lock_arena(req: LockArenaRequest):
    _ensure_lottery(req.lottery)
    draws = _ensure_data(req.lottery)
    arena = run_live_arena(req.lottery, draws, n_tickets=5)
    target_issue = arena["target_issue"]
    selected = set(req.strategy_ids) if req.strategy_ids else None

    locked_new = 0
    skipped = 0
    for c in arena["contestants"]:
        if selected is not None and c["id"] not in selected:
            continue
        ok = save_lock(
            lottery=req.lottery,
            target_issue=target_issue,
            strategy_id=c["id"],
            strategy_name=c["name"],
            group_name=c["group"],
            tickets=c["tickets"],
            pool_main=c["pool_main"],
            pool_back=c["pool_back"],
            rationale=c["rationale"],
        )
        if ok:
            locked_new += 1
        else:
            skipped += 1

    return {
        "lottery": req.lottery,
        "target_issue": target_issue,
        "locked_new": locked_new,
        "skipped_existing": skipped,
    }


@app.get("/api/locks")
def api_list_locks(lottery: str = Query("ssq"), limit: int = Query(100, ge=10, le=300)):
    _ensure_lottery(lottery)
    settle_pending_locks(lottery)
    return {"lottery": lottery, "locks": list_locks(lottery, limit=limit)}


@app.get("/api/evolution/status")
def api_evolution_status(lottery: str = Query("ssq")):
    _ensure_lottery(lottery)
    draws = _ensure_data(lottery)
    return get_evolution_status(lottery, draws)


class EvolutionRunRequest(BaseModel):
    lottery: str = "ssq"
    generations: int = Field(1, ge=1, le=5)
    train_periods: int = Field(90, ge=40, le=180)
    oos_periods: int = Field(60, ge=30, le=100)


@app.post("/api/evolution/run")
def api_evolution_run(req: EvolutionRunRequest):
    _ensure_lottery(req.lottery)
    draws = _ensure_data(req.lottery)
    try:
        res = run_evolution_step(
            lottery=req.lottery,
            draws=draws,
            generations_to_run=req.generations,
            train_periods=req.train_periods,
            oos_periods=req.oos_periods,
        )
        # 清空该彩种回测缓存，确保自进化冠军体立刻使用最新晋升基因
        for k in list(_BACKTEST_CACHE.keys()):
            if k.startswith(f"{req.lottery}:"):
                _BACKTEST_CACHE.pop(k, None)
        return res
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/evolution/reset")
def api_evolution_reset(lottery: str = Query("ssq")):
    _ensure_lottery(lottery)
    deleted = clear_evolution_history(lottery)
    for k in list(_BACKTEST_CACHE.keys()):
        if k.startswith(f"{lottery}:"):
            _BACKTEST_CACHE.pop(k, None)
    return {"lottery": lottery, "deleted": deleted}
