"""SQLite 数据存储层：历史开奖、期前锁定记录、结算战绩"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "lottolab.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS draws (
                lottery TEXT NOT NULL,
                issue TEXT NOT NULL,
                draw_date TEXT NOT NULL,
                main_nums TEXT NOT NULL,
                back_nums TEXT NOT NULL,
                sales TEXT DEFAULT '',
                pool_money TEXT DEFAULT '',
                PRIMARY KEY (lottery, issue)
            );
            CREATE INDEX IF NOT EXISTS idx_draws_date ON draws(lottery, draw_date, issue);

            CREATE TABLE IF NOT EXISTS arena_locks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lottery TEXT NOT NULL,
                target_issue TEXT NOT NULL,
                strategy_id TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                group_name TEXT NOT NULL,
                tickets_json TEXT NOT NULL,
                pool_main_json TEXT NOT NULL,
                pool_back_json TEXT NOT NULL,
                rationale TEXT DEFAULT '',
                locked_at TEXT NOT NULL,
                settled INTEGER DEFAULT 0,
                actual_main_json TEXT DEFAULT '',
                actual_back_json TEXT DEFAULT '',
                best_prize_level INTEGER DEFAULT 0,
                best_prize_name TEXT DEFAULT '',
                total_prize INTEGER DEFAULT 0,
                total_cost INTEGER DEFAULT 0,
                pool_main_hits INTEGER DEFAULT 0,
                pool_back_hits INTEGER DEFAULT 0,
                UNIQUE(lottery, target_issue, strategy_id)
            );

            CREATE TABLE IF NOT EXISTS evolution_generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lottery TEXT NOT NULL,
                generation INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                parent_gen INTEGER DEFAULT 0,
                genome_json TEXT NOT NULL,
                train_score REAL NOT NULL,
                train_roi REAL NOT NULL,
                train_win_rate REAL NOT NULL,
                train_pool_hits REAL NOT NULL,
                oos_score REAL NOT NULL,
                oos_roi REAL NOT NULL,
                oos_win_rate REAL NOT NULL,
                oos_pool_hits REAL NOT NULL,
                oos_log_loss REAL NOT NULL,
                oos_p_value REAL NOT NULL,
                promoted INTEGER DEFAULT 0,
                notes TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_evo_lot_gen ON evolution_generations(lottery, generation);
            """
        )


def upsert_draws(records: List[Dict[str, Any]]) -> int:
    if not records:
        return 0
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT INTO draws (lottery, issue, draw_date, main_nums, back_nums, sales, pool_money)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lottery, issue) DO UPDATE SET
                draw_date=excluded.draw_date,
                main_nums=excluded.main_nums,
                back_nums=excluded.back_nums,
                sales=excluded.sales,
                pool_money=excluded.pool_money
            """,
            [
                (
                    r["lottery"],
                    str(r["issue"]),
                    str(r["draw_date"]),
                    json.dumps(r["main"]),
                    json.dumps(r["back"]),
                    str(r.get("sales", "")),
                    str(r.get("pool_money", "")),
                )
                for r in records
            ],
        )
    return len(records)


def load_draws(lottery: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """按时间正序 (旧 -> 新) 返回开奖列表"""
    with get_conn() as conn:
        if limit:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT lottery, issue, draw_date, main_nums, back_nums, sales, pool_money
                    FROM draws WHERE lottery = ?
                    ORDER BY draw_date DESC, issue DESC
                    LIMIT ?
                ) ORDER BY draw_date ASC, issue ASC
                """,
                (lottery, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT lottery, issue, draw_date, main_nums, back_nums, sales, pool_money
                FROM draws WHERE lottery = ?
                ORDER BY draw_date ASC, issue ASC
                """,
                (lottery,),
            ).fetchall()

    return [
        {
            "lottery": r["lottery"],
            "issue": r["issue"],
            "draw_date": r["draw_date"],
            "main": json.loads(r["main_nums"]),
            "back": json.loads(r["back_nums"]),
            "sales": r["sales"],
            "pool_money": r["pool_money"],
        }
        for r in rows
    ]


def count_draws(lottery: str) -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM draws WHERE lottery = ?", (lottery,)).fetchone()
        return int(row["c"]) if row else 0


def save_lock(
    lottery: str,
    target_issue: str,
    strategy_id: str,
    strategy_name: str,
    group_name: str,
    tickets: List[Dict[str, Any]],
    pool_main: List[int],
    pool_back: List[int],
    rationale: str,
) -> bool:
    """锁定一期预测（若同一期同一选手已锁定，则保持不可篡改返回 False）"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO arena_locks (
                lottery, target_issue, strategy_id, strategy_name, group_name,
                tickets_json, pool_main_json, pool_back_json, rationale,
                locked_at, total_cost
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lottery,
                str(target_issue),
                strategy_id,
                strategy_name,
                group_name,
                json.dumps(tickets, ensure_ascii=False),
                json.dumps(pool_main),
                json.dumps(pool_back),
                rationale,
                now_str,
                len(tickets) * 2,
            ),
        )
        return cur.rowcount > 0


def list_locks(lottery: str, limit: int = 100) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM arena_locks
            WHERE lottery = ?
            ORDER BY target_issue DESC, locked_at DESC
            LIMIT ?
            """,
            (lottery, limit),
        ).fetchall()
    out = []
    for r in rows:
        out.append(
            {
                "id": r["id"],
                "lottery": r["lottery"],
                "target_issue": r["target_issue"],
                "strategy_id": r["strategy_id"],
                "strategy_name": r["strategy_name"],
                "group_name": r["group_name"],
                "tickets": json.loads(r["tickets_json"]),
                "pool_main": json.loads(r["pool_main_json"]),
                "pool_back": json.loads(r["pool_back_json"]),
                "rationale": r["rationale"],
                "locked_at": r["locked_at"],
                "settled": bool(r["settled"]),
                "actual_main": json.loads(r["actual_main_json"]) if r["actual_main_json"] else [],
                "actual_back": json.loads(r["actual_back_json"]) if r["actual_back_json"] else [],
                "best_prize_level": r["best_prize_level"],
                "best_prize_name": r["best_prize_name"],
                "total_prize": r["total_prize"],
                "total_cost": r["total_cost"],
                "pool_main_hits": r["pool_main_hits"],
                "pool_back_hits": r["pool_back_hits"],
            }
        )
    return out


def settle_pending_locks(lottery: str) -> int:
    """用已入库的真实开奖结果自动结算待开奖的锁定记录"""
    from backend.config import evaluate_ticket

    draws = load_draws(lottery)
    draw_map = {str(d["issue"]): d for d in draws}
    settled_count = 0

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM arena_locks WHERE lottery = ? AND settled = 0",
            (lottery,),
        ).fetchall()
        for r in rows:
            issue = str(r["target_issue"])
            if issue not in draw_map:
                continue
            actual = draw_map[issue]
            tickets = json.loads(r["tickets_json"])
            pool_main = json.loads(r["pool_main_json"])
            pool_back = json.loads(r["pool_back_json"])

            total_prize = 0
            best_level = 99
            best_name = "未中奖"
            for t in tickets:
                lvl, name, prize = evaluate_ticket(
                    lottery, t["main"], t["back"], actual["main"], actual["back"]
                )
                total_prize += prize
                if lvl > 0 and lvl < best_level:
                    best_level = lvl
                    best_name = name
            if best_level == 99:
                best_level = 0

            pm_hits = len(set(pool_main) & set(actual["main"]))
            pb_hits = len(set(pool_back) & set(actual["back"]))

            conn.execute(
                """
                UPDATE arena_locks
                SET settled = 1,
                    actual_main_json = ?,
                    actual_back_json = ?,
                    best_prize_level = ?,
                    best_prize_name = ?,
                    total_prize = ?,
                    pool_main_hits = ?,
                    pool_back_hits = ?
                WHERE id = ?
                """,
                (
                    json.dumps(actual["main"]),
                    json.dumps(actual["back"]),
                    best_level,
                    best_name,
                    total_prize,
                    pm_hits,
                    pb_hits,
                    r["id"],
                ),
            )
            settled_count += 1
    return settled_count


def save_evolution_generation(rec: Dict[str, Any]) -> int:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO evolution_generations (
                lottery, generation, created_at, parent_gen, genome_json,
                train_score, train_roi, train_win_rate, train_pool_hits,
                oos_score, oos_roi, oos_win_rate, oos_pool_hits, oos_log_loss, oos_p_value,
                promoted, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["lottery"],
                int(rec["generation"]),
                now_str,
                int(rec.get("parent_gen", 0)),
                json.dumps(rec["genome"], ensure_ascii=False),
                float(rec["train_score"]),
                float(rec["train_roi"]),
                float(rec["train_win_rate"]),
                float(rec["train_pool_hits"]),
                float(rec["oos_score"]),
                float(rec["oos_roi"]),
                float(rec["oos_win_rate"]),
                float(rec["oos_pool_hits"]),
                float(rec["oos_log_loss"]),
                float(rec["oos_p_value"]),
                1 if rec.get("promoted") else 0,
                str(rec.get("notes", "")),
            ),
        )
        return int(cur.lastrowid)


def list_evolution_generations(lottery: str, limit: int = 50) -> List[Dict[str, Any]]:
    if not DB_PATH.exists():
        return []
    try:
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM evolution_generations
                WHERE lottery = ?
                ORDER BY generation ASC, id ASC
                LIMIT ?
                """,
                (lottery, limit),
            ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        {
            "id": r["id"],
            "lottery": r["lottery"],
            "generation": r["generation"],
            "created_at": r["created_at"],
            "parent_gen": r["parent_gen"],
            "genome": json.loads(r["genome_json"]),
            "train_score": r["train_score"],
            "train_roi": r["train_roi"],
            "train_win_rate": r["train_win_rate"],
            "train_pool_hits": r["train_pool_hits"],
            "oos_score": r["oos_score"],
            "oos_roi": r["oos_roi"],
            "oos_win_rate": r["oos_win_rate"],
            "oos_pool_hits": r["oos_pool_hits"],
            "oos_log_loss": r["oos_log_loss"],
            "oos_p_value": r["oos_p_value"],
            "promoted": bool(r["promoted"]),
            "notes": r["notes"],
        }
        for r in rows
    ]


def get_active_champion_genome(lottery: str) -> Optional[Dict[str, Any]]:
    """读取最近一次通过防过拟合守门员晋升的现役冠军基因"""
    if not DB_PATH.exists():
        return None
    try:
        with get_conn() as conn:
            row = conn.execute(
                """
                SELECT generation, genome_json, oos_roi, oos_win_rate, oos_pool_hits
                FROM evolution_generations
                WHERE lottery = ? AND promoted = 1
                ORDER BY generation DESC, id DESC
                LIMIT 1
                """,
                (lottery,),
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    return {
        "generation": row["generation"],
        "genome": json.loads(row["genome_json"]),
        "oos_roi": row["oos_roi"],
        "oos_win_rate": row["oos_win_rate"],
        "oos_pool_hits": row["oos_pool_hits"],
    }


def clear_evolution_history(lottery: str) -> int:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM evolution_generations WHERE lottery = ?", (lottery,))
        return cur.rowcount
