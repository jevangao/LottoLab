"""v4.0 真实大模型选手（兼容 OpenAI Chat Completions 格式：DeepSeek / Gemini OpenAI 兼容 / GPT 等）
- 未配置 LLM_API_KEY 时安全跳过，不影响主流程与离线 CI；
- 配置后按 (lottery, target_issue) 本地 JSON 缓存，每期仅调用 1 次省钱提速；
- 强制输出严格 JSON 5 注单式 + 一句简洁理由，并参与真实未来期前锁定对账 PK！
"""
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend.config import LOTTERIES
from backend.notify import _load_dotenv_if_needed
from backend.postprocess import score_unpopular

CACHE_PATH = Path(__file__).resolve().parent.parent / "ledger" / "llm_cache.json"


def get_llm_status() -> Dict[str, Any]:
    _load_dotenv_if_needed()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/")
    model = os.environ.get("LLM_MODEL", "deepseek-chat").strip()
    return {
        "configured": bool(api_key),
        "base_url": base_url,
        "model": model,
    }


def _load_cache() -> Dict[str, Any]:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = text.strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def predict_with_llm(
    lottery: str,
    target_issue: str,
    draws: List[Dict[str, Any]],
    n_tickets: int = 5,
    force: bool = False,
) -> Dict[str, Any]:
    """调用真实大模型为目标期号独立交卷（未配置密钥时返回 configured=False）"""
    status = get_llm_status()
    if not status["configured"]:
        return {
            "id": "real_llm",
            "name": "真实大模型选手",
            "group": "AI大模型",
            "configured": False,
            "ok": False,
            "model": status["model"],
            "rationale": "尚未配置 LLM_API_KEY（在 .env 中填入即可让真实大模型与 19 派同台真盘 PK）。",
            "tickets": [],
        }

    cache_key = f"{lottery}:{target_issue}:{status['model']}"
    cache = _load_cache()
    if not force and cache_key in cache:
        return cache[cache_key]

    cfg = LOTTERIES[lottery]
    recent = draws[-15:]
    history_lines = [
        f"{d['issue']}({d['draw_date']}): {' '.join(f'{x:02d}' for x in d['main'])} + {' '.join(f'{x:02d}' for x in d['back'])}"
        for d in recent
    ]
    prompt = (
        f"你正在参加一个透明公开的{cfg.name}科学选号竞技场，目标是下一期（第 {target_issue} 期）。\n"
        f"规则：主区从 {cfg.main_min:02d}-{cfg.main_max:02d} 选 {cfg.main_count} 个不重复升序整数；"
        f"后区从 {cfg.back_min:02d}-{cfg.back_max:02d} 选 {cfg.back_count} 个不重复升序整数。\n"
        f"请参考以下最近 15 期真实开奖：\n" + "\n".join(history_lines) + "\n\n"
        f"请给出 {n_tickets} 注尽量分散覆盖、避开生日扎堆和等差规律的组合，并给出不超过 45 字的一句话理由。\n"
        f'严格只返回 JSON 对象，不要 markdown 代码块，格式：'
        f'{{"rationale":"...","tickets":[{{"main":[1,2,...],"back":[3]}}...]}}'
    )

    api_key = os.environ["LLM_API_KEY"].strip()
    url = f"{status['base_url']}/chat/completions"
    payload = {
        "model": status["model"],
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": "你是一个严格输出合法 JSON 的彩票数据分析参赛选手，不夸大预测能力。"},
            {"role": "user", "content": prompt},
        ],
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed = _parse_json_object(content)
        if not parsed or "tickets" not in parsed:
            raise ValueError("大模型返回内容无法解析为预期 JSON")

        latest_main = draws[-1]["main"] if draws else None
        valid_tickets = []
        for tk in parsed["tickets"]:
            m = sorted({int(x) for x in tk.get("main", []) if cfg.main_min <= int(x) <= cfg.main_max})
            b = sorted({int(x) for x in tk.get("back", []) if cfg.back_min <= int(x) <= cfg.back_max})
            if len(m) != cfg.main_count or len(b) != cfg.back_count:
                continue
            u = score_unpopular(lottery, m, b, latest_main)
            valid_tickets.append(
                {
                    "main": m,
                    "back": b,
                    "unpopular_score": u["score"],
                    "unpopular_level": u["level"],
                    "sum": u["sum"],
                    "span": u["span"],
                    "ac": u["ac"],
                    "reasons": u["reasons"],
                }
            )
            if len(valid_tickets) >= n_tickets:
                break

        if not valid_tickets:
            raise ValueError("大模型返回的号码不符合彩种规则")

        result = {
            "id": "real_llm",
            "name": f"大模型 · {status['model']}",
            "group": "AI大模型",
            "configured": True,
            "ok": True,
            "model": status["model"],
            "rationale": str(parsed.get("rationale", "大模型独立交卷")).strip()[:120],
            "tickets": valid_tickets,
            "avg_unpopular": round(sum(t["unpopular_score"] for t in valid_tickets) / len(valid_tickets), 1),
        }
        cache[cache_key] = result
        _save_cache(cache)
        return result
    except Exception as e:
        return {
            "id": "real_llm",
            "name": f"大模型 · {status['model']}",
            "group": "AI大模型",
            "configured": True,
            "ok": False,
            "model": status["model"],
            "rationale": f"调用大模型失败：{type(e).__name__}: {e}",
            "tickets": [],
        }
