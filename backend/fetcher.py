"""真实历史开奖数据抓取模块：中国福彩网(双色球) & 中国体彩网(大乐透)"""
import re
from typing import Any, Dict, List

import httpx

from backend.database import settle_pending_locks, upsert_draws

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _clean_date(raw: str) -> str:
    m = re.search(r"\d{4}-\d{2}-\d{2}", raw or "")
    return m.group(0) if m else (raw or "")


def fetch_ssq(count: int = 500) -> List[Dict[str, Any]]:
    """从中国福彩网官方 API 拉取双色球历史开奖数据"""
    url = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
    headers = {
        "User-Agent": UA,
        "Referer": "https://www.cwl.gov.cn/ygkj/wqkjgg/ssq/",
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }
    page_size = 100
    pages = max(1, (count + page_size - 1) // page_size)
    records: List[Dict[str, Any]] = []

    with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
        for page in range(1, pages + 1):
            params = {
                "name": "ssq",
                "issueCount": "",
                "issueStart": "",
                "issueEnd": "",
                "dayStart": "",
                "dayEnd": "",
                "pageNo": str(page),
                "pageSize": str(page_size),
                "week": "",
                "systemType": "PC",
            }
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
            items = payload.get("result") or []
            if not items:
                break
            for item in items:
                red_str = item.get("red", "")
                blue_str = item.get("blue", "")
                if not red_str or not blue_str:
                    continue
                main_nums = sorted(int(x) for x in red_str.split(",") if x.strip())
                back_nums = [int(blue_str.strip())]
                if len(main_nums) != 6 or len(back_nums) != 1:
                    continue
                records.append(
                    {
                        "lottery": "ssq",
                        "issue": str(item.get("code", "")).strip(),
                        "draw_date": _clean_date(item.get("date", "")),
                        "main": main_nums,
                        "back": back_nums,
                        "sales": str(item.get("sales", "")),
                        "pool_money": str(item.get("poolmoney", "")),
                    }
                )
            if len(records) >= count:
                break
    return records[:count]


def fetch_dlt(count: int = 500) -> List[Dict[str, Any]]:
    """从中国体彩网官方 API 拉取超级大乐透历史开奖数据"""
    url = "https://webapi.sporttery.cn/gateway/lottery/getHistoryPageListV1.qry"
    headers = {
        "User-Agent": UA,
        "Referer": "https://www.lottery.gov.cn/",
        "Accept": "application/json, text/plain, */*",
    }
    page_size = 100
    pages = max(1, (count + page_size - 1) // page_size)
    records: List[Dict[str, Any]] = []

    with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
        for page in range(1, pages + 1):
            params = {
                "gameNo": "85",
                "provinceId": "0",
                "pageSize": str(page_size),
                "isVerify": "1",
                "pageNo": str(page),
            }
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
            value = payload.get("value") or {}
            items = value.get("list") or []
            if not items:
                break
            for item in items:
                res = (item.get("lotteryDrawResult") or "").strip()
                parts = [int(x) for x in res.split() if x.isdigit()]
                if len(parts) != 7:
                    continue
                main_nums = sorted(parts[:5])
                back_nums = sorted(parts[5:7])
                records.append(
                    {
                        "lottery": "dlt",
                        "issue": str(item.get("lotteryDrawNum", "")).strip(),
                        "draw_date": _clean_date(item.get("lotteryDrawTime", "")),
                        "main": main_nums,
                        "back": back_nums,
                        "sales": str(item.get("totalSaleAmount", "")).replace(",", ""),
                        "pool_money": str(item.get("poolBalanceAfterdraw", "")).replace(",", ""),
                    }
                )
            if len(records) >= count:
                break
    return records[:count]


def sync_lottery(lottery: str, count: int = 500) -> Dict[str, Any]:
    """同步指定彩种并自动结算待开奖的期前锁定记录"""
    if lottery == "ssq":
        records = fetch_ssq(count)
    elif lottery == "dlt":
        records = fetch_dlt(count)
    else:
        raise ValueError(f"Unsupported lottery: {lottery}")
    saved = upsert_draws(records)
    settled = settle_pending_locks(lottery)
    return {
        "lottery": lottery,
        "fetched": len(records),
        "saved": saved,
        "settled_locks": settled,
        "latest_issue": records[0]["issue"] if records else None,
        "latest_date": records[0]["draw_date"] if records else None,
    }


def predict_next_issue(lottery: str, latest_issue: str) -> str:
    """推算下一期期号（纯展示/期前锁定使用）"""
    if not latest_issue or not latest_issue.isdigit():
        return "NEXT"
    return str(int(latest_issue) + 1).zfill(len(latest_issue))
