"""飞书自定义机器人 Webhook 推送模块（支持交互卡片 + 可选加签）"""
import base64
import hashlib
import hmac
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_dotenv_if_needed() -> None:
    """轻量读取仓库根目录 .env（零第三方依赖），不覆盖已有环境变量"""
    if not _ENV_PATH.exists():
        return
    try:
        for raw_line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception as e:
        print(f"[Notify] 读取 .env 失败: {e}")


def _gen_sign(timestamp: str, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def send_feishu_card(
    title: str,
    elements: List[Dict[str, Any]],
    color: str = "indigo",
    webhook_url: Optional[str] = None,
    secret: Optional[str] = None,
) -> Dict[str, Any]:
    """发送飞书消息卡片；未配置 Webhook 时安全跳过并返回 skipped"""
    _load_dotenv_if_needed()
    url = (webhook_url or os.environ.get("FEISHU_WEBHOOK_URL", "")).strip()
    sec = (secret if secret is not None else os.environ.get("FEISHU_SECRET", "")).strip()
    if not url:
        print("[Notify] 未配置 FEISHU_WEBHOOK_URL，改为控制台预览：")
        print(f"=== {title} ===")
        for el in elements:
            text = el.get("text", {}).get("content", "") if isinstance(el.get("text"), dict) else ""
            if text:
                print(text)
        return {"ok": False, "skipped": True, "reason": "FEISHU_WEBHOOK_URL not set"}

    payload: Dict[str, Any] = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": color,
            },
            "elements": elements,
        },
    }
    if sec:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _gen_sign(ts, sec)

    with httpx.Client(timeout=15.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    ok = data.get("code", 0) == 0 and data.get("StatusCode", 0) == 0
    if not ok:
        print(f"[Notify] 飞书返回异常: {data}")
    return {"ok": ok, "skipped": False, "response": data}


def send_feishu_alert(
    title: str,
    lines: List[str],
    webhook_url: Optional[str] = None,
    secret: Optional[str] = None,
) -> Dict[str, Any]:
    """发送接口连接失败 / 异常提醒卡片"""
    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
        {"tag": "hr"},
        {
            "tag": "note",
            "elements": [
                {"tag": "plain_text", "content": "LottoLab 自动巡检 · 提醒你打开电脑手动同步一次"}
            ],
        },
    ]
    return send_feishu_card(
        title=title,
        elements=elements,
        color="orange",
        webhook_url=webhook_url,
        secret=secret,
    )
