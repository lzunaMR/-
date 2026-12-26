# backend/line_notify.py
import os
import httpx
from typing import Dict, Any

LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
LINE_USER_ID = os.getenv("LINE_USER_ID", "").strip()

def _enabled() -> bool:
    return bool(LINE_CHANNEL_ACCESS_TOKEN) and bool(LINE_USER_ID)

async def push_alert(result: Dict[str, Any]) -> None:
    """
    Push message to a single user (LINE_USER_ID).
    Called when alert_level is WARNING/ALARM.
    """
    if not _enabled():
        return

    level = result.get("alert_level", "NORMAL")
    score = result.get("final_score", None)
    label = result.get("final_label", "")
    dataset = result.get("dataset", "")
    visual_model = result.get("visual_model", "")

    title = "⚠️ 預警" if level == "WARNING" else "🚨 報警"
    text = (
        f"{title}\n"
        f"dataset={dataset} | model={visual_model}\n"
        f"label={label} | score={score:.4f}\n"
        f"job_id={result.get('job_id','')}"
    )

    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "to": LINE_USER_ID,
        "messages": [{"type": "text", "text": text}],
    }

    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
