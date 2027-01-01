"""Save each new story (title + text) to Supabase table public.stories."""

from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger("kitab.supabase")


def story_body(payload: dict) -> str:
    body = (payload.get("full_text") or "").strip()
    if not body:
        parts = payload.get("parts") or []
        body = "\n\n".join(str(p).strip() for p in parts if p and str(p).strip()).strip()
    return body


def save_story(payload: dict) -> bool:
    """Insert one row; never raises so delivery keeps working."""
    url = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if not url or not key:
        log.info("supabase not configured; skip saving story")
        return False
    title = (payload.get("title") or "").strip() or "نادرة"
    content = story_body(payload)
    if not content:
        log.warning("empty story text; not saved to supabase")
        return False
    try:
        resp = httpx.post(
            f"{url}/rest/v1/stories",
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
            json={"title": title, "content": content},
            timeout=30,
        )
        if resp.status_code >= 300:
            log.error("supabase insert failed status=%s", resp.status_code)
            return False
        log.info("story saved to supabase title=%s", title[:80])
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("supabase insert error: %s", type(exc).__name__)
        return False
