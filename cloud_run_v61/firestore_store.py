"""
Firestore persistence layer for Meteo Vada Live (`Unified v6.1`).
Uses Google Cloud Firestore Native `(default)` database via Cloud Run ADC (zero key files).
"""
import os
import logging
from datetime import datetime, timezone
from google.cloud import firestore

logger = logging.getLogger("meteo_vada.firestore")

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT") or "meteo-vada-live-2027"
_client = None


def get_db() -> firestore.Client:
    global _client
    if _client is None:
        _client = firestore.Client(project=PROJECT_ID)
    return _client


def _sanitize(obj):
    """Convert numpy scalars/NaN into Firestore-safe JSON primitives."""
    import math
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    # numpy scalar fallback
    try:
        val = obj.item()
        return _sanitize(val)
    except Exception:
        return str(obj)


def load_day(date_str: str) -> dict:
    db = get_db()
    doc = db.collection("days").document(date_str).get()
    return doc.to_dict() if doc.exists else {}


def merge_day(date_str: str, patch: dict) -> None:
    db = get_db()
    payload = _sanitize(patch)
    payload["date"] = date_str
    payload["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.collection("days").document(date_str).set(payload, merge=True)


def save_forecast_snapshot(date_str: str, slot_key: str, snapshot: dict) -> None:
    """Save causal shadow-mode audit snapshot under days/{date}/snapshots/{slot_key}."""
    db = get_db()
    payload = _sanitize(snapshot)
    payload["saved_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.collection("days").document(date_str).collection("snapshots").document(slot_key).set(payload, merge=True)


def list_recent_dates(limit: int = 45) -> list[str]:
    db = get_db()
    docs = (
        db.collection("days")
        .order_by("date", direction=firestore.Query.DESCENDING)
        .limit(limit)
        .stream()
    )
    return [d.id for d in docs]


def append_diary_event(date_str: str, time_str: str, tag: str, text: str) -> None:
    """Append or update a chronological diary event for `date_str`."""
    day = load_day(date_str)
    diary = list(day.get("diary", []))
    entry = {"time": time_str, "tag": tag, "txt": text}
    # Replace existing entry with same (time, tag) or append
    replaced = False
    for idx, item in enumerate(diary):
        if item.get("time") == time_str and item.get("tag") == tag:
            diary[idx] = entry
            replaced = True
            break
    if not replaced:
        diary.append(entry)
    # Keep max 30 most recent diary entries per day
    diary = diary[-30:]
    merge_day(date_str, {"diary": diary})
