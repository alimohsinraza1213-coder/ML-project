"""
time_tool.py - Current Date & Time Tool

Provides current date/time in various formats and timezone conversions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
import time

from loguru import logger


def get_current_time(timezone_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Return current date and time information.

    Args:
        timezone_name: Optional timezone abbreviation (e.g. "UTC", "EST", "PST").
                       Falls back to system local time if not provided.

    Returns:
        Dict with formatted datetime strings.
    """
    try:
        now_utc = datetime.now(tz=timezone.utc)
        now_local = datetime.now()

        result = {
            "utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "local": now_local.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now_local.strftime("%A, %B %d, %Y"),
            "time": now_local.strftime("%I:%M:%S %p"),
            "time_24h": now_local.strftime("%H:%M:%S"),
            "unix_timestamp": int(time.time()),
            "iso_8601": now_utc.isoformat(),
            "year": now_local.year,
            "month": now_local.month,
            "day": now_local.day,
            "hour": now_local.hour,
            "minute": now_local.minute,
            "weekday": now_local.strftime("%A"),
            "week_number": now_local.isocalendar()[1],
            "day_of_year": now_local.timetuple().tm_yday,
            "error": None,
        }

        logger.debug(f"Time requested: {result['utc']}")
        return result

    except Exception as e:
        logger.error(f"Time tool error: {e}")
        return {"error": str(e)}


def format_time_result(data: Dict[str, Any]) -> str:
    """Format time result as a human-readable string."""
    if data.get("error"):
        return f"❌ Time error: {data['error']}"
    return (
        f"🕐 **Current Date & Time**\n\n"
        f"- 📅 Date: **{data['date']}** (Week {data['week_number']})\n"
        f"- 🕐 Local Time: **{data['time']}**\n"
        f"- 🌐 UTC: {data['utc']}\n"
        f"- 🏷️ ISO 8601: `{data['iso_8601']}`\n"
        f"- #️⃣ Unix Timestamp: `{data['unix_timestamp']}`\n"
        f"- 📆 Day {data['day_of_year']} of {data['year']}\n"
    )
