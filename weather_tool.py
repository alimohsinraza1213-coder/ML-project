"""
weather_tool.py - Weather Information Tool

Fetches current weather and forecasts using the OpenWeatherMap API.
Falls back to mock data if API key is not configured.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from backend.config import settings


WEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"

# Weather condition code descriptions
WEATHER_ICONS = {
    range(200, 300): "⛈️",   # Thunderstorm
    range(300, 400): "🌦️",   # Drizzle
    range(500, 600): "🌧️",   # Rain
    range(600, 700): "❄️",   # Snow
    range(700, 800): "🌫️",   # Atmosphere (fog, haze...)
    800: "☀️",               # Clear sky
    range(801, 900): "☁️",   # Clouds
}


def _get_weather_icon(code: int) -> str:
    if code == 800:
        return "☀️"
    for key, icon in WEATHER_ICONS.items():
        if isinstance(key, range) and code in key:
            return icon
    return "🌡️"


async def get_weather(
    location: str,
    units: str = "metric",
) -> Dict[str, Any]:
    """
    Fetch current weather for a location.

    Args:
        location: City name, e.g. "London" or "New York,US"
        units: "metric" (°C), "imperial" (°F), or "standard" (K)

    Returns:
        Weather data dict with temperature, conditions, humidity, etc.
    """
    if not settings.has_weather_key:
        logger.warning("Weather API key not configured – returning mock data.")
        return _mock_weather(location, units)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{WEATHER_BASE_URL}/weather",
                params={
                    "q": location,
                    "appid": settings.weather_api_key,
                    "units": units,
                },
            )
            response.raise_for_status()
            data = response.json()

        temp_unit = {"metric": "°C", "imperial": "°F", "standard": "K"}.get(units, "°C")
        code = data["weather"][0]["id"]

        result = {
            "location": f"{data['name']}, {data['sys']['country']}",
            "temperature": data["main"]["temp"],
            "feels_like": data["main"]["feels_like"],
            "temp_min": data["main"]["temp_min"],
            "temp_max": data["main"]["temp_max"],
            "humidity": data["main"]["humidity"],
            "pressure": data["main"]["pressure"],
            "description": data["weather"][0]["description"].title(),
            "icon": _get_weather_icon(code),
            "wind_speed": data["wind"]["speed"],
            "wind_direction": data["wind"].get("deg", 0),
            "visibility": data.get("visibility", 0) / 1000,  # km
            "temp_unit": temp_unit,
            "units": units,
            "error": None,
        }
        logger.info(f"Weather fetched for {location}: {result['temperature']}{temp_unit}")
        return result

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return {"error": f"Location '{location}' not found.", "location": location}
        return {"error": f"Weather API error: {e.response.status_code}", "location": location}
    except Exception as e:
        logger.error(f"Weather fetch error: {e}")
        return {"error": str(e), "location": location}


def _mock_weather(location: str, units: str = "metric") -> Dict[str, Any]:
    temp_unit = {"metric": "°C", "imperial": "°F", "standard": "K"}.get(units, "°C")
    return {
        "location": f"{location} (Mock Data)",
        "temperature": 22.5,
        "feels_like": 21.0,
        "temp_min": 18.0,
        "temp_max": 26.0,
        "humidity": 65,
        "pressure": 1013,
        "description": "Partly Cloudy",
        "icon": "⛅",
        "wind_speed": 5.2,
        "wind_direction": 180,
        "visibility": 10.0,
        "temp_unit": temp_unit,
        "units": units,
        "error": None,
        "mock": True,
    }


def format_weather_result(data: Dict[str, Any]) -> str:
    """Format weather data as a readable markdown string."""
    if data.get("error"):
        return f"❌ Weather error: {data['error']}"

    mock_note = " *(mock data – configure WEATHER_API_KEY)*" if data.get("mock") else ""
    unit = data["temp_unit"]
    return (
        f"{data['icon']} **Weather in {data['location']}**{mock_note}\n\n"
        f"- 🌡️ Temperature: **{data['temperature']}{unit}** "
        f"(feels like {data['feels_like']}{unit})\n"
        f"- 📊 Range: {data['temp_min']}{unit} – {data['temp_max']}{unit}\n"
        f"- 💧 Humidity: {data['humidity']}%\n"
        f"- 🌬️ Wind: {data['wind_speed']} m/s\n"
        f"- 👁️ Visibility: {data['visibility']:.1f} km\n"
        f"- ☁️ Conditions: {data['description']}\n"
    )
