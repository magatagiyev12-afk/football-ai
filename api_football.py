"""Optional API-Football integration. Keep the API key in Streamlit secrets."""
import json
import requests
import streamlit as st

BASE_URL = "https://v3.football.api-sports.io"

class FootballAPIError(RuntimeError):
    pass

@st.cache_data(ttl=300, show_spinner=False)
def _get_cached(endpoint: str, params_json: str, api_key: str):
    response = requests.get(
        f"{BASE_URL}/{endpoint.lstrip('/')}",
        headers={"x-apisports-key": api_key},
        params=json.loads(params_json),
        timeout=20,
    )
    if response.status_code in (401, 403):
        raise FootballAPIError("API açarı yanlışdır və ya bu məlumat planınızda aktiv deyil.")
    if response.status_code == 429:
        raise FootballAPIError("API sorğu limiti dolub. Bir qədər sonra yenidən yoxlayın.")
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise FootballAPIError(str(payload["errors"]))
    return payload

def get_data(endpoint: str, params: dict, api_key: str):
    if not api_key or not api_key.strip():
        raise FootballAPIError("API açarı daxil edilməyib.")
    return _get_cached(endpoint, json.dumps(params, sort_keys=True), api_key.strip())

def fixtures_by_date(day, api_key: str):
    return get_data("fixtures", {"date": str(day), "timezone": "Asia/Baku"}, api_key).get("response", [])

def standings(league_id: int, season: int, api_key: str):
    return get_data("standings", {"league": league_id, "season": season}, api_key).get("response", [])

def lineups(fixture_id: int, api_key: str):
    return get_data("fixtures/lineups", {"fixture": fixture_id}, api_key).get("response", [])

def injuries(fixture_id: int, api_key: str):
    return get_data("injuries", {"fixture": fixture_id}, api_key).get("response", [])

def odds(fixture_id: int, api_key: str):
    return get_data("odds", {"fixture": fixture_id}, api_key).get("response", [])
