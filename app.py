import io
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import streamlit as st
from football_ai_model import train_models, fixture_features, team_summary

@st.cache_resource(show_spinner=False)
def cached_training(file_bytes):
    raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Bütün oyunlar")
    return train_models(raw)

@st.cache_data(ttl=3600, show_spinner=False)
def get_weather(city, match_day):
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=12,
    )
    geo.raise_for_status()
    places = geo.json().get("results", [])
    if not places:
        return {"error": "Şəhər tapılmadı. Şəhərin adını ingiliscə yazmağa çalış."}
    place = places[0]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
            "timezone": "auto", "forecast_days": 16,
        },
        timeout=12,
    )
    forecast.raise_for_status()
    data = forecast.json().get("daily", {})
    days = data.get("time", [])
    if match_day.isoformat() not in days:
        return {"error": "Bu tarix üçün proqnoz hələ əlçatan deyil (hava xidməti maksimum 16 gün irəli baxır)."}
    i = days.index(match_day.isoformat())
    code = int(data["weather_code"][i])
    if code == 0: desc = "Açıq, günəşli"
    elif code in (1, 2, 3): desc = "Az buludlu / buludlu"
    elif code in (45, 48): desc = "Dumanlı"
    elif code in (51, 53, 55, 56, 57): desc = "Çiskin"
    elif code in (61, 63, 65, 66, 67, 80, 81, 82): desc = "Yağışlı"
    elif code in (71, 73, 75, 77, 85, 86): desc = "Qarlı"
    elif code in (95, 96, 99): desc = "Tufan ehtimalı"
    else: desc = "Dəyişkən hava"
    return {
        "place": f'{place.get("name", city)}, {place.get("country", "")}',
        "description": desc,
        "min": data["temperature_2m_min"][i],
        "max": data["temperature_2m_max"][i],
        "rain": data["precipitation_probability_max"][i],
        "wind": data["wind_speed_10m_max"][i],
    }


API_FOOTBALL_BASE = "https://v3.football.api-sports.io"

def api_football_request(endpoint, params):
    api_key = st.secrets.get("API_FOOTBALL_KEY", "")
    if not api_key:
        return None, "API açarı Streamlit Secrets-də tapılmadı."
    try:
        response = requests.get(
            f"{API_FOOTBALL_BASE}/{endpoint}",
            headers={"x-apisports-key": api_key},
            params=params,
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("errors"):
            return None, str(payload["errors"])
        return payload.get("response", []), None
    except requests.RequestException as exc:
        return None, f"API bağlantı xətası: {exc}"
    except ValueError:
        return None, "API düzgün cavab qaytarmadı."

@st.cache_data(ttl=1800, show_spinner=False)
def find_api_fixture(match_day, home_name, away_name):
    rows, error = api_football_request(
        "fixtures",
        {"date": match_day.isoformat(), "timezone": "Asia/Baku"},
    )
    if error:
        return None, error
    def clean_name(value):
        import unicodedata
        value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
        return "".join(ch.lower() for ch in value if ch.isalnum())
    home_key, away_key = clean_name(home_name), clean_name(away_name)
    for item in rows or []:
        teams = item.get("teams", {})
        api_home = clean_name(teams.get("home", {}).get("name", ""))
        api_away = clean_name(teams.get("away", {}).get("name", ""))
        home_match = home_key == api_home or home_key in api_home or api_home in home_key
        away_match = away_key == api_away or away_key in api_away or api_away in away_key
        if home_match and away_match:
            return item, None
    return None, None

@st.cache_data(ttl=900, show_spinner=False)
def get_api_lineups(fixture_id):
    return api_football_request("fixtures/lineups", {"fixture": int(fixture_id)})

@st.cache_data(ttl=21600, show_spinner=False)
def get_api_team_players(team_id, season):
    return api_football_request("players", {"team": int(team_id), "season": int(season), "page": 1})


@st.cache_data(ttl=600, show_spinner=False)
def get_today_fixtures(day_text):
    return api_football_request(
        "fixtures",
        {"date": day_text, "timezone": "Asia/Baku"},
    )

@st.cache_data(ttl=60, show_spinner=False)
def get_live_fixtures():
    return api_football_request("fixtures", {"live": "all", "timezone": "Asia/Baku"})

def show_live_scores():
    now_baku = datetime.now(ZoneInfo("Asia/Baku"))
    st.markdown("## 🔴 Canlı oyunlar")
    st.caption("Hazırda davam edən matçlar · Hesab və oyun hadisələri")
    if not st.secrets.get("API_FOOTBALL_KEY", ""):
        st.info("Canlı hesabları göstərmək üçün API açarı qoşulmalıdır.")
        return
    if st.button("🔄 Canlı nəticələri yenilə", type="primary"):
        get_live_fixtures.clear()
    with st.spinner("Canlı matçlar yoxlanılır..."):
        fixtures, error = get_live_fixtures()
    if error:
        st.warning(f"Canlı məlumat alınmadı: {error}")
        return
    if not fixtures:
        st.info("Hazırda API əhatəsində canlı oyun yoxdur. Bir az sonra yenilə.")
        return
    for item in fixtures:
        fixture = item.get("fixture", {})
        league = item.get("league", {})
        teams = item.get("teams", {})
        goals = item.get("goals", {})
        status = fixture.get("status", {})
        home = teams.get("home", {}).get("name", "Ev sahibi")
        away = teams.get("away", {}).get("name", "Qonaq")
        home_goals = goals.get("home") if goals.get("home") is not None else 0
        away_goals = goals.get("away") if goals.get("away") is not None else 0
        elapsed = status.get("elapsed")
        minute = f"{elapsed}'" if elapsed is not None else status.get("short", "CANLI")
        st.markdown(
            f"""
            <div style="background:linear-gradient(110deg,#10243a,#151d36);border:1px solid #31516d;
            border-radius:14px;padding:15px 18px;margin:10px 0;">
              <div style="color:#9db4cc;font-size:.78rem;margin-bottom:8px;">{league.get("name","Liqa")} ·
              <span style="color:#ff6b78;font-weight:800;">● CANLI {minute}</span></div>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;color:#f4f8ff;font-weight:700;">
                <span>{home}</span><span style="font-size:1.35rem;color:#4de7ff;white-space:nowrap;">{home_goals} : {away_goals}</span><span>{away}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        events = item.get("events") or []
        if events:
            event_lines = []
            for event in events:
                elapsed_event = event.get("time", {}).get("elapsed", "")
                team_name = event.get("team", {}).get("name", "")
                player = event.get("player", {}).get("name", "")
                detail = event.get("detail", "")
                event_lines.append(f"{elapsed_event}' · {detail} · {player} ({team_name})")
            with st.expander("⚽ Matç hadisələri"):
                for event_line in event_lines:
                    st.write(event_line)
    st.caption(f"Son yoxlama: {now_baku.strftime('%H:%M:%S')} · Canlı məlumat API-Football-dan gəlir.")

def show_today_fixtures():
    today_baku = datetime.now(ZoneInfo("Asia/Baku")).date()
    st.markdown("## 📅 Günün oyunları")
    st.caption(f"{today_baku.strftime('%d.%m.%Y')} · Bakı vaxtı ilə")
    if not st.secrets.get("API_FOOTBALL_KEY", ""):
        st.info("Günün oyunlarını göstərmək üçün API açarı qoşulmalıdır.")
        return
    with st.spinner("Oyunlar yüklənir..."):
        fixtures, error = get_today_fixtures(today_baku.isoformat())
    if error:
        st.warning(f"Oyun siyahısı yüklənmədi: {error}")
        return
    if not fixtures:
        st.info("Bu gün üçün oyun tapılmadı.")
        return

    import html
    for item in fixtures:
        fixture = item.get("fixture", {})
        teams = item.get("teams", {})
        league = item.get("league", {})
        goals = item.get("goals", {})
        status = fixture.get("status", {})
        kickoff = fixture.get("date", "")
        try:
            kickoff_label = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).astimezone(ZoneInfo("Asia/Baku")).strftime("%H:%M")
        except (ValueError, TypeError, AttributeError):
            kickoff_label = "--:--"

        short_status = status.get("short", "")
        if short_status in ("1H", "HT", "2H", "ET", "P", "LIVE", "BT"):
            status_label, status_color = "● CANLI", "#ff6878"
        elif short_status in ("FT", "AET", "PEN"):
            status_label, status_color = "TAMAMLANIB", "#91a4bb"
        else:
            status_label, status_color = "GÖZLƏNİLİR", "#4de7ff"

        home_name = html.escape(str(teams.get("home", {}).get("name", "Ev sahibi")))
        away_name = html.escape(str(teams.get("away", {}).get("name", "Qonaq")))
        league_name = html.escape(str(league.get("name", "Liqa")))
        home_score = goals.get("home")
        away_score = goals.get("away")
        score = f"{home_score if home_score is not None else '–'} : {away_score if away_score is not None else '–'}"

        st.markdown(
            f"""
            <div style="background:linear-gradient(115deg,#101e31 0%,#14243b 55%,#171d38 100%);
              border:1px solid #2c4966;border-radius:15px;padding:14px 18px;margin:10px 0;
              box-shadow:0 5px 18px rgba(0,0,0,.14);">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;
                flex-wrap:wrap;margin-bottom:13px;">
                <span style="color:#a9bfd6;font-size:.82rem;font-weight:600;">{league_name}</span>
                <span style="color:{status_color};font-size:.73rem;font-weight:800;letter-spacing:.06em;">
                  {status_label} · {kickoff_label}
                </span>
              </div>
              <div style="display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);
                align-items:center;gap:12px;">
                <div style="color:#f1f6fd;font-size:1rem;font-weight:700;text-align:left;
                  overflow-wrap:anywhere;">{home_name}</div>
                <div style="color:#ffffff;background:#0a1423;border:1px solid #31516f;
                  border-radius:10px;padding:7px 13px;font-size:1.15rem;font-weight:800;
                  white-space:nowrap;min-width:76px;text-align:center;">{score}</div>
                <div style="color:#f1f6fd;font-size:1rem;font-weight:700;text-align:right;
                  overflow-wrap:anywhere;">{away_name}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption("Məlumat API-Football mənbəyindən gəlir. Canlı hesablar və oyun statusları API əhatəsindən asılıdır.")

def show_api_match_details(match_day, home_name, away_name):
    st.markdown("## 👥 Rəsmi heyət və qolçu analizi")
    if "API_FOOTBALL_KEY" not in st.secrets:
        st.info("API açarı qoşulmayıb. Streamlit Settings → Secrets bölməsində API_FOOTBALL_KEY əlavə et.")
        return
    with st.spinner("API-Football-dan oyun, heyət və oyunçu statistikaları alınır..."):
        fixture, error = find_api_fixture(match_day, home_name, away_name)
    if error:
        st.warning(f"Matç məlumatı alınmadı: {error}")
        return
    if not fixture:
        st.info("Bu tarixdə seçilən komandaların oyunu API bazasında tapılmadı. Komanda adları və ya liqa əhatəsi fərqli ola bilər.")
        return

    fixture_info = fixture.get("fixture", {})
    fixture_id = fixture_info.get("id")
    status = fixture_info.get("status", {}).get("long", "Naməlum")
    kickoff = fixture_info.get("date", "")
    venue = fixture_info.get("venue", {}).get("name") or "Məlumat yoxdur"
    st.caption(f"API matçı: {kickoff.replace('T', ' ')} · {venue} · Status: {status}")

    lineups, lineup_error = get_api_lineups(fixture_id)
    lineup_by_team = {}
    if lineup_error:
        st.warning(f"Heyət məlumatı alınmadı: {lineup_error}")
    elif not lineups:
        st.info("Rəsmi heyətlər hələ açıqlanmayıb və ya bu liqa üçün heyət məlumatı mövcud deyil. Heyətlər adətən oyuna 20–40 dəqiqə qalmış görünür.")
    else:
        for lineup in lineups:
            team_info = lineup.get("team", {})
            team_name = team_info.get("name", "Komanda")
            lineup_by_team[str(team_info.get("id"))] = lineup
            st.markdown(f"### {team_name} · {lineup.get('formation') or 'Düzülüş yoxdur'}")
            starters = [p.get("player", {}) for p in lineup.get("startXI", [])]
            bench = [p.get("player", {}) for p in lineup.get("substitutes", [])]
            left, right = st.columns(2)
            with left:
                st.markdown("**Start heyəti**")
                if starters:
                    st.write("\n".join(
                        f"{i}. {p.get('name', 'Naməlum')} — {p.get('pos', '-')}"
                        for i, p in enumerate(starters, 1)
                    ))
                else:
                    st.write("Məlumat yoxdur.")
            with right:
                st.markdown("**Ehtiyat oyunçular**")
                if bench:
                    st.write("\n".join(
                        f"{i}. {p.get('name', 'Naməlum')}"
                        for i, p in enumerate(bench, 1)
                    ))
                else:
                    st.write("Məlumat yoxdur.")

    season = match_day.year if match_day.month >= 7 else match_day.year - 1
    fixture_teams = fixture.get("teams", {})
    scorer_candidates = []
    for side in ("home", "away"):
        team = fixture_teams.get(side, {})
        team_id = team.get("id")
        team_name = team.get("name", side)
        if not team_id:
            continue
        players, player_error = get_api_team_players(team_id, season)
        if player_error:
            st.warning(f"{team_name} oyunçu statistikası alınmadı: {player_error}")
            continue
        allowed_ids = None
        lineup = lineup_by_team.get(str(team_id))
        if lineup:
            allowed_ids = {
                p.get("player", {}).get("id")
                for p in lineup.get("startXI", [])
            }
        for entry in players or []:
            player = entry.get("player", {})
            stats_list = entry.get("statistics", [])
            if not stats_list:
                continue
            stats = stats_list[0]
            if allowed_ids is not None and player.get("id") not in allowed_ids:
                continue
            goals = stats.get("goals", {}).get("total") or 0
            appearances = stats.get("games", {}).get("appearences") or 0
            minutes = stats.get("games", {}).get("minutes") or 0
            if appearances <= 0:
                continue
            per90 = (goals * 90 / minutes) if minutes > 0 else 0
            scorer_candidates.append({
                "Oyunçu": player.get("name", "Naməlum"),
                "Komanda": team_name,
                "Qol": goals,
                "Oyun": appearances,
                "Dəqiqə": minutes,
                "Qol / 90 dəq.": round(per90, 2),
            })

    st.markdown("### ⚽ Ən real qolçu namizədləri")
    if scorer_candidates:
        scorer_candidates.sort(
            key=lambda x: (x["Qol / 90 dəq."] if x["Dəqiqə"] >= 300 else 0, x["Qol"], x["Oyun"]),
            reverse=True,
        )
        st.dataframe(pd.DataFrame(scorer_candidates[:5]), hide_index=True, use_container_width=True)
        best = scorer_candidates[0]
        st.success(f"Statistikaya görə əsas qolçu namizədi: **{best['Oyunçu']} ({best['Komanda']})**")
        st.caption("Namizəd mövsümün qol, oyun və dəqiqə göstəricilərinə əsasən seçilir. Bu, qol vurma faizi deyil və zəmanət vermir.")
    else:
        st.info("Bu matç üçün müqayisə edilə bilən oyunçu statistikası tapılmadı. Rəsmi heyət yoxdursa, heyət açıqlanandan sonra yenidən yoxla.")


# İstifadəçi hesabları: Supabase Auth
def require_login():
    supabase_url = st.secrets.get("SUPABASE_URL", "").rstrip("/")
    supabase_key = st.secrets.get("SUPABASE_ANON_KEY", "")
    if not supabase_url or not supabase_key:
        st.title("🔐 Football AI — Hesab sistemi")
        st.warning("Qeydiyyat sistemini aktivləşdirmək üçün sayt sahibinin Supabase bağlantısını əlavə etməsi lazımdır.")
        st.markdown("Bu mərhələdə saytın analitika bölməsi qorunur. Supabase layihəsi yaradıldıqdan sonra **SUPABASE_URL** və **SUPABASE_ANON_KEY** Streamlit Secrets-ə əlavə edilməlidir.")
        st.stop()

    if "fa_access_token" not in st.session_state:
        st.session_state.fa_access_token = ""
    if "fa_user_email" not in st.session_state:
        st.session_state.fa_user_email = ""

    if st.session_state.fa_access_token:
        headers = {"apikey": supabase_key, "Authorization": f"Bearer {st.session_state.fa_access_token}"}
        try:
            check = requests.get(f"{supabase_url}/auth/v1/user", headers=headers, timeout=12)
            if check.status_code == 200:
                user = check.json()
                st.session_state.fa_user_email = user.get("email", st.session_state.fa_user_email)
                with st.sidebar:
                    st.success(f"👤 {st.session_state.fa_user_email}")
                    if st.button("Çıxış et", use_container_width=True):
                        try:
                            requests.post(f"{supabase_url}/auth/v1/logout", headers=headers, timeout=10)
                        except requests.RequestException:
                            pass
                        st.session_state.fa_access_token = ""
                        st.session_state.fa_user_email = ""
                        st.rerun()
                return
            st.session_state.fa_access_token = ""
            st.session_state.fa_user_email = ""
        except requests.RequestException:
            st.error("Hesab yoxlanarkən bağlantı xətası oldu. İnternet bağlantısını yoxlayıb səhifəni yenilə.")
            st.stop()

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;600;700;800&family=DM+Sans:wght@400;500;600;700;800&display=swap');
    .stApp { background:radial-gradient(ellipse at 50% -15%,#142c50 0%,#090d19 48%,#070a12 100%); }
    .block-container { max-width:1080px; padding-top:3rem; }
    .hero { padding:2.6rem 2.3rem; border:1px solid #285b79; border-radius:24px; background:linear-gradient(125deg,rgba(10,36,57,.98),rgba(19,19,49,.96) 58%,rgba(8,35,42,.98)); margin-bottom:1.4rem; box-shadow:0 0 45px rgba(0,210,255,.12),inset 0 0 35px rgba(67,112,255,.08); text-align:center; }
    .hero-kicker { color:#4de7ff; font-size:.72rem; font-weight:800; letter-spacing:.24em; text-transform:uppercase; }
    .hero h1 { font-family:'Orbitron',sans-serif; font-size:clamp(2.5rem,7vw,4.4rem); line-height:1.1; margin:.7rem 0; color:#f3fbff; font-weight:800; text-shadow:0 0 24px rgba(0,218,255,.35); }
    .hero p { color:#b9cce2; margin:0 auto; max-width:650px; font-size:1rem; }
    .hero-tags { display:flex; justify-content:center; gap:.55rem; flex-wrap:wrap; margin-top:1.4rem; }
    .hero-tags span { color:#bff8ff; border:1px solid #24627b; background:rgba(8,35,54,.72); padding:.42rem .85rem; border-radius:30px; font-size:.76rem; }
    [data-testid="stTabs"] [role="tablist"] { justify-content:center; gap:.7rem; border-bottom:1px solid #203d57; }
    [data-testid="stTabs"] button[role="tab"] { color:#b9cce2; font-weight:700; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:#4de7ff; border-bottom-color:#4de7ff; }
    [data-testid="stTextInput"] input,
    [data-testid="stTextInput"] input:focus {
      background:#101a2b;
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
      caret-color:#4de7ff;
      border-color:#28506d;
      border-radius:11px;
    }
    [data-testid="stTextInput"] input::placeholder { color:#8298b2 !important; opacity:1; }
    [data-testid="stTextInput"] input:-webkit-autofill,
    [data-testid="stTextInput"] input:-webkit-autofill:hover,
    [data-testid="stTextInput"] input:-webkit-autofill:focus {
      -webkit-text-fill-color:#ffffff !important;
      -webkit-box-shadow:0 0 0 1000px #101a2b inset !important;
      caret-color:#4de7ff;
    }
    .stButton > button[kind="primary"],button[kind="primaryFormSubmit"] { background:linear-gradient(100deg,#087da8,#5754d9); color:white; border:1px solid #38dfff; border-radius:12px; min-height:3rem; font-weight:800; box-shadow:0 0 20px rgba(25,190,255,.16); }
    div[data-testid="stAlert"] { border-radius:13px; }
    </style>
    <div class="hero">
      <div class="hero-kicker">Next-generation football intelligence</div>
      <h1>TRON AI</h1>
      <p>Futbolun gələcəyini statistik zəka ilə kəşf et. Matç analizi, komanda forması və AI proqnozları — bir platformada.</p>
      <div class="hero-tags"><span>✦ AI POWERED</span><span>⚡ ELITE ANALYTICS</span><span>◈ MATCH INTELLIGENCE</span></div>
    </div>
    """, unsafe_allow_html=True)
    login_tab, signup_tab = st.tabs(["🔑 Daxil ol", "✨ Qeydiyyat"])
    def auth_request(path, payload):
        try:
            response = requests.post(
                f"{supabase_url}/auth/v1/{path}",
                headers={"apikey": supabase_key, "Content-Type": "application/json"},
                json=payload,
                timeout=15,
            )
            data = response.json() if response.content else {}
            if response.ok:
                token = data.get("access_token")
                if token:
                    st.session_state.fa_access_token = token
                    st.session_state.fa_user_email = data.get("user", {}).get("email", payload.get("email", ""))
                    st.success("Uğurla daxil oldun!")
                    st.rerun()
                if data.get("user"):
                    st.success("Qeydiyyat tamamlandı. E-poçtuna təsdiq linki göndərilib. Təsdiqdən sonra daxil ol.")
                else:
                    st.info("Sorğu qəbul edildi. E-poçtunu yoxla.")
            else:
                message = data.get("msg") or data.get("message") or data.get("error_description") or "Sorğu alınmadı."
                st.error(str(message))
        except requests.RequestException:
            st.error("Serverə qoşulmaq mümkün olmadı. Bir az sonra yenidən yoxla.")

    with login_tab:
        with st.form("fa_login_form"):
            email = st.text_input("E-poçt", key="fa_login_email")
            password = st.text_input("Şifrə", type="password", key="fa_login_password")
            submitted = st.form_submit_button("Daxil ol", type="primary", use_container_width=True)
        if submitted:
            if not email.strip() or not password:
                st.warning("E-poçt və şifrəni daxil et.")
            else:
                auth_request("token?grant_type=password", {"email": email.strip(), "password": password})

    with signup_tab:
        with st.form("fa_signup_form"):
            new_email = st.text_input("E-poçt", key="fa_signup_email")
            new_password = st.text_input("Şifrə (ən azı 8 simvol)", type="password", key="fa_signup_password")
            confirm_password = st.text_input("Şifrəni təkrar yaz", type="password", key="fa_signup_confirm")
            submitted_signup = st.form_submit_button("Hesab yarat", type="primary", use_container_width=True)
        if submitted_signup:
            if not new_email.strip() or not new_password:
                st.warning("E-poçt və şifrəni daxil et.")
            elif len(new_password) < 8:
                st.warning("Şifrə ən azı 8 simvol olmalıdır.")
            elif new_password != confirm_password:
                st.warning("Şifrələr eyni deyil.")
            else:
                auth_request("signup", {"email": new_email.strip(), "password": new_password})

    st.caption("Hər istifadəçi öz e-poçtu və şifrəsi ilə ayrıca hesab yaradır. Şifrələr Football AI daxilində saxlanmır; Supabase Auth tərəfindən qorunur.")
    st.stop()


st.set_page_config(page_title="Football AI | Futbol analizi", page_icon="⚽", layout="wide")


require_login()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;600;700;800&family=DM+Sans:wght@400;500;600;700;800&display=swap');
.stApp { background:radial-gradient(ellipse at 50% -20%,#142b4b 0%,#0a1020 48%,#070a12 100%); }
html,body,[class*="css"] { font-family:'DM Sans',sans-serif; }
[data-testid="stHeader"] { background:rgba(7,10,18,.9); }
.block-container { max-width:1280px; padding-top:1.25rem; padding-bottom:3rem; }
section[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#0d192b 0%,#09111f 100%);
  border-right:1px solid #203b56;
}
section[data-testid="stSidebar"] > div { padding:1.25rem .9rem 1.5rem; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color:#8fa8c2 !important;
  font-size:.82rem;
  line-height:1.5;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  color:#f3f8ff !important;
  letter-spacing:.02em;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] > label {
  color:#8fa8c2 !important;
  font-size:.72rem;
  font-weight:800;
  letter-spacing:.13em;
  text-transform:uppercase;
  margin:1.35rem 0 .65rem;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  gap:.45rem;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] {
  background:#111f32;
  border:1px solid #203b56;
  border-radius:11px;
  padding:.72rem .8rem;
  min-height:2.8rem;
  transition:all .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"]:hover {
  background:#172b43;
  border-color:#36708f;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"][aria-checked="true"] {
  background:linear-gradient(105deg,rgba(0,190,220,.16),rgba(91,83,220,.18));
  border:1px solid #36cde8;
  box-shadow:inset 3px 0 0 #4de7ff,0 5px 16px rgba(0,0,0,.14);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] > div:first-child {
  display:none;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] p {
  color:#dce9f7 !important;
  font-weight:700;
  font-size:.9rem;
  margin:0;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"][aria-checked="true"] p {
  color:#65eaff !important;
}
section[data-testid="stSidebar"] [data-testid="stAlert"] {
  background:#10283a;
  border:1px solid #24617a;
  border-radius:10px;
  padding:.55rem .7rem;
}
section[data-testid="stSidebar"] .stButton {
  margin:.32rem 0;
}
section[data-testid="stSidebar"] .stButton > button {
  width:100%;
  min-height:3.35rem;
  display:flex;
  justify-content:flex-start;
  text-align:left;
  padding:.65rem 1rem;
  border:1px solid #243c56;
  border-radius:12px;
  background:linear-gradient(110deg,#111e30,#111a2b);
  color:#c4d4e6 !important;
  font-size:.92rem;
  font-weight:700;
  letter-spacing:.01em;
  box-shadow:0 3px 10px rgba(0,0,0,.12);
  transition:all .18s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  border-color:#3d7895;
  background:linear-gradient(110deg,#172b42,#1a2540);
  color:#f4fbff !important;
  transform:translateX(2px);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background:linear-gradient(105deg,#103b55,#25264f);
  border:1px solid #36cde8;
  color:#69eaff !important;
  box-shadow:inset 3px 0 0 #4de7ff,0 5px 18px rgba(0,190,220,.1);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  background:linear-gradient(105deg,#154862,#302d60);
  color:#a4f5ff !important;
}
.hero { padding:2rem 2.1rem; border:1px solid #285b79; border-radius:22px; background:linear-gradient(115deg,#0b2b45,#17183d 60%,#092c35); margin-bottom:1.2rem; box-shadow:0 0 35px rgba(0,210,255,.1),0 18px 55px rgba(0,0,0,.22); }
.hero-kicker { color:#4de7ff; font-size:.75rem; font-weight:800; letter-spacing:.2em; text-transform:uppercase; }
.hero h1 { font-family:'Orbitron',sans-serif; font-size:clamp(2rem,4vw,3rem); line-height:1.08; margin:.55rem 0; color:#f3fbff; font-weight:800; text-shadow:0 0 22px rgba(0,218,255,.28); }
.hero p { color:#b9cce2; margin:0; max-width:680px; font-size:1rem; }
.hero-tags { display:flex; gap:.5rem; flex-wrap:wrap; margin-top:1.2rem; }
.hero-tags span { color:#bff8ff; border:1px solid #28617b; background:#0c2238; padding:.35rem .75rem; border-radius:30px; font-size:.78rem; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,#14253b,#10172a); border:1px solid #294763; padding:15px 17px; border-radius:16px; }
div[data-testid="stMetric"] label { color:#a9c3d8 !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#f2faff; font-weight:800; }
.stButton > button[kind="primary"] { background:linear-gradient(110deg,#159b61,#4de7ff); color:#06150c; border:0; border-radius:12px; min-height:3.1rem; font-weight:800; }
.stButton > button[kind="primary"]:hover { background:linear-gradient(110deg,#109ecb,#716dff); color:#fff; }
[data-testid="stTabs"] [role="tablist"] { gap:.4rem; border-bottom:1px solid #24415d; }
[data-testid="stTabs"] button[role="tab"] { color:#b9cce2; font-weight:700; padding:.7rem 1rem; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#4de7ff; border-bottom-color:#4de7ff; }

/* Improve contrast across the dashboard */
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li, .stApp label,
.stApp [data-testid="stWidgetLabel"], section[data-testid="stSidebar"],
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
  color:#e6edf7 !important;
}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 { color:#f4f8ff !important; }
.stApp [data-baseweb="select"] > div,
.stApp [data-testid="stDateInput"] input,
.stApp [data-testid="stTextInput"] input,
.stApp [data-testid="stNumberInput"] input,
.stApp [data-testid="stTextArea"] textarea {
  background:#101a2b !important;
  color:#ffffff !important;
  -webkit-text-fill-color:#ffffff !important;
  border-color:#34516e !important;
  border-radius:10px;
}
.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] input { color:#ffffff !important; -webkit-text-fill-color:#ffffff !important; }
.stApp [data-baseweb="popover"], .stApp [role="listbox"], .stApp [role="option"] {
  background:#142238 !important; color:#f2f6fc !important;
}
.stApp [role="option"]:hover { background:#23415f !important; }
.stApp input::placeholder,.stApp textarea::placeholder { color:#91a4bb !important; opacity:1; }
.stApp .stButton > button { color:#f7fbff !important; }
.stApp [data-testid="stAlert"] { color:#f2f6fc !important; }

[data-testid="stDataFrame"] { border:1px solid #294763; border-radius:14px; overflow:hidden; }
div[data-testid="stAlert"] { border-radius:13px; border:1px solid #28506d; }
h2,h3 { letter-spacing:-.025em; }
hr { border-color:#24415d; }
@media(max-width:700px) { .block-container { padding:.8rem .7rem 2rem; } .hero { padding:1.35rem; border-radius:17px; } .hero h1 { font-size:2rem; } }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style="padding:1.05rem .9rem 1.1rem;margin:.15rem 0 1.1rem;
      border:1px solid #254a68;border-radius:15px;
      background:linear-gradient(140deg,#102b43 0%,#171a3a 65%,#0c2934 100%);
      box-shadow:0 8px 24px rgba(0,0,0,.18);">
      <div style="font-family:Orbitron,sans-serif;font-size:1.35rem;
        font-weight:800;letter-spacing:.08em;color:#f2fbff;">
        <span style="color:#4de7ff;">⚡</span> TRON AI
      </div>
      <div style="margin-top:.45rem;color:#91abc5;font-size:.68rem;
        font-weight:700;letter-spacing:.13em;">FOOTBALL INTELLIGENCE</div>
      <div style="height:2px;width:48px;margin-top:.8rem;
        background:linear-gradient(90deg,#4de7ff,#716dff);border-radius:2px;"></div>
    </div>
    <div style="color:#8fa8c2;font-size:.7rem;font-weight:800;
      letter-spacing:.14em;margin:0 0 .65rem .2rem;">ƏSAS BÖLMƏLƏR</div>
    """, unsafe_allow_html=True)
    if "tron_page" not in st.session_state:
        st.session_state.tron_page = "🏠 Matç mərkəzi"
    nav_items = ["🏠 Matç mərkəzi", "📅 Günün oyunları", "🔴 Canlı izləmə"]
    for nav_item in nav_items:
        selected = st.session_state.tron_page == nav_item
        button_label = ("●  " if selected else "　 ") + nav_item
        if st.button(button_label, key=f"nav_{nav_item}", use_container_width=True,
                     type="primary" if selected else "secondary"):
            st.session_state.tron_page = nav_item
            st.rerun()
    page = st.session_state.tron_page

if page == "📅 Günün oyunları":
    show_today_fixtures()
    st.stop()
elif page == "🔴 Canlı izləmə":
    show_live_scores()
    st.stop()

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Next-generation football intelligence</div>
  <h1>TRON AI</h1>
  <p>Futbolun gələcəyini statistik zəka ilə kəşf et. Matç analizi, komanda forması və AI proqnozları — bir platformada.</p>
  <div class="hero-tags"><span>✦ AI POWERED</span><span>⚡ ELITE ANALYTICS</span><span>◈ MATCH INTELLIGENCE</span></div>
</div>
""", unsafe_allow_html=True)
st.markdown("## ⚡ TRON AI · Matç mərkəzi")
st.caption("TRON AI · FUTURE OF FOOTBALL INTELLIGENCE · Proqnozlar statistik ehtimallardır, zəmanət deyil.")
database_path = Path(__file__).with_name("bet365_futbol_bazasi_N1_SP1_E0_T1_I1_CHN-v4.xlsx")
try:
    if not database_path.exists():
        st.error("Daxili oyun bazası tapılmadı. Sayt sahibi GitHub repozitoriyasındakı Excel faylını yoxlamalıdır.")
        st.stop()
    database_bytes = database_path.read_bytes()
    with st.spinner("Baza yoxlanılır; ilk açılışda modellər öyrədilir..."):
        history, features, models, metrics = cached_training(database_bytes)
    st.sidebar.success("Daxili baza aktivdir")
except Exception as e:
    st.error(f"Excel və ya model xətası: {e}")
    st.stop()

# Daxili baza statistikaları istifadəçi interfeysində göstərilmir.

analysis, quality = st.tabs(["🔮 Oyun analizi", "🧪 Model sınağı"])
with analysis:
    st.subheader("Matçı seç")
    league = st.selectbox("Liqa", sorted(history["Liqa"].unique().tolist()))
    league_history = history[history["Liqa"] == league]
    teams = sorted(set(league_history["Ev sahibi"]).union(set(league_history["Qonaq"])))
    left, right = st.columns(2)
    home = left.selectbox("🏠 Ev sahibi", teams)
    away = right.selectbox("✈️ Qonaq", [t for t in teams if t != home])
    st.markdown("#### Matç məlumatı")
    d1, d2 = st.columns(2)
    match_day = d1.date_input("Oyun tarixi", value=date.today() + timedelta(days=1))
    city = d2.text_input("Oyun şəhəri", placeholder="Məsələn: Baku, London, Madrid")
    if st.button("⚽ Matçı analiz et", type="primary", use_container_width=True):
        row = fixture_features(league_history, league, home, away)
        st.markdown("### Proqnoz ehtimalları")
        market_results = {}
        for name, model in models.items():
            probs = model.predict_proba(row)[0]
            classes = model.named_steps["model"].classes_
            best_i = int(probs.argmax())
            market_results[name] = (str(classes[best_i]), float(probs[best_i]))
            st.markdown(f"**{name}** — ən yüksək ehtimal: **{classes[best_i]} ({probs[best_i]*100:.1f}%)**")
            cols = st.columns(len(classes))
            for col, label, p in zip(cols, classes, probs):
                col.metric(str(label), f"{p*100:.1f}%")
        # Clear final recommendation: compare the top probability from each market.
        final_market, (final_pick, final_prob) = max(market_results.items(), key=lambda item: item[1][1])
        st.markdown("---")
        st.markdown("## 🤖 Football AI — Yekun seçim")
        if final_prob >= 0.60:
            st.success(f"### {final_pick}  |  {final_prob*100:.1f}%")
            st.write(f"AI-nin ən güclü seçimi **{final_pick}**-dir. Bu nəticə **{final_market}** bazarından gəlir.")
        elif final_prob >= 0.45:
            st.info(f"### {final_pick}  |  {final_prob*100:.1f}%")
            st.write(f"AI-nin nisbətən üstün gördüyü seçim **{final_pick}**-dir ({final_market}). Ehtimal fərqi böyük deyil.")
        else:
            st.warning(f"### Aydın seçim yoxdur — ən yüksək ehtimal {final_pick} ({final_prob*100:.1f}%)")
            st.write("Model heç bir nəticəyə kifayət qədər güclü üstünlük vermir. Bu matç üçün məcburi seçim etmək düzgün olmaz.")
        st.caption("Yekun seçim üç bazardakı ən yüksək model ehtimalının müqayisəsidir; zəmanət deyil.")

        show_api_match_details(match_day, home, away)

        st.markdown("### Komandaların forması")
        h = team_summary(league_history, home)
        a = team_summary(league_history, away)
        s1, s2 = st.columns(2)
        with s1:
            st.markdown(f"**🏠 {home} — son oyunlar**")
            st.write(f"Son 5 oyunda orta xal: **{h['points']:.1f}**")
            st.write(f"Vurulan / buraxılan qol: **{h['scored']:.1f} / {h['conceded']:.1f}**")
            st.write(f"Öz meydanında orta xal: **{h['home_points']:.1f}**")
        with s2:
            st.markdown(f"**✈️ {away} — son oyunlar**")
            st.write(f"Son 5 oyunda orta xal: **{a['points']:.1f}**")
            st.write(f"Vurulan / buraxılan qol: **{a['scored']:.1f} / {a['conceded']:.1f}**")
            st.write(f"Səfərdə orta xal: **{a['away_points']:.1f}**")
        st.caption("Forma göstəriciləri son 5 oyuna əsaslanır. Ev/səfər ortalaması mövcud olan son 10 uyğun oyundan hesablanır.")
        st.markdown("### 🌦️ Hava şəraiti")
        if city.strip():
            try:
                weather = get_weather(city.strip(), match_day)
                if weather.get("error"):
                    st.info(weather["error"])
                else:
                    w1, w2, w3, w4 = st.columns(4)
                    w1.metric("Hava", weather["description"])
                    w2.metric("Temperatur", f'{weather["min"]}° – {weather["max"]}°C')
                    w3.metric("Yağış ehtimalı", f'{weather["rain"]}%')
                    w4.metric("Maks. külək", f'{weather["wind"]} km/saat')
                    st.caption(f'{weather["place"]} üçün {match_day.strftime("%d.%m.%Y")} tarixinin proqnozu.')
                    if weather["rain"] >= 60 or weather["wind"] >= 35:
                        st.warning("Yağış və ya güclü külək oyun tempinə, ötürmələrə və zərbələrə təsir edə bilər. Bu amili analizdə ayrıca nəzərə al, amma konkret nəticə kimi qəbul etmə.")
                    elif weather["min"] <= 2 or weather["max"] >= 33:
                        st.info("Soyuq və ya isti hava oyunçuların fiziki tempinə təsir edə bilər.")
                    else:
                        st.success("Kəskin hava riski görünmür; hava şəraiti böyük maneə olmaya bilər.")
                    st.caption("Vacib: hava məlumatı izahda göstərilir, faizləri dəyişmir. Tarixi oyunlar üçün hava arxivi olmadığına görə model hava ilə ayrıca öyrədilməyib.")
            except Exception as e:
                st.warning(f"Hava məlumatı alınmadı: {e}")
        else:
            st.info("Hava proqnozunu əlavə etmək üçün matçın keçiriləcəyi şəhəri yaz.")
with quality:
    st.subheader("Modelin keçmiş oyunlardakı sınağı")
    st.write("Model ilk 80% tarixdə öyrədilir, son 20%-də yoxlanılır. Sonra proqnoz üçün bütün tarixçədə yenidən öyrədilir.")
    for name, m in metrics.items():
        st.metric(f"{name} dəqiqlik", f"{m['accuracy']*100:.1f}%", help=f"Test oyunları: {m['n']}; log-loss: {m['log_loss']:.3f}")
    st.dataframe(pd.DataFrame([{"Bazar": k, "Dəqiqlik": f"{v['accuracy']*100:.1f}%", "Test oyunları": v["n"], "Log-loss": round(v["log_loss"], 3)} for k, v in metrics.items()]), hide_index=True, use_container_width=True)
    st.warning("Tarixi test nəticələri gələcək oyunların uğur faizinə zəmanət vermir.")
