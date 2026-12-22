import io
from datetime import date, timedelta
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

st.set_page_config(page_title="Football AI", page_icon="⚽", layout="wide")
st.title("⚽ Football AI")
st.caption("Komanda forması, ev/səfər göstəriciləri və hava proqnozu ilə futbol analizi")
st.warning("Proqnoz ehtimaldır, zəmanət deyil. Tətbiq mərc qəbul etmir.")
with st.sidebar:
    st.header("Məlumat bazası")
    uploaded = st.file_uploader("Excel bazasını yüklə", type=["xlsx"])
    st.caption("Excel faylı yalnız cari sessiyada emal olunur; GitHub-a yüklənmir.")
if uploaded is None:
    st.info("Analizə başlamaq üçün oyun bazası olan Excel faylını yüklə.")
    st.stop()
try:
    with st.spinner("Baza yoxlanılır; ilk açılışda modellər öyrədilir..."):
        history, features, models, metrics = cached_training(uploaded.getvalue())
except Exception as e:
    st.error(f"Excel və ya model xətası: {e}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Oyun sayı", f"{len(history):,}")
c2.metric("Liqa sayı", str(history["Liqa"].nunique()))
c3.metric("Tarix aralığı", f"{history['Tarix'].min():%Y}–{history['Tarix'].max():%Y}")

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
