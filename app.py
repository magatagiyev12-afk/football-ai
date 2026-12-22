import io
from datetime import date
import pandas as pd
import streamlit as st
from api_football import FootballAPIError, fixtures_by_date

st.set_page_config(page_title="Football AI", page_icon="⚽", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1200px;padding-top:2rem}
.hero{padding:1.6rem 1.8rem;border-radius:18px;color:white;background:linear-gradient(115deg,#101b2d,#2459a6);margin-bottom:1rem}
.hero h1{color:white;margin:0}.hero p{color:#d5e2f2;margin:.4rem 0 0}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>⚽ FOOTBALL AI</h1><p>Futbol oyunları üçün statistik analiz platforması</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Məlumat mənbələri")
    try:
        api_key = st.secrets.get("API_FOOTBALL_KEY", "")
    except Exception:
        api_key = ""
    if api_key:
        st.success("Canlı API açarı konfiqurasiya olunub.")
    else:
        st.info("Canlı oyunlar üçün API-Football açarı tələb olunur.")
    st.caption("Açarı kodda saxlamayın. Deploy zamanı Streamlit Secrets istifadə edin.")
    uploaded = st.file_uploader("Tarixi oyun bazası (Excel)", type=["xlsx"])
    st.caption("Excel faylı yalnız bu sessiyada emal olunur; repository-yə yüklənmir.")

tab_live, tab_history, tab_about = st.tabs(["📅 Günün oyunları", "📊 Tarixi baza", "ℹ️ Layihə haqqında"])

with tab_live:
    st.subheader("Günün oyunları")
    day = st.date_input("Tarix", value=date.today())
    if st.button("Oyunları yüklə", type="primary", disabled=not bool(api_key)):
        try:
            with st.spinner("Məlumatlar yüklənir..."):
                items = fixtures_by_date(day, api_key)
            st.session_state["fixtures"] = items
            st.session_state["fixtures_day"] = str(day)
        except FootballAPIError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Məlumat yüklənmədi: {exc}")
    if not api_key:
        st.warning("Canlı oyunları aktivləşdirmək üçün API-Football API açarını Streamlit Secrets bölməsinə əlavə et.")
    items = st.session_state.get("fixtures", [])
    if items and st.session_state.get("fixtures_day") == str(day):
        rows = []
        for item in items:
            fixture = item.get("fixture", {})
            league = item.get("league", {})
            teams = item.get("teams", {})
            goals = item.get("goals", {})
            rows.append({
                "Saat": (fixture.get("date") or "")[11:16],
                "Liqa": league.get("name", ""),
                "Ev sahibi": teams.get("home", {}).get("name", ""),
                "Hesab": f"{goals.get('home') if goals.get('home') is not None else '-'} : {goals.get('away') if goals.get('away') is not None else '-'}",
                "Qonaq": teams.get("away", {}).get("name", ""),
                "Status": fixture.get("status", {}).get("long", ""),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    elif api_key:
        st.caption("Oyunları görmək üçün yuxarıdakı düyməyə bas.")

with tab_history:
    st.subheader("Tarixi oyun bazası")
    st.write("Excel bazasını yüklədikdən sonra ilkin məlumat keyfiyyəti və nəticə statistikası göstərilir.")
    if uploaded is None:
        st.info("Başlamaq üçün sol paneldən TRONBET.ANALİZ.xlsx və ya uyğun formatlı Excel faylı yüklə.")
    else:
        try:
            xls = pd.ExcelFile(io.BytesIO(uploaded.getvalue()))
            sheet = "Bütün oyunlar" if "Bütün oyunlar" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(io.BytesIO(uploaded.getvalue()), sheet_name=sheet)
            required = ["Tarix", "Liqa", "Ev sahibi", "Qonaq", "Hesab"]
            missing = [column for column in required if column not in df.columns]
            if missing:
                st.error("Məcburi sütunlar çatışmır: " + ", ".join(missing))
            else:
                st.success("Excel faylı oxundu.")
                c1, c2, c3 = st.columns(3)
                c1.metric("Oyun sayı", f"{len(df):,}")
                c2.metric("Liqa sayı", str(df["Liqa"].nunique()))
                parsed = pd.to_datetime(df["Tarix"], errors="coerce", dayfirst=True)
                c3.metric("Tarixi olan sətirlər", f"{parsed.notna().sum():,}")
                st.markdown("#### Sütunların məlumat doluluğu")
                coverage = (df.notna().mean() * 100).round(1).sort_values(ascending=False).rename("Doluluq (%)").reset_index()
                coverage.columns = ["Sütun", "Doluluq (%)"]
                st.dataframe(coverage, hide_index=True, use_container_width=True)
                st.markdown("#### Son 20 qeyd")
                st.dataframe(df.tail(20), hide_index=True, use_container_width=True)
                st.warning("Bu ilkin buraxılış məlumat keyfiyyətini yoxlayır. Proqnoz modelləri ayrıca validasiya tamamlandıqdan sonra aktiv ediləcək.")
        except Exception as exc:
            st.error(f"Excel oxunmadı: {exc}")

with tab_about:
    st.subheader("Football AI haqqında")
    st.write("Məqsəd tarixi oyun məlumatlarını və canlı futbol mənbələrini bir platformada birləşdirərək şəffaf, ehtimala əsaslanan analiz təqdim etməkdir.")
    st.warning("Platforma nəticəyə zəmanət vermir, mərc qəbul etmir və maliyyə qazancı vəd etmir.")
    st.markdown("""
**Hazırkı vəziyyət**
- Canlı oyun cədvəli API-Football bağlantısı ilə işləyir.
- Tarixi Excel faylı istifadəçi tərəfindən sessiyaya yüklənir.
- Heyət, zədə və əmsal məlumatları hələ bu buraxılışda ayrıca analizə birləşdirilməyib.
- Proqnoz modelləri yalnız test və kalibrlənmədən sonra aktiv ediləcək.
""")
st.divider()
st.caption("Football AI • Statistik məlumatlandırma üçündür. Mərc xidməti deyil.")
