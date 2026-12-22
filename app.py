import io
import pandas as pd
import streamlit as st
from football_ai_model import train_models, fixture_features

@st.cache_resource(show_spinner=False)
def cached_training(file_bytes):
    raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Bütün oyunlar")
    return train_models(raw)

st.set_page_config(page_title="Football AI",page_icon="⚽",layout="wide")
st.title("⚽ Football AI")
st.caption("Tarixi nəticələr əsasında ehtimala söykənən futbol analizi")
st.warning("Proqnozlar ehtimaldır, zəmanət deyil. Bu tətbiq mərc qəbul etmir.")
with st.sidebar:
    st.header("Məlumat bazası")
    uploaded=st.file_uploader("Excel bazasını yüklə",type=["xlsx"])
    st.caption("Excel faylı yalnız cari sessiyada emal olunur; GitHub-a yüklənmir.")
if uploaded is None:
    st.info("Analizə başlamaq üçün oyun bazası olan Excel faylını yüklə.")
    st.stop()
try:
    with st.spinner("Baza yoxlanılır; ilk açılışda modellər öyrədilir..."):
        history,features,models,metrics=cached_training(uploaded.getvalue())
except Exception as e:
    st.error(f"Excel və ya model xətası: {e}")
    st.stop()
c1,c2,c3=st.columns(3)
c1.metric("Oyun sayı",f"{len(history):,}")
c2.metric("Liqa sayı",str(history["Liqa"].nunique()))
c3.metric("Tarix aralığı",f"{history['Tarix'].min():%Y}–{history['Tarix'].max():%Y}")
analysis,quality=st.tabs(["🔮 Oyun analizi","🧪 Model sınağı"])
with analysis:
    st.subheader("Matç seç və ehtimalları hesabla")
    league=st.selectbox("Liqa",sorted(history["Liqa"].unique().tolist()))
    teams=sorted(set(history.loc[history["Liqa"]==league,"Ev sahibi"]).union(set(history.loc[history["Liqa"]==league,"Qonaq"])))
    left,right=st.columns(2)
    home=left.selectbox("Ev sahibi",teams)
    away=right.selectbox("Qonaq",[t for t in teams if t!=home])
    if st.button("Analiz et",type="primary"):
        row=fixture_features(history[history["Liqa"]==league],league,home,away)
        for name,model in models.items():
            probs=model.predict_proba(row)[0]; classes=model.named_steps["model"].classes_
            st.markdown(f"### {name}")
            cols=st.columns(len(classes))
            for col,label,p in zip(cols,classes,probs): col.metric(str(label),f"{p*100:.1f}%")
        st.caption("Son 5 oyunun forması və tarixi nəticələr istifadə olunur. Canlı heyət, zədə və hava məlumatları bu modelə daxil deyil.")
with quality:
    st.subheader("Xronoloji test – son 20% oyun")
    st.write("Model ilk 80% tarixdə öyrədilir, son 20%-də yoxlanılır. Sonra proqnoz üçün bütün tarixçədə yenidən öyrədilir.")
    for name,m in metrics.items():
        st.metric(f"{name} dəqiqlik",f"{m['accuracy']*100:.1f}%",help=f"Test oyunları: {m['n']}; log-loss: {m['log_loss']:.3f}")
    st.dataframe(pd.DataFrame([{"Bazar":k,"Dəqiqlik":f"{v['accuracy']*100:.1f}%","Test oyunları":v["n"],"Log-loss":round(v["log_loss"],3)} for k,v in metrics.items()]),hide_index=True,use_container_width=True)
    st.warning("Tarixi test nəticələri gələcək oyunların uğur faizinə zəmanət vermir. Modelin kalibrlənməsi və mövsüm/liqa üzrə ayrıca sınaqları davam etdirilməlidir.")
