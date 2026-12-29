"""Frontend only: all processing lives in backend/."""
import pandas as pd
import streamlit as st

from backend.pipeline import Pipeline
from backend.textprep import clean
from backend.train import train_model

ALERT_SHARE, ALERT_MIN = .25, 10

st.set_page_config(page_title="Live SMS Spam Monitor", layout="wide")


@st.cache_resource(show_spinner="Training the model (first run only)...")
def get_model():
    return train_model()


@st.cache_resource(on_release=lambda p: p.stop())
def get_pipeline():
    model, test, _ = get_model()
    return Pipeline(model, test).start()


model, _, scores = get_model()

st.title("Live SMS Spam Monitor")
st.caption("TF-IDF + logistic regression. The stream is simulated by replaying unseen test messages.")

with st.sidebar:
    st.header("Test set results")
    for name, value in scores.items():
        st.metric(name, f"{value:.3f}")
    if st.button("Restart stream"):
        get_pipeline().stop()
        get_pipeline.clear()

pipeline = get_pipeline()

st.subheader("Try your own message")
with st.form("check"):
    msg = st.text_area("Message", max_chars=2000)
    submitted = st.form_submit_button("Check")
if submitted:
    if not msg.strip():
        st.warning("Type a message first.")
    else:
        p, ms = pipeline.predict(msg)
        box = st.error if p >= .5 else st.success
        box(f"{'SPAM' if p >= .5 else 'HAM'} · P(spam) = {p:.3f} · {ms:.2f} ms")
        words, vocab = clean(msg).split(), model[0].vocabulary_
        if sum(w in vocab for w in words) < len(words) / 2:
            st.info("The model does not know most of these words, so do not rely on this result.")


@st.fragment(run_every=1)
def dashboard():
    s = get_pipeline().state()
    if not s["done"]:
        st.info("Waiting for messages...")
        return

    _, ham_n, spam_n = s["windows"][-1]
    share = spam_n / (ham_n + spam_n)
    if share >= ALERT_SHARE and ham_n + spam_n >= ALERT_MIN:
        st.error(f"ALERT: spam burst. Spam share in current window: {share:.0%} (alert at 25%)")
    else:
        st.success(f"Normal. Spam share in current window: {share:.0%} (alert at 25%)")

    c = st.columns(6)
    c[0].metric("Processed", s["done"])
    c[1].metric("Live accuracy", f"{s['right'] / s['done']:.1%}")
    c[2].metric("Model latency (median)", f"{s['infer'][0]:.2f} ms")
    c[3].metric("End to end (median)", f"{s['e2e'][0]:.0f} ms")
    c[4].metric("Blank / repeat", f"{s['blank']} / {s['dup']}")
    c[5].metric("Out of order", s["late"])
    st.caption(f"p95: model {s['infer'][1]:.2f} ms, end to end {s['e2e'][1]:.0f} ms. Queue: {s['queue']}")

    st.write("Messages per 10 s window, by event time")
    chart = pd.DataFrame(s["windows"], columns=["Window start (s)", "ham", "spam"])
    st.bar_chart(chart, x="Window start (s)", y=["ham", "spam"], color=["#2a78d1", "#eb6434"])

    st.write("Latest messages")
    st.dataframe(pd.DataFrame(s["recent"]), hide_index=True)


dashboard()
