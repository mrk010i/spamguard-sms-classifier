import json
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SpamGuard", page_icon="🛡️", layout="centered")

st.markdown(
    """
    <style>
    .big {font-size: 2.2rem; font-weight: 700; margin-bottom: 0;}
    .sub {color: #888; margin-top: 0;}
    .verdict {padding: 1rem 1.2rem; border-radius: 12px; font-size: 1.3rem; font-weight: 600;}
    .spam {background: #3b1219; color: #ff8a8a; border: 1px solid #ff5c5c;}
    .ham {background: #10301f; color: #7ee2a8; border: 1px solid #3ecf8e;}
    </style>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists("model.joblib"):
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load():
    return joblib.load("model.joblib")


model = load()
with open("metrics.json") as f:
    metrics = json.load(f)
best = metrics["_meta"]["best_model"]

st.markdown('<p class="big">🛡️ SpamGuard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Paste an SMS or email and the model tells you if it is spam.</p>',
            unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Check a message", "Model performance"])

EXAMPLES = {
    "Prize scam": "WINNER!! You have been selected for a £900 prize reward. Call 09061701461 now to claim.",
    "Normal chat": "Hey, are we still meeting for lunch tomorrow at 1? Let me know.",
    "Free offer": "Free entry in a weekly competition! Text WIN to 80086 now to join. T&C apply.",
}

with tab1:
    choice = st.selectbox("Try an example (optional)", ["—"] + list(EXAMPLES))
    default = EXAMPLES.get(choice, "")
    text = st.text_area("Message", value=default, height=140)
    if st.button("Check", type="primary") and text.strip():
        pred = int(model.predict([text])[0])
        clf = model.named_steps["clf"]
        score = float(model.decision_function([text])[0]) if hasattr(clf, "decision_function") else None
        if pred == 1:
            st.markdown('<div class="verdict spam">🚫 Spam</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict ham">✅ Not spam</div>', unsafe_allow_html=True)
        if score is not None:
            st.caption(f"Decision score: {score:+.2f} (above 0 means spam, further from 0 means more confident)")

        # Explain: show the words that pushed the score most
        vec = model.named_steps["tfidf"]
        weights = getattr(clf, "coef_", None)
        if weights is not None:
            X = vec.transform([text])
            names = vec.get_feature_names_out()
            idx = X.nonzero()[1]
            contrib = sorted(((names[i], float(X[0, i] * weights[0][i])) for i in idx),
                             key=lambda t: abs(t[1]), reverse=True)[:8]
            if contrib:
                st.subheader("Words that influenced the result")
                st.bar_chart(pd.DataFrame(contrib, columns=["word", "push"]).set_index("word"))
                st.caption("Positive = pushes toward spam, negative = pushes toward not spam.")

with tab2:
    st.write(f"Best model: **{best}** · dataset: {metrics['_meta']['n_samples']:,} SMS "
             f"({metrics['_meta']['spam_share']*100:.1f}% spam)")
    rows = [{"Model": k, **{m: v[m] for m in ("accuracy", "precision", "recall", "f1")}}
            for k, v in metrics.items() if k != "_meta"]
    st.dataframe(pd.DataFrame(rows).set_index("Model"), width="stretch")
    c = metrics[best]["confusion"]
    st.subheader(f"Confusion matrix ({best})")
    st.dataframe(pd.DataFrame([[c["tn"], c["fp"]], [c["fn"], c["tp"]]],
                              index=["Actual: not spam", "Actual: spam"],
                              columns=["Predicted: not spam", "Predicted: spam"]))
