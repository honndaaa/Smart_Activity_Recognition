import random
import pandas as pd
import streamlit as st
import tensorflow as tf
import config as c
from data import load_split

st.set_page_config(page_title="Smart Activity Recognition", layout="wide")

# Reload the app after replacing the saved experiment. Treat cached arrays as read-only.
@st.cache_resource
def load_demo():
    results = pd.read_csv("results/comparison.csv")
    winner = results.loc[results["Test accuracy (%)"].idxmax()]
    model = tf.keras.models.load_model("models/best_model.keras", compile=False)
    return model, load_split("test"), winner

model, (x, y), winner = load_demo()
st.subheader(f"Smart Activity Recognition  ·  {winner['Model'].upper()}  ·  {winner['Test accuracy (%)']:.2f}% test accuracy")

# Move by a nonzero random offset and wrap around at the last sample.
sample, view, jump = st.columns([3, 2, 1])
if jump.button("Random Sample"):
    offset = random.randrange(1, len(y))
    st.session_state.sample = (st.session_state.sample + offset) % len(y)
i = sample.slider("Test window", 0, len(y) - 1, key="sample")
intensity = view.slider("Motion Intensity (%)", 0, 200, 100, 10, format="%d%%")

# Scale body acceleration and rotation, keeping gravity unchanged.
window = x[i].copy()
if intensity != 100:
    gravity = window[:, 6:9] - window[:, 0:3]
    window[:, 0:6] *= intensity / 100
    window[:, 6:9] = gravity + window[:, 0:3]

p = model(window[None, :, :], training=False).numpy()[0]
predicted = p.argmax()
names = [name.removeprefix("WALKING_").title() for name in c.CLASS_NAMES]
status = ":blue[Simulated]"
if intensity == 100:
    status = ":green[✓ Correct]" if predicted == y[i] else ":red[✗ Incorrect]"
actual, prediction, confidence = st.columns(3)
actual.metric("Recorded activity", names[y[i]], border=True)
prediction.metric(f"Prediction  ·  {status}", names[predicted], border=True)
confidence.metric("Prediction confidence", f"{p[predicted]:.1%}", border=True)

# Display three axes and the probability assigned to every class.
left, right = st.columns(2)
axes = pd.DataFrame(window[:, 6:9], columns=["X", "Y", "Z"])
left.line_chart(axes, x_label="Time step", y_label="Total acceleration (g)", height=290)
right.bar_chart({"Activity": names, "Probability (%)": p * 100}, x="Activity", y="Probability (%)", horizontal=True, height=290)
