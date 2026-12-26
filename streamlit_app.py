"""Amazon book reviews: predict the star rating with SimpleRNN, LSTM and GRU.

Paste a book review in English, press the button, and see the star rating each of
the three trained models predicts, with the full probability over the five stars.

All model files sit next to this script (the repo root), so the app loads them
with paths relative to its own location. Nothing is trained at run time.
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

# Paths are relative to this file, which is the repo root on Streamlit Cloud.
HERE = Path(__file__).resolve().parent
MODEL_FILES = {
    "RNN": "rnn_model.keras",
    "LSTM": "lstm_model.keras",
    "GRU": "gru_model.keras",
}
TOKENIZER_FILE = "tokenizer.json"
METRICS_FILE = "model_metrics.json"
RESULTS_FILE = "results.csv"

# Must match the notebook: same vocabulary cap and same sequence length.
VOCAB_SIZE = 5000
MAX_LENGTH = 200
STARS = [1, 2, 3, 4, 5]

EXAMPLE_REVIEWS = {
    "Positive (5 stars)": (
        "I could not put this book down. The characters felt real, the pacing never "
        "dragged, and the ending was worth the wait. Easily one of the best novels I "
        "have read this year, and I have already ordered the sequel."
    ),
    "Negative (1 star)": (
        "This was a waste of money. The plot made no sense, the writing was flat and "
        "repetitive, and half the pages were filler. I kept reading hoping it would "
        "get better and it never did. Do not buy this."
    ),
    "Mixed (3 stars)": (
        "There are good ideas here, but the book takes far too long to get going. The "
        "middle section drags and several chapters could have been cut. The last fifty "
        "pages are genuinely strong, so it is worth finishing once you get there."
    ),
}


def missing_files():
    """Return the files the app needs that are not in the repo root."""
    needed = list(MODEL_FILES.values()) + [TOKENIZER_FILE, METRICS_FILE]
    return [name for name in needed if not (HERE / name).exists()]


@st.cache_resource(show_spinner="Loading the three models...")
def load_models():
    """Load the saved Keras models once per server process."""
    return {name: tf.keras.models.load_model(HERE / filename) for name, filename in MODEL_FILES.items()}


@st.cache_resource(show_spinner=False)
def load_tokenizer():
    """Rebuild the training tokenizer from its JSON, so no pickle is involved."""
    with open(HERE / TOKENIZER_FILE, encoding="utf-8") as handle:
        return tokenizer_from_json(handle.read())


@st.cache_data(show_spinner=False)
def load_metrics():
    with open(HERE / METRICS_FILE, encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_notebook_results():
    """The notebook's own results.csv, used as a reference line in the table."""
    path = HERE / RESULTS_FILE
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def predict_all(text, models, tokenizer):
    """Run one review through all three models and return probabilities per model."""
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH, padding="post", truncating="post")
    predictions = {}
    for name, model in models.items():
        probabilities = model.predict(padded, verbose=0)[0]
        predictions[name] = np.asarray(probabilities, dtype="float64")
    return predictions


st.set_page_config(page_title="Amazon Book Reviews: RNN vs LSTM vs GRU", page_icon="📚", layout="wide")

st.title("Amazon book reviews: RNN vs LSTM vs GRU")
st.write(
    "Paste a book review in English. Three recurrent models trained on the same data "
    "read it and each predict a star rating from 1 to 5. Only the recurrent layer "
    "differs between them, so the disagreements are the interesting part."
)

missing = missing_files()
if missing:
    st.error(
        "These files are missing from the repo root, so the app cannot start: "
        + ", ".join(f"`{name}`" for name in missing)
        + ". Upload them next to `streamlit_app.py` and reload the page."
    )
    st.stop()

models = load_models()
tokenizer = load_tokenizer()
metrics = load_metrics()

def fill_example():
    """Copy the chosen example into the text box before the page reruns."""
    choice = st.session_state.get("example_choice")
    if choice in EXAMPLE_REVIEWS:
        st.session_state.review_text = EXAMPLE_REVIEWS[choice]


st.session_state.setdefault("review_text", "")

st.radio(
    "Example review",
    ["Type my own"] + list(EXAMPLE_REVIEWS),
    key="example_choice",
    on_change=fill_example,
    horizontal=True,
)

review = st.text_area("Review text", key="review_text", height=180, placeholder="Paste a book review here...")

predict_clicked = st.button("Predict star rating", type="primary")

if predict_clicked:
    if not review or not review.strip():
        st.warning("Type or paste a review first.")
    else:
        with st.spinner("Predicting..."):
            predictions = predict_all(review.strip(), models, tokenizer)

        st.subheader("What each model says")
        columns = st.columns(3)
        for column, (name, probabilities) in zip(columns, predictions.items()):
            best = int(np.argmax(probabilities))
            with column:
                st.metric(label=name, value=f"{STARS[best]} / 5")
                st.caption(f"{probabilities[best]:.0%} confident")
                for star, probability in zip(STARS, probabilities):
                    label_column, bar_column = st.columns([1, 4])
                    label_column.write(f"{star} star" + ("s" if star > 1 else ""))
                    bar_column.progress(float(probability), text=f"{probability:.0%}")

        st.subheader("Probabilities side by side")
        rows = [
            {"Star": f"{star} star" + ("s" if star > 1 else ""), "Model": name, "Probability": float(probability)}
            for star in STARS
            for name, probabilities in predictions.items()
            for probability in [probabilities[star - 1]]
        ]
        chart = (
            alt.Chart(pd.DataFrame(rows))
            .mark_bar()
            .encode(
                x=alt.X("Star:N", title="Star rating", sort=[f"{star} star" + ("s" if star > 1 else "") for star in STARS]),
                xOffset=alt.XOffset("Model:N"),
                y=alt.Y("Probability:Q", title="Probability", axis=alt.Axis(format="%")),
                color=alt.Color("Model:N", sort=list(MODEL_FILES)),
                tooltip=["Model:N", "Star:N", alt.Tooltip("Probability:Q", format=".1%")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart)

        predictions_set = {int(np.argmax(probabilities)) for probabilities in predictions.values()}
        if len(predictions_set) == 1:
            st.write(f"All three models agree: {STARS[predictions_set.pop()]} out of 5.")
        else:
            agreed = ", ".join(
                f"{name} says {STARS[int(np.argmax(probabilities))]}" for name, probabilities in predictions.items()
            )
            st.write(f"The models disagree. {agreed}.")

st.subheader("How the three models scored")
table_rows = []
for name in MODEL_FILES:
    row = metrics.get(name, {})
    table_rows.append(
        {
            "Model": name,
            "Validation accuracy": f"{row.get('validation_accuracy', float('nan')):.1%}",
            "Validation loss": f"{row.get('validation_loss', float('nan')):.3f}",
            "Parameters": f"{row.get('parameters', 0):,}",
            "Training time (s)": f"{row.get('training_seconds', 0):.0f}",
        }
    )
st.dataframe(pd.DataFrame(table_rows), hide_index=True)

notebook_results = load_notebook_results()
if notebook_results is not None:
    recorded = ", ".join(
        f"{row['model']} {row['validation_accuracy']:.1%}"
        for _, row in notebook_results.iterrows()
        if "model" in notebook_results.columns
    )
    if recorded:
        st.caption(
            "The numbers above come from the models this app runs. The notebook's own run "
            f"(results.csv) recorded {recorded}; it trained on 19,773 reviews, this app's "
            "models on the 20,000 the rebuild script produces, so the two are close but not identical."
        )

with st.expander("What these models can and cannot do"):
    st.write(
        "Each model is an embedding of 64 numbers per word, a single recurrent layer with "
        "64 units, and a softmax over the five star classes. About 330k parameters trained "
        "from scratch on 16,000 reviews, reading the first 200 tokens of a review. "
        "Five ordered classes whose neighbours read alike is a hard target: the best of the "
        "three reaches roughly 45 to 47 percent on held-out reviews, so treat a prediction "
        "as the model's best guess and not as a reliable rating. The probabilities are "
        "shown for exactly that reason: a confident answer and a split one mean different things."
    )
