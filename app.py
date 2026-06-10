import pathlib

import matplotlib.pyplot as plt
import streamlit as st

from model.predict import load_artifacts, predict_sentiment


st.set_page_config(
    page_title="Tamil Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)


BASE_DIR = pathlib.Path(__file__).resolve().parent


@st.cache_resource
def get_artifacts():
    return load_artifacts(BASE_DIR / "model")


def render_probability_chart(probabilities: dict[str, float]) -> None:
    labels = list(probabilities.keys())
    values = [probabilities[label] for label in labels]
    colors = ["#22c55e" if label == "Positive" else "#ef4444" if label == "Negative" else "#64748b" for label in labels]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Probabilities")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    st.pyplot(fig, clear_figure=True)


def main() -> None:
    st.title("Tamil Movie Sentiment Analyzer")
    st.write(
        "Classify transliterated Tamil movie reviews as Positive, Negative, or Neutral using TF-IDF and Logistic Regression."
    )

    try:
        model, vectorizer = get_artifacts()
    except FileNotFoundError:
        st.warning("Model artifacts are missing. Run `python model/train.py` first to generate the `.pkl` files.")
        st.stop()
    except RuntimeError as err:
        st.error("A runtime error occurred while loading model artifacts:")
        st.exception(err)
        st.markdown(
            '''
    **Quick fixes:**
    1. Install dependencies: `pip install -r requirements.txt`
    2. Run Streamlit with the same Python environment that has the packages installed, for example:

    ```
    python -m pip install -r requirements.txt
    python -m streamlit run app.py
    ```
    '''
        )
        st.stop()

    review = st.text_area(
        "Enter a Tamil movie review",
        placeholder="Padam romba superaa irundhuchu, songsum mass-aa இருந்தது...",
        height=140,
    )

    if st.button("Predict", type="primary"):
        text = review.strip()
        if not text:
            st.error("Please enter a review before predicting.")
            st.stop()

        prediction = predict_sentiment(text, model=model, vectorizer=vectorizer)
        probabilities = prediction["probabilities"]
        confidence = prediction["confidence"]

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sentiment", prediction["label"])
        with col2:
            st.metric("Confidence", f"{confidence:.2%}")

        st.success(f"Predicted sentiment: {prediction['label']}")
        st.caption(f"Confidence score: {confidence:.2%}")

        render_probability_chart(probabilities)

    st.divider()
    st.subheader("Example Reviews")
    examples = [
        "Padam romba superaa irundhuchu, direction semma.",
        "Kadhai sirappu illa, second half romba bore.",
        "Movie average dhaan, once watch pannalam.",
    ]
    st.write("Try one of these:")
    for example in examples:
        st.code(example)


if __name__ == "__main__":
    main()