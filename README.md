# Tamil Movie Sentiment Analyzer

Classify Tamil movie reviews as Positive, Negative, or Neutral using a fully offline machine learning pipeline built with TF-IDF and Logistic Regression.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Handling-150458)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-11557C)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualizations-0F4C81)

## Features

- Offline training with a built-in dataset of 50+ transliterated Tamil movie review sentences.
- TF-IDF vectorization and Logistic Regression classification.
- Streamlit UI with sentiment prediction, confidence score, and probability chart.
- Reusable prediction module for programmatic inference.

## Project Structure

- `app.py` - Streamlit interface.
- `model/train.py` - Training script that creates the `.pkl` artifacts.
- `model/predict.py` - Reusable prediction helpers.
- `requirements.txt` - Python dependencies.

## How to Run Locally

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Train the model and generate the `.pkl` files:

   ```bash
   python model/train.py
   ```

4. Launch the Streamlit app:

   ```bash
   streamlit run app.py
   ```

## Screenshot

Add a screenshot of the Streamlit interface here after running the app locally.

## Author

Built for Tamil movie review sentiment classification.