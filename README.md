# SMS Spam Detection with Bidirectional LSTM

This project converts the notebook experiment into a small Python application for training and using an SMS spam classifier.

## What it does

- Downloads the UCI SMS Spam Collection dataset
- Cleans and tokenizes SMS text
- Trains a Bidirectional LSTM model with TensorFlow/Keras
- Evaluates the model with accuracy, classification report, and confusion matrix
- Saves the trained model and tokenizer artifacts
- Predicts whether a new SMS message is `HAM` or `SPAM`
- Includes a small Streamlit web app for interactive predictions

## Project structure

```text
spam detect/
├── Experiment_5_RNN_—_SMS_Spam_Detection.ipynb
├── app.py
├── README.md
├── requirements.txt
└── src/
    └── spam_detector/
        ├── __init__.py
        ├── data.py
        ├── model.py
        ├── predict.py
        └── train.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model

```bash
python -m src.spam_detector.train
```

Training outputs are saved inside `artifacts/`:

- `artifacts/spam_lstm.keras`
- `artifacts/tokenizer.json`
- `artifacts/metrics.json`
- `artifacts/training_curves.png`
- `artifacts/confusion_matrix.png`

## Predict a message

After training:

```bash
python -m src.spam_detector.predict "Congratulations! You have won a free iPhone."
```

Example output:

```text
Message    : Congratulations! You have won a free iPhone.
Prediction : SPAM
Confidence : 0.9821
```

## Run the web app

After training:

```bash
streamlit run app.py
```

The app lets you paste an SMS message, view the predicted label, and inspect saved training metrics and plots if they exist.

## Notes

- The training script downloads the dataset directly from the UCI repository.
- If you want, I can also add a simple Streamlit or Flask web UI on top of this project.
