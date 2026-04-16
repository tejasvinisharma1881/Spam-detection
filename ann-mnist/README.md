# ANN MNIST Digit Classifier

This project is a Streamlit web app that predicts handwritten digits from uploaded images using a trained PyTorch ANN model.

## Files

- `app.py` - Streamlit application
- `ann_mnist1.pth` - trained ANN model weights
- `requirements.txt` - Python dependencies

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser.

## How it works

- Upload a digit image in `png`, `jpg`, or `jpeg` format
- The app converts it to grayscale and resizes it to `28x28`
- The image is inverted and normalized to match the MNIST training setup
- The model predicts the digit from `0` to `9`
- The app shows the confidence score for each class

## Optional files

If you later add any of these files in the same folder, the app will display them automatically:

- `loss.png`
- `confusion_matrix.png`
- `features.png`
- `report.txt`
