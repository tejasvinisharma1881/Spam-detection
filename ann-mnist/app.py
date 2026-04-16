from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "ann_mnist1.pth"
OPTIONAL_ASSETS = {
    "Loss vs Epoch": APP_DIR / "loss.png",
    "Confusion Matrix": APP_DIR / "confusion_matrix.png",
    "Feature Visualization": APP_DIR / "features.png",
}
REPORT_PATH = APP_DIR / "report.txt"


class ANN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


@st.cache_resource
def load_model() -> ANN:
    model = ANN()
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
        ]
    )


def preprocess_image(image: Image.Image, invert: bool) -> tuple[torch.Tensor, Image.Image]:
    grayscale = ImageOps.grayscale(image)
    resized = grayscale.resize((28, 28))
    if invert:
        resized = ImageOps.invert(resized)

    tensor = build_transform()(resized)
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0), resized


def predict(model: ANN, image_tensor: torch.Tensor) -> tuple[int, torch.Tensor]:
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        prediction = int(torch.argmax(probabilities).item())
    return prediction, probabilities


def render_prediction_chart(probabilities: torch.Tensor) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(10), probabilities.numpy(), color="#2f6fed")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Confidence")
    ax.set_xticks(range(10))
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    plt.close(fig)


def render_optional_assets() -> None:
    st.header("Model Performance")
    for title, asset_path in OPTIONAL_ASSETS.items():
        st.subheader(title)
        if asset_path.exists():
            st.image(str(asset_path))
        else:
            st.info(f"{asset_path.name} was not provided with the project.")

    st.subheader("Classification Report")
    if REPORT_PATH.exists():
        st.text(REPORT_PATH.read_text(encoding="utf-8"))
    else:
        st.info("report.txt was not provided with the project.")


def main() -> None:
    st.set_page_config(page_title="MNIST Digit Classifier", page_icon="123", layout="centered")

    st.title("MNIST Digit Classifier")
    st.write("Upload a handwritten digit image and the ANN model will predict the number.")

    if not MODEL_PATH.exists():
        st.error("Model file ann_mnist1.pth was not found in the app folder.")
        st.stop()

    model = load_model()
    uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])
    invert_colors = st.checkbox("Invert colors for dark digit on light background", value=True)

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_tensor, preview = preprocess_image(image, invert=invert_colors)
        prediction, probabilities = predict(model, image_tensor)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        with col2:
            st.image(preview, caption="Processed 28x28 Input", width=180)

        st.subheader(f"Prediction: {prediction}")
        st.write("Confidence Scores")
        for digit, probability in enumerate(probabilities.tolist()):
            st.write(f"{digit}: {probability:.4f}")

        render_prediction_chart(probabilities)

    render_optional_assets()

    st.header("Model Info")
    st.write("Architecture: ANN (784 -> 64 -> 64 -> 32 -> 10)")
    st.write("Dataset: MNIST")
    st.write("Framework: PyTorch + Streamlit")


if __name__ == "__main__":
    main()
