from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from torch import nn


MODEL_DIR = Path(__file__).parent / "model"


class FNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(13 * 13 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


MODEL_SPECS: dict[str, tuple[type[nn.Module], Path]] = {
    "FNN": (FNN, MODEL_DIR / "best_model_sgd.pth"),
    "CNN": (CNN, MODEL_DIR / "best_model_cnn.pth"),
}


@st.cache_resource
def load_model(model_name: str) -> nn.Module:
    model_class, model_path = MODEL_SPECS[model_name]
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model = model_class()
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_canvas(image_data: np.ndarray) -> tuple[np.ndarray | None, Image.Image | None]:
    grayscale_image = Image.fromarray(image_data.astype(np.uint8)).convert("L")
    grayscale = np.asarray(grayscale_image)
    foreground = np.argwhere(grayscale > 20)

    if foreground.size == 0:
        return None, None

    top, left = foreground.min(axis=0)
    bottom, right = foreground.max(axis=0) + 1
    digit = grayscale_image.crop((left, top, right, bottom))

    scale = min(20 / digit.width, 20 / digit.height)
    resized_width = max(1, round(digit.width * scale))
    resized_height = max(1, round(digit.height * scale))
    digit = digit.resize((resized_width, resized_height), Image.Resampling.LANCZOS)

    mnist_image = Image.new("L", (28, 28), color=0)
    position = ((28 - resized_width) // 2, (28 - resized_height) // 2)
    mnist_image.paste(digit, position)

    pixels = np.asarray(mnist_image, dtype=np.float32) / 255.0
    return pixels, mnist_image


st.set_page_config(page_title="Nhận diện chữ số MNIST", page_icon="✍️", layout="wide")
st.title("Nhận diện chữ số viết tay")
st.write("Chọn mô hình, viết chữ số từ **0 đến 9**, rồi xem kết quả dự đoán.")

selected_model = st.selectbox("Chọn mô hình", options=list(MODEL_SPECS))
model_path = MODEL_SPECS[selected_model][1]
if not model_path.is_file():
    st.error(f"Không tìm thấy file mô hình: {model_path}")
    st.stop()

model = load_model(selected_model)
canvas_key = "mnist_canvas"
if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

canvas_column, result_column = st.columns([1, 1], gap="large")
with canvas_column:
    st.subheader("Vẽ chữ số")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=22,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"{canvas_key}_{st.session_state.canvas_version}",
    )

    if st.button("Xóa nét vẽ"):
        st.session_state.canvas_version += 1
        st.rerun()

with result_column:
    st.subheader(f"Kết quả - {selected_model}")
    if canvas_result.image_data is not None:
        pixels, mnist_image = preprocess_canvas(canvas_result.image_data)
        if pixels is None:
            st.info("Hãy viết một chữ số vào khung để bắt đầu.")
        else:
            input_tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
            with torch.inference_mode():
                probabilities = torch.softmax(model(input_tensor), dim=1)[0].numpy()

            prediction = int(probabilities.argmax())
            preview_column, prediction_column = st.columns([1, 2])
            with preview_column:
                st.image(mnist_image, caption="Ảnh 28 × 28", width=140)
            with prediction_column:
                st.metric("Dự đoán", prediction)
                st.write(f"Độ tin cậy: **{probabilities[prediction]:.1%}**")

            chart_data = pd.DataFrame(
                {"Xác suất": probabilities},
                index=[str(digit) for digit in range(10)],
            )
            st.bar_chart(chart_data, y="Xác suất", height=260)
