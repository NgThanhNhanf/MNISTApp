# Nhận diện chữ số viết tay với MNIST

Ứng dụng Streamlit cho phép chọn mô hình FNN hoặc CNN, viết chữ số từ 0 đến 9 trên canvas và xem dự đoán cùng xác suất của từng lớp. Canvas và kết quả được bố trí cạnh nhau.

## Chạy ứng dụng

Yêu cầu Python 3.10 trở lên. Mở terminal tại thư mục dự án, cài các thư viện:

```powershell
python -m pip install -r requirements.txt
```

Sau đó chạy:

```powershell
streamlit run app.py
```

Các file trọng số được đọc từ thư mục `model/`:

- `best_model_sgd.pth`: FNN có 784 đầu vào, 128 nút ẩn và 10 đầu ra.
- `best_model_cnn.pth`: CNN có một lớp tích chập và 10 đầu ra.

Ứng dụng nạp `state_dict` tương ứng khi bạn chọn mô hình.
