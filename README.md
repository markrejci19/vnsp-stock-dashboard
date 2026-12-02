# Vietnam Stock Prediction (VNSP)

Hệ thống Machine Learning dự đoán xu hướng thị trường **VN-Index** (3 trạng thái: `Bullish / Sideways / Bearish`, horizon 5 phiên) và dự đoán xác suất tăng kết hợp **xếp hạng điều chỉnh rủi ro** cho rổ cổ phiếu **VN100**.

- **Môi trường:** Tối ưu chạy trên **Google Colab** (chạy mượt trên CPU miễn phí).
- **Lưu trữ:** Toàn bộ dữ liệu lịch sử (`.parquet`), mô hình đã huấn luyện và báo cáo hằng ngày được lưu bền vững trên **Google Drive** (`/content/drive/MyDrive/VNSP`).
- **Tài liệu đặc tả chi tiết:** Xem [PROJECT_SPEC.md](PROJECT_SPEC.md).

---

## Hướng dẫn chạy trên Google Colab (3 bước)

1. **Tải dự án lên Google Drive:**
   - Copy toàn bộ thư mục dự án này lên Google Drive tại đường dẫn:
     `MyDrive/VNSP/`
2. **Mở và chạy lần lượt các Notebook trong thư mục `notebooks/` trên Google Colab:**
   - `01_data_pipeline.ipynb` — Mount Google Drive, tải lịch sử `VNINDEX`, `VN30`, `VN100`, 100 mã VN100 (qua `vnstock`) và dữ liệu vĩ mô (qua `yfinance`), làm sạch & lưu Parquet lên Drive.
   - `02_feature_engineering.ipynb` — Tính toàn bộ features 100% Point-in-Time (Technical, VN100 Market Breadth, Macro trễ múi giờ, Cross-Sectional Rank) và tạo nhãn 5 phiên.
   - `03_market_prediction.ipynb` — Huấn luyện **Market Model** (LightGBM + CatBoost + Temperature Calibration) theo chuẩn **Purged Walk-Forward**, lưu dự đoán Out-of-Fold và mô hình cuối lên Drive.
   - `04_stock_ranking.ipynb` — Huấn luyện **Stock Model** (VN100 Panel + OOF Market Regime), đánh giá ROC-AUC / Daily Rank IC / ICIR, tính bảng xếp hạng điều chỉnh rủi ro và lưu mô hình cuối lên Drive.
   - `05_backtest_evaluation.ipynb` — Chạy Backtest chuẩn thị trường Việt Nam (T+2.5, khớp `Open[t+1]`, phí/thuế ~0.6%/vòng, biên độ trần/sàn ±7% HOSE) và so sánh với `VN-Index` & `VN100 Equal-Weight`.
3. **Vận hành hằng ngày (1-Click sau 15:15 mỗi phiên giao dịch):**
   - Mở `06_daily_inference.ipynb` → chọn **Runtime → Run all**.
   - Hệ thống tự động cập nhật dữ liệu mới nhất lên Drive, dự báo xu hướng VN-Index 5 phiên tới, xếp hạng Top 15 / Bottom 10 cổ phiếu VN100 và xuất file `.csv` + báo cáo `.html` vào `MyDrive/VNSP/reports/daily/`.

---

## Cấu trúc thư mục

```text
VNSP/
├── PROJECT_SPEC.md
├── requirements.txt
├── config/config.yaml
├── src/
│   ├── utils/          # Mount Drive, Parquet I/O, lịch đáo hạn VN30F1M
│   ├── data/           # vnstock/yfinance adapter, incremental loader, HOSE cleaner
│   ├── features/       # Technical, VN100 Breadth, Stock Panel & Cross-Sectional Rank
│   ├── labeling/       # Market 3-class & Stock binary/rank 5-session targets
│   ├── models/         # Purged Walk-Forward splitter, Market & Stock Ensembles
│   ├── ranking/        # Risk Penalty & Regime-Aware Composite Scorer
│   ├── backtest/       # Vietnam HOSE Backtest Engine & Quant Metrics
│   └── reporting/      # Plotly charts & Daily HTML/CSV Report exporter
├── notebooks/          # 6 Google Colab notebooks (01 -> 06)
└── tests/              # End-to-end automated verification tests
```

> **Disclaimer:** Dự án phục vụ mục đích nghiên cứu khoa học dữ liệu và phân tích định lượng, không phải khuyến nghị đầu tư tài chính.
