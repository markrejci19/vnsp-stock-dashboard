# PROJECT SPECIFICATION: VIETNAM STOCK PREDICTION (VNSP)

---

## 1. PROJECT OVERVIEW

Xây dựng hệ thống dự đoán xu hướng thị trường chứng khoán Việt Nam và xếp hạng cổ phiếu dựa trên Machine Learning.

- **Tên dự án:** Vietnam Stock Prediction (VNSP)
- **Phạm vi cổ phiếu (Universe):** Rổ cổ phiếu **VN100** (sàn HOSE — bao gồm VN30 và VNMidCap) và chỉ số **VN-Index**.
- **Môi trường vận hành:** Chạy hoàn toàn trên **Google Colab** (tương thích runtime miễn phí CPU / GPU T4), sử dụng **Google Drive** để lưu trữ bền vững dữ liệu, mô hình và báo cáo.

### Mục tiêu
Xây dựng hai nhóm mô hình chính có liên kết chặt chẽ với nhau:
1. **Market Prediction:**
   - Dự đoán xu hướng **VN-Index**.
   - Phân loại thị trường thành 3 trạng thái: **Bullish**, **Sideways**, **Bearish**.
   - **Horizon:** 5 phiên giao dịch tiếp theo (1 tuần giao dịch).
2. **Stock Prediction:**
   - Dự đoán **xác suất tăng/giảm** của từng cổ phiếu trong rổ **VN100** (horizon 5 phiên).
   - **Xếp hạng cổ phiếu** dựa trên sự kết hợp giữa xác suất tăng và các chỉ số rủi ro (Risk-Adjusted Ranking), có điều chỉnh theo trạng thái thị trường từ mô hình Market Prediction.

---

## 2. SYSTEM ARCHITECTURE & GOOGLE COLAB DESIGN

### 2.1. Kiến trúc luồng xử lý tổng thể

```mermaid
flowchart TD
    A["Data Sources<br/>(vnstock: VN100 & VN-Index, yfinance: Macro)"] --> B["Data Adapter & Incremental Cache<br/>(Parquet trên Google Drive)"]
    B --> C["Data Quality & Corporate Action Check<br/>(Adjusted OHLCV, Trần/Sàn HOSE ±7%)"]
    C --> D["Feature Engineering Pipeline<br/>(100% Point-in-Time)"]
    D --> E1["Market Features<br/>(VN-Index + VN100 Breadth + Macro)"]
    D --> E2["Stock Panel Features<br/>(Technical + Risk + Cross-Sectional Rank)"]
    E1 --> F1["Market Prediction Model<br/>(LightGBM / CatBoost 3-Class + Calibration)"]
    F1 -->|"Out-of-Fold Market Regime Probabilities"| E2
    E2 --> F2["Stock Prediction Model<br/>(LightGBM + CatBoost Ensemble)"]
    F2 --> G["Risk-Adjusted Ranking Engine<br/>(P_up + Risk Penalty + Regime Weighting)"]
    F1 --> G
    G --> H["Walk-Forward Backtest<br/>(T+2.5, Phí/Thuế VN, Trần/Sàn)"]
    G --> I["Daily Inference & Report<br/>(Top VN100 Watchlist + Market Signal + SHAP)"]
```

### 2.2. Thiết kế tối ưu riêng cho Google Colab & Lưu trữ Google Drive
Do Google Colab có đặc thù runtime tạm thời (reset sau khi ngắt kết nối) và giới hạn RAM/thời gian chạy, toàn bộ dữ liệu và kết quả của hệ thống được lưu trữ tập trung trên **Google Drive**:
1. **Persistent Storage trên Google Drive:** Mount `/content/drive/MyDrive/VNSP/` làm thư mục lưu trữ chính cho toàn bộ dữ liệu thô, feature cache (định dạng `.parquet` nhẹ và đọc nhanh gấp 10–20 lần CSV), trọng số mô hình và báo cáo hằng ngày.
2. **Cấu trúc thư mục chuẩn trên Google Drive:**
   ```text
   /content/drive/MyDrive/VNSP/
   ├── data/
   │   ├── raw/
   │   │   ├── vn100_symbols.parquet          # Danh sách mã VN100 & phân ngành ICB
   │   │   ├── vnindex.parquet                # OHLCV VN-Index, VN30, VN100
   │   │   ├── macro.parquet                  # S&P 500, DXY, USD/VND, US10Y, WTI
   │   │   └── stocks/                        # Lưu từng mã (FPT.parquet, VCB.parquet...) để checkpoint
   │   └── processed/
   │       ├── vn100_clean.parquet            # Panel OHLCV đã làm sạch & gắn cờ trần/sàn
   │       ├── market_features.parquet        # Bộ đặc trưng Market Model
   │       └── stock_features.parquet         # Bộ đặc trưng Stock Panel Model
   ├── models/
   │   ├── market/                            # Model weights + calibrator + metadata JSON
   │   └── stock/                             # LGBM/CatBoost weights + feature list
   └── reports/
       ├── backtest/                          # Equity curve, Tear sheet, metrics JSON
       └── daily/                             # daily_vn100_ranking_YYYYMMDD.csv & HTML report
   ```
3. **Incremental Data Update & Checkpoint:** Lần đầu tải lịch sử nhiều năm và lưu từng mã xuống `data/raw/stocks/`; các lần chạy sau chỉ tải bổ sung từ ngày giao dịch cuối cùng đã có trên Drive để tiết kiệm thời gian và tránh bị rate-limit từ API chứng khoán.
4. **Codebase tách biệt khỏi Notebook:** Toàn bộ logic xử lý nằm trong thư mục `src/` (module Python chuẩn, dễ kiểm thử và tái sử dụng); các Colab Notebook chỉ đóng vai trò điều phối (orchestration), mount Drive, cấu hình và hiển thị biểu đồ.
5. **Hiệu năng nhẹ:** Tập dữ liệu VN100 (~100 mã × ~1,750 phiên ≈ 175,000 dòng) chiếm chưa tới ~50–100 MB trên Google Drive và chạy mượt mà trên **Colab CPU miễn phí** (RAM < 4 GB, thời gian train toàn bộ pipeline < 5 phút), không bắt buộc phải mua Colab Pro.

---

## 3. DATA SPECIFICATION & UNIVERSE

### 3.1. Danh mục dữ liệu đầu vào

| Nhóm dữ liệu | Mã / Nguồn | Tần suất | Vai trò |
| :--- | :--- | :--- | :--- |
| **Chỉ số thị trường VN** | `VNINDEX`, `VN30`, `VN100` | Daily (1D) | Nhãn & features cho Market Model, tính Beta/Alpha |
| **Cổ phiếu mục tiêu** | Danh sách thành phần rổ **VN100** (~100 mã HOSE) | Daily (1D) | Tập huấn luyện Stock Model & tính Market Breadth |
| **Vĩ mô & Liên thị trường** *(tùy chọn bổ sung)* | S&P 500 (`^GSPC`), DXY (`DX-Y.NYB`), USD/VND (`VND=X`), US10Y (`^TNX`), Dầu WTI (`CL=F`) | Daily (1D) | Bối cảnh vĩ mô cho Market Model (áp dụng độ trễ phù hợp múi giờ Mỹ–Việt) |
| **Metadata ngành** | Phân ngành ICB (Ngân hàng, BĐS, Thép, Chứng khoán, Bán lẻ, CNTT...) | Static / Quarterly | Tính sức mạnh tương đối theo ngành và kiểm soát tập trung ngành |

### 3.2. Khoảng thời gian lịch sử
- **Giai đoạn khuyến nghị:** Từ **`2018-01-01`** đến hiện tại (~7–9 năm giao dịch, ~1,750–2,200 phiên).
- **Lý do chọn mốc 2018:** Đủ dài để mô hình học đầy đủ các pha thị trường đặc trưng của Việt Nam: đỉnh & điều chỉnh (2018–2019), COVID & siêu sóng tăng (2020–2021), thị trường giá xuống mạnh (2022), giai đoạn hồi phục/tích lũy phân hóa (2023–nay).

### 3.3. Nguồn dữ liệu & Cơ chế chịu lỗi (Data Adapter Pattern)
Thư viện dữ liệu chứng khoán Việt Nam có thể thay đổi API hoặc giới hạn tốc độ truy vấn (rate limit). Hệ thống thiết kế lớp trừu tượng `MarketDataProvider`:
- **Nguồn chính:** Thư viện `vnstock` (hỗ trợ các nguồn VCI / TCBS / SSI tùy phiên bản hiện hành và API key nếu có) + `yfinance` cho chỉ số quốc tế.
- **Cơ chế chống lỗi khi kéo 100 mã trên Colab:**
  - Request tuần tự theo batch có `sleep(0.5–1.5s)` + Exponential Backoff khi gặp HTTP 429/5xx.
  - Lưu checkpoint từng mã ngay sau khi tải thành công; nếu Colab ngắt kết nối giữa chừng, chạy lại sẽ tự động bỏ qua các mã đã tải.
  - Hỗ trợ chế độ `Offline/Snapshot Mode`: đọc trực tiếp từ bộ Parquet đã lưu sẵn trên Google Drive.

### 3.4. Quy tắc làm sạch & Đặc thù thị trường Việt Nam
1. **Giá điều chỉnh (Adjusted OHLCV):** Bắt buộc sử dụng giá đã điều chỉnh cổ tức tiền mặt, cổ phiếu thưởng và phát hành thêm để không tạo ra cú rơi giá giả tại ngày giao dịch không hưởng quyền.
2. **Làm sạch dữ liệu lỗi:** Loại bỏ các phiên có `Close <= 0`, `Volume < 0`, hoặc `High < Low`; đồng bộ hóa toàn bộ cổ phiếu theo lịch giao dịch chuẩn của `VNINDEX` (xử lý ngày nghỉ lễ Việt Nam).
3. **Đánh dấu phiên Trần / Sàn (±7% HOSE):** Tính biến cờ `is_ceiling` (tăng $\ge +6.7\%$ và `Close == High`) và `is_floor` (giảm $\le -6.7\%$ và `Close == Low`). Đây là đặc trưng quan trọng cả cho mô hình lẫn mô phỏng khớp lệnh trong backtest.
4. **Lọc chất lượng tối thiểu:** Loại bỏ quan sát của một cổ phiếu nếu cổ phiếu đó có ít hơn 60 phiên lịch sử tính đến ngày $t$, hoặc bị đình chỉ giao dịch (`Volume == 0` liên tiếp).
5. **Lưu ý về Survivorship Bias (Thiên lệch sống sót):** Do danh sách VN100 công khai miễn phí thường là danh sách tại thời điểm hiện tại, việc dùng danh sách này cho lịch sử quá khứ sẽ có một mức độ survivorship bias nhất định. Hệ thống cần:
   - Ghi nhận rõ giả định này trong báo cáo backtest.
   - Thiết kế cấu trúc bảng `universe_constituents(date, symbol)` để có thể dễ dàng nạp danh sách VN100 lịch sử theo từng kỳ cơ cấu (tháng 1 và tháng 7 hằng năm) ở giai đoạn nâng cao mà không phải sửa pipeline.

---

## 4. TARGET DEFINITION & LABELING STRATEGY

### 4.1. Quy ước thời điểm dự đoán (Chống Look-Ahead Bias)
- Mô hình chạy **sau giờ đóng cửa phiên $t$** (sau 15:00 giờ Việt Nam), chỉ sử dụng dữ liệu từ phiên $t$ trở về trước.
- **Lợi suất kỳ vọng 5 phiên ($H = 5$):**
  - **Giá vào lệnh thực tế (Backtest / Execution):** $Open_{t+1}$ (giá mở cửa phiên kế tiếp — phản ánh đúng khả năng giao dịch thực tế).
  - **Lợi suất 5 phiên chuẩn:**
    $$R_{t \to t+5} = \frac{Close_{t+5}}{Close_t} - 1 \quad \text{(hoặc } \frac{Close_{t+5}}{Open_{t+1}} - 1 \text{ cho biến thể khớp lệnh mở cửa)}$$
  - *Lưu ý:* Trong quá trình huấn luyện, hệ thống hỗ trợ cấu hình `entry_price: "close_t"` hoặc `"open_t1"` trong file `config.yaml`, nhưng **backtest đánh giá cuối cùng bắt buộc dùng `open_t1`** để tránh lợi suất ảo.

### 4.2. Nhãn cho Market Prediction (VN-Index, $H = 5$)
Phân loại đa lớp (3 classes): `0 = Bearish`, `1 = Sideways`, `2 = Bullish`.

Hỗ trợ 2 chế độ gán nhãn (có thể so sánh trong thực nghiệm):
1. **Chế độ Baseline — Ngưỡng cố định (Fixed Threshold):**
   - **Bullish (2):** $R_{\text{VNI}, t \to t+5} > +1.5\%$
   - **Sideways (1):** $-1.5\% \le R_{\text{VNI}, t \to t+5} \le +1.5\%$
   - **Bearish (0):** $R_{\text{VNI}, t \to t+5} < -1.5\%$
2. **Chế độ Khuyến nghị — Ngưỡng động theo biến động (Volatility-Adjusted Threshold):**
   - Đặt ngưỡng $\tau_t = \text{clip}(k \cdot \sigma_{\text{VNI}, 20d}(t) \cdot \sqrt{5},\; 0.010,\; 0.030)$ với $k \approx 0.5$.
   - **Bullish:** $R > +\tau_t$, **Bearish:** $R < -\tau_t$, **Sideways:** trong đoạn $[-\tau_t, +\tau_t]$.
   - *Ưu điểm:* Khi thị trường trầm lắng (2019), biến động +1.2% đã là sóng tăng rõ rệt; khi thị trường biến động dữ dội (2022), biến động ±1.5% chỉ là nhiễu. Ngưỡng động giúp 3 lớp cân bằng hơn qua các chu kỳ.

### 4.3. Nhãn cho Stock Prediction (VN100, $H = 5$)
Để mô hình cổ phiếu thực sự tách biệt được *cổ phiếu tốt* thay vì chỉ sao chép xu hướng VN-Index, hệ thống định nghĩa:

- **Nhãn chính — Xác suất tăng có biên chi phí (Absolute Up with Cost Buffer):**
  $$y_{i,t}^{\text{abs}} = \mathbb{I}\!\left(R_{i, t \to t+5} > +0.8\%\right)$$
  *(Ngưỡng $+0.8\%$ cao hơn tổng phí + thuế giao dịch vòng tròn ~0.4%–0.5%, giúp xác suất $P(\text{Up})$ phản ánh khả năng có lãi thực sau chi phí).*
- **Nhãn bổ trợ / So sánh — Xác suất vượt trội thị trường (Relative Outperformance / Alpha):**
  $$y_{i,t}^{\text{rel}} = \mathbb{I}\!\left(R_{i, t \to t+5} - R_{\text{VNI}, t \to t+5} > 0\right)$$
- **Nhãn phụ cho Ranking (Phase 2 — Learning-to-Rank):**
  - Phân vị lợi suất điều chỉnh rủi ro trong rổ VN100 tại ngày $t$: chia thành 5 mức độ liên quan (`0..4`) theo $R_{i, t \to t+5} / \sigma_{i, 20d}$ để huấn luyện `LGBMRanker`.

---

## 5. FEATURE ENGINEERING

**Nguyên tắc bắt buộc:** 100% đặc trưng phải là **Point-in-Time**. Mọi thao tác chuẩn hóa (mean/std, min/max, percentile) chỉ được tính trên cửa sổ quá khứ hoặc trong nội bộ 1 ngày giao dịch $t$ (cross-sectional), tuyệt đối không tính trên toàn bộ chuỗi thời gian.

### 5.1. Nhóm đặc trưng cho Market Prediction (VN-Index)
Vì VN-Index chỉ có ~1,750–2,200 dòng dữ liệu, bộ đặc trưng cần **cô đọng, giàu thông tin (khoảng 25–40 features)** để tránh overfitting:

1. **Động lượng & Xu hướng VN-Index:**
   - Lợi suất quá khứ: `ret_1d`, `ret_3d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d`.
   - Tỷ lệ giá so với đường trung bình: `close / EMA10 - 1`, `close / EMA20 - 1`, `close / MA50 - 1`, `close / MA200 - 1`, `EMA10 / EMA50 - 1`.
   - Chỉ báo kỹ thuật: `RSI_14`, `MACD_hist_norm`, `ADX_14`, `Drawdown_from_60d_high`.
2. **Biến động & Dòng tiền thị trường:**
   - `Realized_Vol_10d`, `Realized_Vol_20d`, `Vol_Ratio_10_60` (`Vol_10d / Vol_60d`).
   - `ATR_14_pct`, `Bollinger_Width_20d`, `Bollinger_PctB`.
   - `Volume_Ratio_20d` (`Vol_t / MA20_Vol`), `OBV_Slope_10d`, biến động GTGD so với trung bình 20 phiên.
3. **Độ rộng thị trường (Market Breadth — Tính trực tiếp từ rổ VN100):**
   - *Đây là nguồn tín hiệu giá trị cao giúp phát hiện phân kỳ đỉnh/đáy sớm hơn bản thân VN-Index:*
   - `pct_above_MA20`, `pct_above_MA50`, `pct_above_MA200`: tỷ lệ mã VN100 nằm trên các đường MA.
   - `advance_decline_ratio`: tỷ lệ số mã tăng / số mã giảm trong ngày (và trung bình 5 phiên).
   - `pct_new_high_20d` trừ `pct_new_low_20d`.
   - `ceiling_minus_floor_count`: số mã tăng trần trừ số mã giảm sàn (±7%) trong VN100.
   - `vn100_return_dispersion`: độ lệch chuẩn lợi suất ngày của 100 mã (đo mức độ phân hóa hay bán tháo đồng loạt).
   - `vn30_vs_vn100_rel_5d`: sức mạnh tương đối giữa nhóm trụ VN30 và nhóm MidCap.
4. **Vĩ mô & Liên thị trường (dịch lùi 1 phiên theo múi giờ Mỹ -> Việt Nam):**
   - `sp500_ret_1d`, `sp500_ret_5d`, `dxy_ret_5d`, `usdvnd_ret_5d`, `us10y_diff_5d`.
5. **Đặc trưng Lịch (Calendar):**
   - `day_of_week`, `is_near_vn30_expiry` (cách Thứ Năm tuần thứ 3 của tháng $\le 2$ phiên — ngày đáo hạn phái sinh VN30F1M thường gây nhiễu động mạnh).

### 5.2. Nhóm đặc trưng cho Stock Prediction (VN100)
Tập panel (~175,000 dòng) cho phép sử dụng khoảng **45–60 features** giàu ngữ cảnh:

1. **Giá & Động lượng cổ phiếu:**
   - `ret_1d`, `ret_3d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d`.
   - Khoảng cách tới MA: `dist_MA10`, `dist_MA20`, `dist_MA50`, `dist_MA200`.
   - Chỉ báo: `RSI_14`, `MACD_hist_norm`, `Stoch_K_14`, `CCI_20`, `MFI_14`, vị trí giá trong biên độ 20 ngày và 60 ngày (`pos_in_20d_range`, `pos_in_60d_range`).
   - Cấu trúc nến: thân nến chuẩn hóa `(Close - Open) / Open`, bóng nến trên/dưới, gap mở cửa `(Open_t - Close_{t-1}) / Close_{t-1}`.
2. **Khối lượng & Thanh khoản:**
   - `vol_ratio_5d`, `vol_ratio_20d`, `vol_zscore_20d`.
   - `log_turnover_20d` ($\log(\text{trung bình GTGD 20 phiên})$).
   - `amihud_illiquidity_20d`: $\text{mean}_{20}(|R_t| / \text{Turnover}_t)$ — đo độ trượt giá khi dòng tiền lớn vào/ra.
   - `pv_corr_10d`: tương quan giá–khối lượng 10 phiên.
3. **Biến động & Rủi ro đuôi (Volatility & Risk Features):**
   - `realized_vol_10d`, `realized_vol_20d`, `realized_vol_60d`.
   - `downside_vol_20d`: độ lệch chuẩn của các phiên giảm trong 20 phiên gần nhất.
   - `atr_14_pct`, `max_drawdown_20d`, `max_drawdown_60d`, `return_skew_20d`.
   - `floor_count_20d`, `ceiling_count_20d`: số phiên giảm sàn/tăng trần trong 20 phiên.
4. **Sức mạnh tương đối (Relative Strength vs Market & Sector):**
   - `beta_60d` (với VN-Index), `alpha_20d` (lợi suất dư sau khi trừ $\beta \cdot R_{\text{VNI}}$).
   - `rs_vni_5d`, `rs_vni_20d`: chênh lệch lợi suất so với VN-Index.
   - `rs_sector_5d`, `rs_sector_20d`: chênh lệch lợi suất so với trung bình nhóm ngành ICB của chính mã đó.
5. **Cross-Sectional Rank Features (Cực kỳ quan trọng cho Ranking):**
   - Tại mỗi ngày giao dịch $t$, tính thứ hạng phần trăm (`rank(pct=True)` trong khoảng $[0, 1]$) trên toàn bộ 100 mã VN100 cho các đặc trưng cốt lõi:
     - `cs_rank_ret_5d`, `cs_rank_ret_20d`, `cs_rank_rsi_14`, `cs_rank_vol_20d`, `cs_rank_vol_ratio_20d`, `cs_rank_turnover_20d`, `cs_rank_rs_vni_20d`.
   - Giúp mô hình cây quyết định nhận diện cổ phiếu dẫn dắt (leader) so với mặt bằng chung VN100 tại đúng thời điểm đó.
6. **Ngữ cảnh Thị trường (Market Regime Context — Không Leakage):**
   - Nối 3 cột xác suất `mkt_prob_bull`, `mkt_prob_sideways`, `mkt_prob_bear` từ Market Prediction Model vào bảng Stock features.
   - **Quy tắc chống leakage:** Trong tập Train của Stock Model, xác suất thị trường **bắt buộc phải là dự đoán Out-of-Fold (expanding walk-forward)** của Market Model, không bao giờ dùng dự đoán in-sample.

---

## 6. MODELING STRATEGY

### 6.1. Nhóm 1: Market Prediction Model (VN-Index 3-Class)
Do số lượng mẫu ngày không lớn (~1,750–2,200 mẫu) và mức độ nhiễu cao, ưu tiên các mô hình có regularization chặt và khả năng hiệu chỉnh xác suất tốt:

1. **Baseline Model:** `LogisticRegression` (chuẩn hóa `StandardScaler` trong pipeline, `class_weight="balanced"`, `C` tinh chỉnh bằng walk-forward) — dùng để xác minh bộ feature thực sự có tín hiệu vượt trội ngẫu nhiên.
2. **Primary Models (Ensemble mềm):**
   - **LightGBM Multiclass (`objective="multiclass"`, `num_class=3`):** Giới hạn độ sâu (`max_depth=3..5`, `num_leaves=7..15`, `min_child_samples=30..50`, `colsample_bytree=0.7`, `reg_alpha`, `reg_lambda`) để chống học thuộc nhiễu.
   - **CatBoost Multiclass (`loss_function="MultiClass"`):** Hoạt động ổn định với dữ liệu bảng ít mẫu nhờ cây đối xứng (`oblivious trees`, `depth=4..5`, `l2_leaf_reg=5..15`).
3. **Hiệu chỉnh xác suất (Probability Calibration) & Ensemble:**
   - Kết hợp xác suất trung bình có trọng số (ví dụ `0.5 * LGBM + 0.5 * CatBoost`) và hiệu chỉnh bằng Temperature Scaling / Platt Scaling trên tập validation.
4. **Đầu ra của Market Model tại ngày $t$:**
   - Vector xác suất: $[P(\text{Bearish}),\; P(\text{Sideways}),\; P(\text{Bullish})]$.
   - Nhãn dự đoán `Market_Regime` và độ tin cậy `Confidence = max(P) - second_max(P)`.
   - Chỉ số điểm thị trường liên tục: $\text{MarketScore}_t = P(\text{Bullish}) - P(\text{Bearish}) \in [-1, +1]$.

### 6.2. Nhóm 2: Stock Prediction Model (VN100)
1. **Baseline Model:** `LogisticRegression` trên bộ Cross-Sectional features.
2. **Primary Models (Ensemble):**
   - **LightGBM Classifier (`objective="binary"`):** Nhanh, xử lý tốt tương tác phi tuyến, hỗ trợ trọng số mẫu theo thời gian (**Time Decay Sample Weighting** — cho trọng số cao hơn với dữ liệu 2–3 năm gần nhất để thích nghi với cấu trúc thị trường mới).
   - **CatBoost Classifier** (hoặc **XGBoost Classifier**): Đa dạng hóa lỗi dự đoán, giảm phương sai của xác suất đầu ra.
   - Xác suất dự đoán cuối cùng:
     $$P(\text{Up}_{i,t}) = 0.5 \cdot P_{\text{LGBM}}(\text{Up}_{i,t}) + 0.5 \cdot P_{\text{CatBoost}}(\text{Up}_{i,t})$$
3. **Mở rộng nâng cao (Phase 2 — Learning-to-Rank):**
   - Huấn luyện thêm **`LGBMRanker` (`objective="lambdarank"`)** với `group` là số mã VN100 trong từng ngày giao dịch $t$, tối ưu trực tiếp chất lượng xếp hạng Top 10–15 cổ phiếu tốt nhất thay vì chỉ phân loại nhị phân độc lập.
4. **Chọn lọc đặc trưng & Chống Overfitting:**
   - Loại bỏ feature có tương quan cặp $|r| > 0.95$ và các feature có permutation/SHAP importance $\approx 0$ trên tập validation.
   - Dùng Early Stopping trên tập validation theo thời gian (có purge gap 5 phiên).
   - Tối ưu siêu tham số bằng **Optuna** với số trial vừa phải (30–50 trials/model để chạy gọn trên Colab).

---

## 7. RISK METRICS & STOCK RANKING ENGINE

Mục tiêu không chỉ tìm cổ phiếu có xác suất tăng cao nhất, mà là cổ phiếu có **tỷ lệ lợi nhuận kỳ vọng / rủi ro hấp dẫn nhất** phù hợp với trạng thái VN-Index.

### 7.1. Bộ chỉ số rủi ro cho từng cổ phiếu VN100 tại ngày $t$

| Chỉ số rủi ro | Định nghĩa | Ý nghĩa |
| :--- | :--- | :--- |
| **`Volatility_20d`** | $\sigma(R_{t-19..t}) \cdot \sqrt{252}$ | Độ biến động tổng thể quy năm |
| **`Downside_Vol_20d`** | $\sqrt{\text{mean}(\min(R, 0)^2)} \cdot \sqrt{252}$ | Biến động chiều giảm (tránh phạt cổ phiếu tăng mạnh) |
| **`Max_Drawdown_60d`** | Mức sụt giảm sâu nhất từ đỉnh trong 60 phiên | Đo rủi ro kẹp hàng / xu hướng gãy nền |
| **`Beta_60d`** | $\text{Cov}(R_i, R_{\text{VNI}}) / \text{Var}(R_{\text{VNI}})$ | Độ nhạy với cú sập của VN-Index |
| **`Limit_Down_Risk`** | Số phiên giảm sàn ($\le -6.7\%$) trong 60 phiên | Đo rủi ro mất thanh khoản bán đặc thù HOSE |
| **`Liquidity_20d`** | GTGD trung bình 20 phiên (tỷ VND) | Điều kiện lọc cứng (Hard Filter): ưu tiên mã có GTGD $\ge 10\text{–}20$ tỷ VND/phiên |

### 7.2. Công thức Xếp hạng Cổ phiếu (Risk-Adjusted Composite Score)

Tại mỗi ngày giao dịch $t$, trên tập các mã VN100 đạt điều kiện thanh khoản tối thiểu:
1. Chuẩn hóa theo phần trăm trong rổ VN100 (`Percentile Rank` $\in [0, 1]$):
   - $S_{\text{prob}}(i) = \text{Rank}_{\text{pct}}\!\left(P(\text{Up}_{i,t})\right)$ (càng cao càng tốt)
   - $\text{RiskPenalty}(i) = 0.35 \cdot \text{Rank}_{\text{pct}}(\text{Vol}_{20d}) + 0.35 \cdot \text{Rank}_{\text{pct}}(\text{DownsideVol}_{20d}) + 0.20 \cdot \text{Rank}_{\text{pct}}(|\text{MDD}_{60d}|) + 0.10 \cdot \text{Rank}_{\text{pct}}(\text{LimitDownRisk})$
2. Tính điểm tổng hợp có điều chỉnh theo trạng thái thị trường (Regime-Aware Weighting):
   $$\text{CompositeScore}_{i,t} = w_p(\text{Regime}_t) \cdot S_{\text{prob}}(i) - w_r(\text{Regime}_t) \cdot \text{RiskPenalty}(i)$$

| Trạng thái VN-Index dự đoán | Trọng số Xác suất ($w_p$) | Trọng số Rủi ro ($w_r$) | Khuyến nghị Tỷ trọng Cổ phiếu | Ràng buộc bổ sung |
| :--- | :---: | :---: | :---: | :--- |
| **Bullish** | `0.75` | `0.25` | `80% – 100%` | Tối đa 30% vào 1 nhóm ngành ICB |
| **Sideways** | `0.60` | `0.40` | `40% – 60%` | Ưu tiên cổ phiếu có `Beta <= 1.2`, tránh mua đuổi quá mua (`RSI > 75`) |
| **Bearish** | `0.35` | `0.65` | `0% – 20%` (Ưu tiên giữ tiền mặt) | Chỉ xét mã `P(Up) > 0.60` và thuộc nhóm phòng thủ (`Beta < 0.9`) |

3. **Xếp hạng đầu ra:** Sắp xếp giảm dần theo `CompositeScore` từ `Rank #1` đến `#100`, đồng thời phân nhóm hành động gợi ý (`Tier A: Top 10`, `Tier B: Top 11–25`, `Neutral`, `Avoid: Bottom 20`).

---

## 8. VALIDATION, EVALUATION & BACKTESTING

### 8.1. Chiến lược chia tập dữ liệu: Purged Walk-Forward Validation
**Tuyệt đối cấm** dùng `train_test_split(shuffle=True)` hoặc K-Fold thông thường vì dữ liệu chuỗi thời gian có tính tự tương quan và nhãn 5 phiên chồng lấn nhau.

- **Thiết kế Expanding Walk-Forward:**
  - Cửa sổ Train tối thiểu: **3 năm** (~750 phiên).
  - **Purge / Embargo Gap:** Bỏ qua **5 phiên** (= horizon $H$) giữa tập Train và Validation, và giữa Validation và Test để đảm bảo nhãn của phiên cuối tập trước không chứa giá của tập sau.
  - Cửa sổ Validation: **6 tháng** (~125 phiên — dùng cho Early Stopping & Calibration).
  - Cửa sổ Test Out-of-Sample (OOS): **6 tháng** (~125 phiên), sau đó trượt tịnh tiến thêm 6 tháng và lặp lại đến hiện tại.
- Toàn bộ kết quả đánh giá và đường cong vốn backtest đều phải được tổng hợp trên **chuỗi dự đoán Out-of-Sample nối tiếp nhau** (ví dụ giai đoạn OOS từ `2021-07` đến `2026`).

### 8.2. Chỉ số đánh giá mô hình (Model Metrics)

**1. Đánh giá Market Prediction Model:**
- **Phân loại:** Macro F1-Score, Balanced Accuracy, Multi-class Log-Loss, Confusion Matrix 3×3.
- **Độ tin cậy xác suất:** Brier Score / Calibration Curve.
- **Độ chính xác kinh tế (Quan trọng nhất):** Trung bình lợi suất thực tế 5 phiên của VN-Index ứng với từng nhãn dự đoán phải thỏa mãn thứ tự đơn điệu:
  $$\mathbb{E}[R_{5d} \mid \text{Bullish}] > \mathbb{E}[R_{5d} \mid \text{Sideways}] > \mathbb{E}[R_{5d} \mid \text{Bearish}]$$

**2. Đánh giá Stock Prediction & Ranking Model:**
- **Phân loại:** ROC-AUC, PR-AUC, Log-Loss, Brier Score.
- **Chất lượng xếp hạng (Quantitative Finance Standard):**
  - **Daily Rank IC (Information Coefficient):** Hệ số tương quan Spearman giữa `CompositeScore` (hoặc `P_up`) và lợi suất thực tế 5 phiên trên rổ VN100 tại mỗi ngày $t$. Mục tiêu khả thi tốt: `Mean Rank IC > 0.03 – 0.05`.
  - **ICIR:** $\text{Mean}(\text{IC}) / \text{Std}(\text{IC})$ (đo độ ổn định của tín hiệu theo thời gian).
  - **Decile / Quintile Spread:** Lợi suất trung bình của Top 10% (Top 10 mã) trừ Bottom 10% (10 mã cuối bảng).
  - **Hit Rate@Top10:** Tỷ lệ cổ phiếu trong Top 10 thực sự tăng giá sau 5 phiên.

### 8.3. Thiết kế Backtest sát thực tế thị trường Việt Nam
1. **Chu kỳ tái cơ cấu (Rebalance):** Mỗi **5 phiên giao dịch** (phù hợp với horizon dự đoán 5 phiên và tuân thủ hoàn toàn quy định thanh toán **T+2.5** của HOSE).
2. **Mô phỏng khớp lệnh (Execution Rules):**
   - Tín hiệu sinh sau phiên $t$ -> Đặt lệnh tại **`Open[t+1]`**.
   - **Ràng buộc biên độ trần/sàn HOSE (±7%):**
     - Không thể mua nếu cổ phiếu mở cửa ở giá trần (`Open[t+1] >= 1.067 * Close[t]` và không có biên dao động dưới giá trần).
     - Không thể bán nếu cổ phiếu bị bán sàn trắng bên mua (`High[t+1] <= 0.933 * Close[t]`) -> buộc giữ sang phiên kế tiếp.
3. **Chi phí giao dịch & Thuế Việt Nam:**
   - Phí môi giới mua: `0.15%`
   - Phí môi giới bán: `0.15%` + Thuế TNCN bán chứng khoán: `0.10%`
   - Trượt giá (Slippage) ước tính: `0.10%` mỗi chiều (tổng chi phí khứ hồi ~**`0.55%–0.60%`**).
4. **Chiến lược so sánh (Strategy vs Benchmarks):**
   - **Chiến lược A (Pure Stock Top-10):** Luôn nắm giữ 10 mã điểm cao nhất (tỷ trọng đều hoặc nghịch đảo biến động `Inverse Volatility`), tái cơ cấu mỗi 5 phiên.
   - **Chiến lược B (Regime-Aware VNSP — Chiến lược chính):** Kết hợp Top-10 Stock Ranking với điều tiết tỷ trọng tiền mặt theo Market Prediction (`Bullish: 100%`, `Sideways: 50%`, `Bearish: 0%`).
   - **Benchmarks đối chiếu:**
     1. `VN-Index Buy & Hold`
     2. `VN100 Equal-Weight` (trung bình đều 100 mã)
5. **Chỉ số hiệu suất tài chính (Portfolio KPIs):** CAGR, Annualized Volatility, Sharpe Ratio (so với lãi suất phi rủi ro VN ~4%/năm), Sortino Ratio, Max Drawdown (MDD), Calmar Ratio, Win Rate theo tuần, và Portfolio Turnover.

---

## 9. TECH STACK & PROJECT STRUCTURE

### 9.1. Công nghệ & Thư viện (Tương thích 100% Google Colab)
- **Ngôn ngữ:** Python 3.10+
- **Thu thập dữ liệu:** `vnstock`, `yfinance`
- **Xử lý dữ liệu & Lưu trữ:** `pandas`, `numpy`, `pyarrow` (Parquet), `pyyaml`
- **Machine Learning & Explainability:** `scikit-learn`, `lightgbm`, `catboost`, `optuna`, `shap`, `scipy`
- **Trực quan hóa & Báo cáo:** `plotly`, `matplotlib`, `seaborn`

### 9.2. Cấu trúc thư mục dự án
Có thể quản lý mã nguồn trên GitHub (hoặc trực tiếp trong Google Drive) và clone/mount vào Colab:

```text
VNSP/
├── PROJECT_SPEC.md                 # Bản đặc tả hệ thống (file này)
├── requirements.txt                # Danh sách thư viện cài đặt trên Colab
├── config/
│   └── config.yaml                 # Toàn bộ tham số (ngày bắt đầu, ngưỡng label, phí, trọng số risk)
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── io.py                   # Mount Google Drive, đọc/ghi Parquet & Artifact
│   │   └── calendar_vn.py          # Xử lý ngày giao dịch VN, ngày đáo hạn phái sinh
│   ├── data/
│   │   ├── provider.py             # Data Adapter (vnstock + yfinance + retry/backoff)
│   │   ├── loader.py               # Tải & cập nhật incremental VN100 + VN-Index + Macro
│   │   └── cleaner.py              # Làm sạch giá, gắn cờ trần/sàn, lọc thanh khoản
│   ├── features/
│   │   ├── technical.py            # Chỉ báo kỹ thuật & biến động thuần numpy/pandas
│   │   ├── market_features.py      # Features VN-Index + VN100 Breadth + Macro
│   │   └── stock_features.py       # Panel features + Cross-Sectional Rank + OOF Regime
│   ├── labeling/
│   │   └── targets.py              # Tạo nhãn 5 phiên (Market 3-class & Stock binary/rank)
│   ├── models/
│   │   ├── splitter.py             # Purged & Embargoed Walk-Forward Splitter
│   │   ├── market_model.py         # Train/Calibrate/Predict Market Model (LGBM + CatBoost)
│   │   └── stock_model.py          # Train/Predict Stock Model (LGBM + CatBoost + Ranker)
│   ├── ranking/
│   │   ├── risk_metrics.py         # Tính Vol, Downside Vol, MDD, Beta, Limit Risk
│   │   └── scorer.py               # Tính Composite Score & Regime-Aware Allocation
│   ├── backtest/
│   │   ├── engine.py               # Backtest T+2.5, khớp Open[t+1], phí/thuế VN, trần/sàn
│   │   └── metrics.py              # Sharpe, Sortino, MDD, IC/ICIR, Decile analysis
│   └── reporting/
│       └── dashboard.py            # Xuất bảng xếp hạng, biểu đồ Plotly, SHAP explanation
├── notebooks/                      # Chạy trực tiếp trên Google Colab
│   ├── 01_data_pipeline.ipynb      # Tải/cập nhật dữ liệu VN100 & VN-Index lên Drive
│   ├── 02_feature_engineering.ipynb# Tạo Feature Store & kiểm tra Data Leakage
│   ├── 03_market_prediction.ipynb  # Huấn luyện, đánh giá Walk-Forward Market Model
│   ├── 04_stock_ranking.ipynb      # Huấn luyện Stock Model, tính IC & Ranking VN100
│   ├── 05_backtest_evaluation.ipynb# Chạy Backtest đầy đủ & so sánh Benchmarks
│   └── 06_daily_inference.ipynb    # Notebook "1-Click" chạy mỗi ngày sau 15:15
└── drive_outputs/ (trên Google Drive)
    ├── data/
    │   ├── raw/                    # OHLCV từng mã + VN-Index + Macro (.parquet)
    │   └── processed/              # Feature Store đã làm sạch (.parquet)
    ├── models/                     # Model weights (.pkl / .txt / .cbm) + metadata JSON
    └── reports/                    # Báo cáo hằng ngày (CSV, HTML interactive report)
```

---

## 10. DAILY INFERENCE WORKFLOW & DELIVERABLES

Sau khi hệ thống được huấn luyện xong, người dùng chỉ cần mở **`06_daily_inference.ipynb`** trên Google Colab sau 15:15 mỗi ngày giao dịch (hoặc cuối tuần) và nhấn **Run All** (~2–4 phút):

1. **Bước 1:** Tự động mount Google Drive và cập nhật dữ liệu OHLCV mới nhất cho VN-Index, VN100 và Macro.
2. **Bước 2:** Tính lại bộ features cho phiên hiện tại và gọi Market Model + Stock Model đã lưu (định kỳ 1–3 tháng mới cần retrain lại toàn bộ).
3. **Bước 3:** Xuất 3 sản phẩm đầu ra trực quan trên Colab và lưu về Google Drive:
   - **Báo cáo Thị trường (Market Signal Card):**
     - Xu hướng VN-Index 5 phiên tới: `Bullish / Sideways / Bearish` + biểu đồ xác suất 3 trạng thái.
     - Tóm tắt Market Breadth (% VN100 > MA20/MA50, số mã tăng/giảm, số mã trần/sàn).
     - Khuyến nghị tỷ trọng cổ phiếu / tiền mặt tham khảo.
   - **Bảng Xếp hạng VN100 (`daily_vn100_ranking_YYYYMMDD.csv`):**
     - Các cột: `Rank`, `Symbol`, `Sector`, `Close`, `P_Up_5d (%)`, `Vol_20d (%)`, `Downside_Vol_20d (%)`, `MDD_60d (%)`, `Beta_60d`, `Turnover_20d (B VND)`, `Risk_Score`, `Composite_Score`, `Tier`.
     - Hiển thị bảng **Top 15 Cổ phiếu triển vọng nhất** và **Bottom 10 Cổ phiếu rủi ro cao nhất**.
   - **Giải thích quyết định (Explainability):**
     - Biểu đồ **SHAP Top Drivers** giải thích vì sao VN-Index được dự báo trạng thái hiện tại và vì sao Top 5 cổ phiếu dẫn đầu bảng xếp hạng.

---

## 11. RISKS, LIMITATIONS & IMPLEMENTATION ROADMAP

### 11.1. Rủi ro kỹ thuật & thị trường cần lưu ý
1. **Nhiễu cao & Thay đổi chế độ thị trường (Regime Shift):** Dữ liệu giá/khối lượng tài chính có tỷ lệ tín hiệu/nhiễu (SNR) thấp; các sự kiện đột xuất (tin tức doanh nghiệp, chính sách lãi suất, địa chính trị) không nằm trong OHLCV có thể làm mô hình dự đoán sai ngắn hạn.
2. **Thiên lệch sống sót (Survivorship Bias):** Rổ VN100 thay đổi 2 lần/năm; cần diễn giải thận trọng lợi suất backtest lịch sử nếu dùng danh sách VN100 hiện hành.
3. **Giới hạn nguồn dữ liệu miễn phí:** API từ `vnstock` có thể bị giới hạn request hoặc thay đổi cú pháp theo phiên bản; cần luôn duy trì bản sao Parquet trên Google Drive và giữ lớp `DataProvider` tách biệt.
4. **Miễn trừ trách nhiệm (Disclaimer):** Hệ thống VNSP được xây dựng phục vụ mục đích nghiên cứu khoa học dữ liệu và hỗ trợ phân tích định lượng, **không phải là lời khuyên hay khuyến nghị đầu tư tài chính**.

### 11.2. Lộ trình triển khai (4 Phases)

| Giai đoạn | Hạng mục chính | Tiêu chí hoàn thành (Definition of Done) |
| :--- | :--- | :--- |
| **Phase 1: Data Foundation** | Khởi tạo cấu trúc repo, `config.yaml`, `DataProvider` (`vnstock` + `yfinance`), lưu cache Parquet trên Drive | Tải thành công dữ liệu VN-Index + 100 mã VN100 từ 2018–nay, chạy incremental update không lỗi |
| **Phase 2: Features & Market Model** | Xây dựng Feature Engineering (Market + Breadth + Macro), Purged Walk-Forward, huấn luyện & hiệu chỉnh Market Model | Market Model đạt Macro F1 vượt Baseline và lợi suất thực tế phân tách rõ `Bullish > Sideways > Bearish` |
| **Phase 3: Stock Model & Ranking** | Xây dựng Panel Features + Cross-Sectional Rank, huấn luyện Ensemble (LGBM + CatBoost), tích hợp Risk Metrics & Composite Score | `Mean Rank IC > 0.03` trên OOS, Top-10 vượt trội Bottom-10 một cách ổn định |
| **Phase 4: Backtest & Colab Daily App** | Xây dựng Backtest Engine chuẩn VN (T+2.5, trần/sàn, phí/thuế), báo cáo SHAP & Notebook `06_daily_inference.ipynb` | Chạy trọn gói 1-Click trên Google Colab, xuất đầy đủ Equity Curve, Tear Sheet và bảng xếp hạng VN100 |
