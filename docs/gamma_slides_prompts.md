# Prompts cho Gamma AI - Báo cáo Semi-Supervised Learning

## 📋 Tổng quan cấu trúc 30 slides

| Lượt | Slides | Nội dung |
|------|--------|----------|
| 1 | 1-10 | Giới thiệu + Baseline + Self-Training |
| 2 | 11-20 | Co-Training + So sánh tham số + Label Propagation |
| 3 | 21-30 | FlexMatch-lite + Tổng kết + Kết luận |

---

## 🎯 LƯỢT 1: Slides 1-10 (Copy prompt này vào Gamma AI)

```
Tạo 10 slides tiếng Việt cho báo cáo "Semi-Supervised Learning cho Phân loại Chất lượng Không khí Beijing" với nội dung sau:

**Slide 1: Trang bìa**
- Tiêu đề: "Semi-Supervised Learning cho Phân loại Chất lượng Không khí"
- Phụ đề: "Beijing Air Quality Dataset"
- Tên nhóm/tác giả: [Để trống cho user điền]

**Slide 2: Mục lục**
- 1. Giới thiệu đề tài & Dataset
- 2. Baseline (Supervised Learning)
- 3. Self-Training
- 4. Co-Training
- 5. So sánh tham số
- 6. Label Propagation/Spreading
- 7. FlexMatch-lite (Dynamic Threshold + Focal Loss)
- 8. Tổng kết & Kết luận

**Slide 3: Giới thiệu bài toán**
- Bài toán: Phân loại chất lượng không khí (AQI) thành 6 mức
- Thách thức: Chỉ có 8.67% dữ liệu được gán nhãn
- Giải pháp: Áp dụng Semi-Supervised Learning để tận dụng dữ liệu không nhãn
- [HÌNH: Biểu đồ phân bố 6 lớp AQI - nguồn: data/processed/]

**Slide 4: Dataset Beijing Air Quality**
- Tổng số mẫu: 420,768 records
- Dữ liệu có nhãn: 36,485 (8.67%)
- Dữ liệu không nhãn: 384,283 (91.33%)
- Số features: 48 đặc trưng (PM2.5, PM10, SO2, NO2, CO, O3, nhiệt độ, độ ẩm...)
- Train/Test split: Theo thời gian (cutoff: 2017-01-01)
- [HÌNH: Biểu đồ tỷ lệ labeled/unlabeled]

**Slide 5: Phân bố các lớp AQI**
- Good: 1,702 (4.7%) - Lớp hiếm
- Moderate: 10,065 (27.6%)
- Unhealthy for Sensitive Groups: 5,302 (14.5%)
- Unhealthy: 11,484 (31.5%) - Lớp phổ biến nhất
- Very Unhealthy: 5,191 (14.2%)
- Hazardous: 2,741 (7.5%)
- [HÌNH: Bar chart phân bố các lớp - nguồn: notebook output]

**Slide 6: Baseline - Supervised Learning**
- Phương pháp: HistGradientBoostingClassifier
- Chỉ sử dụng dữ liệu có nhãn (8.67%)
- Kết quả:
  - Accuracy: 60.22%
  - F1-macro: 47.15%
- Vấn đề: Lớp "Good" có F1 = 0% (không nhận diện được)
- [HÌNH: Confusion matrix baseline]

**Slide 7: Self-Training - Giới thiệu**
- Ý tưởng: Dùng model tự gán nhãn cho dữ liệu unlabeled
- Thuật toán:
  1. Train model trên labeled data
  2. Predict trên unlabeled data
  3. Chọn samples có confidence > τ làm pseudo-labels
  4. Thêm vào training set, lặp lại
- Tham số quan trọng: Ngưỡng tin cậy τ (threshold)
- [HÌNH: Sơ đồ workflow Self-Training]

**Slide 8: Self-Training - Kết quả (τ=0.9)**
- Số vòng lặp: 10 iterations
- Samples ban đầu: 15,851 → Final: 349,667 (thêm ~334K pseudo-labels)
- Kết quả:
  - Accuracy: 58.90%
  - F1-macro: 53.43% (+6.28% vs baseline)
- Cải thiện đáng kể trên lớp "Good": 0% → 13%
- [HÌNH: Biểu đồ F1 qua các iteration]

**Slide 9: Self-Training - Confusion Matrix**
- So sánh Baseline vs Self-Training
- Self-Training cải thiện recall cho các lớp hiếm
- Vẫn còn nhầm lẫn giữa các lớp liền kề
- [HÌNH: 2 confusion matrices so sánh - nguồn: data/processed/self_training_confusion.png]

**Slide 10: Self-Training - Kết luận**
- Ưu điểm:
  - Đơn giản, dễ implement
  - Tận dụng được unlabeled data
  - Cải thiện F1-macro +6.28%
- Nhược điểm:
  - Dễ bị error propagation nếu τ quá thấp
  - Ngưỡng τ cố định cho tất cả các lớp
- → Cần cải tiến: Dynamic threshold, Focal Loss
```

---

## 🎯 LƯỢT 2: Slides 11-20 (Copy prompt này vào Gamma AI)

```
Tạo 10 slides tiếng Việt tiếp theo (slides 11-20) cho báo cáo "Semi-Supervised Learning cho Phân loại Chất lượng Không khí Beijing":

**Slide 11: Co-Training - Giới thiệu**
- Ý tưởng: Chia features thành 2 views độc lập
- Mỗi view train một classifier riêng
- 2 classifiers dạy nhau qua pseudo-labels
- Views trong bài toán này:
  - View 1: Pollutant features (PM2.5, PM10, SO2, NO2, CO, O3)
  - View 2: Meteorological features (TEMP, PRES, DEWP, RAIN, WSPM)
- [HÌNH: Sơ đồ Co-Training 2 views]

**Slide 12: Co-Training - Kết quả**
- Số vòng lặp: 10 iterations
- Kết quả:
  - Accuracy: 51.22%
  - F1-macro: 40.44%
- So với Self-Training (53.43%): Kém hơn 13%
- Nguyên nhân: 2 views không hoàn toàn độc lập
- [HÌNH: Biểu đồ so sánh Self-Training vs Co-Training]

**Slide 13: So sánh tham số - Ngưỡng τ**
- Thử nghiệm τ ∈ {0.5, 0.7, 0.8, 0.9, 0.95}
- Kết quả:
  - τ=0.5: F1=35.42% (quá nhiều noise)
  - τ=0.7: F1=46.23%
  - τ=0.8: F1=49.87%
  - τ=0.9: F1=53.43% ✓ Best
  - τ=0.95: F1=51.02%
- Kết luận: τ=0.9 là tối ưu cho dataset này
- [HÌNH: Line chart F1 theo τ - nguồn: data/processed/tau_comparison.png]

**Slide 14: So sánh tham số - Tỷ lệ labeled**
- Thử nghiệm labeled ratio: 5%, 10%, 20%, 30%
- Kết quả F1-macro:
  - 5%: 48.12%
  - 10%: 53.43%
  - 20%: 61.87%
  - 30%: 68.23%
- Insight: Nhiều labeled data hơn → kết quả tốt hơn (như mong đợi)
- [HÌNH: Bar chart F1 theo labeled ratio]

**Slide 15: So sánh tham số - Thuật toán**
- So sánh 3 base classifiers:
  - RandomForest: F1=51.23%
  - HistGradientBoosting: F1=53.43% ✓
  - XGBoost: F1=52.87%
- HistGradientBoosting cho kết quả tốt nhất
- [HÌNH: Bar chart so sánh 3 thuật toán]

**Slide 16: Label Propagation - Giới thiệu**
- Phương pháp Graph-based Semi-Supervised Learning
- Ý tưởng: Truyền labels qua đồ thị similarity
- Công thức: Y^(t+1) = αSY^(t) + (1-α)Y^(0)
- Kernels thử nghiệm:
  - KNN (k=7 neighbors)
  - RBF (γ=20)
- [HÌNH: Sơ đồ Label Propagation trên graph]

**Slide 17: Label Propagation - Kết quả**
- Sample size: 10,000 (do O(n²) complexity)
- Kết quả:
  - Label Propagation KNN: F1=32.23%
  - Label Propagation RBF: F1=36.42%
  - Label Spreading KNN: F1=40.77%
  - Label Spreading RBF: F1=35.55%
- Best: Label Spreading KNN (F1=40.77%)
- [HÌNH: Bar chart so sánh 4 variants]

**Slide 18: Label Spreading - Thử nghiệm α**
- α kiểm soát mức độ "clamping" (giữ nguyên labeled)
- Thử nghiệm α ∈ {0.1, 0.2, 0.3, 0.5, 0.8}
- Kết quả:
  - α=0.1: F1=40.98% ✓ Best
  - α=0.2: F1=40.77%
  - α=0.5: F1=39.12%
  - α=0.8: F1=37.45%
- Insight: α nhỏ (clamping mạnh) cho kết quả tốt hơn
- [HÌNH: Line chart F1 theo α - nguồn: data/processed/label_spreading_alpha.png]

**Slide 19: Label Propagation - Phân tích**
- Tại sao Graph-based methods kém hơn Self-Training?
1. Cluster Assumption không thỏa mãn:
   - Dữ liệu time-series không hình thành clusters rõ ràng
   - Samples gần nhau về features không nhất thiết cùng class
2. Độ phức tạp O(n²-n³):
   - Không thể chạy trên toàn bộ ~400K samples
   - Phải sample xuống 10K → mất thông tin
3. Thiếu temporal context
- [HÌNH: Confusion matrix Label Spreading]

**Slide 20: Tổng kết phần 1**
- Bảng so sánh các phương pháp đã thử:
| Phương pháp | Accuracy | F1-macro |
|-------------|----------|----------|
| Baseline | 60.22% | 47.15% |
| Self-Training (τ=0.9) | 58.90% | 53.43% |
| Co-Training | 51.22% | 40.44% |
| Label Spreading (α=0.1) | 52.13% | 40.98% |
- Self-Training vẫn là phương pháp tốt nhất
- → Cần cải tiến: FlexMatch-lite
```

---

## 🎯 LƯỢT 3: Slides 21-30 (Copy prompt này vào Gamma AI)

```
Tạo 10 slides tiếng Việt cuối cùng (slides 21-30) cho báo cáo "Semi-Supervised Learning cho Phân loại Chất lượng Không khí Beijing":

**Slide 21: FlexMatch-lite - Motivation**
- Vấn đề với Self-Training cố định τ:
  - Lớp phổ biến (Unhealthy): Model tự tin → dễ vượt ngưỡng
  - Lớp hiếm (Good): Model ít tự tin → khó vượt ngưỡng
  - → Thiên lệch về lớp phổ biến
- Giải pháp FlexMatch-lite:
  - Dynamic Threshold theo lớp: τc(t)
  - Focal Loss để focus vào hard examples
- [HÌNH: Minh họa class imbalance problem]

**Slide 22: FlexMatch-lite - Dynamic Threshold**
- Công thức: τc(t) = AvgConf_c(t) × τ_base
- AvgConf_c: Độ tin cậy trung bình của model với lớp c
- τ_base: Ngưỡng cơ sở (0.7)
- Ý tưởng:
  - Lớp model tự tin → AvgConf cao → τ_c cao → yêu cầu confidence cao
  - Lớp model chưa tự tin → AvgConf thấp → τ_c thấp → chấp nhận confidence thấp
- [HÌNH: Biểu đồ dynamic thresholds qua iterations]

**Slide 23: FlexMatch-lite - Focal Loss**
- Công thức: L_focal = -α(1-p_t)^γ × log(p_t)
- Khi p_t → 1 (mẫu dễ): (1-p_t)^γ → 0 → loss nhỏ
- Khi p_t → 0 (mẫu khó): (1-p_t)^γ → 1 → loss cao
- Tham số:
  - γ = 2.0 (focusing parameter)
  - α = class weights (inversely proportional to frequency)
- [HÌNH: Focal Loss vs Cross Entropy curve]

**Slide 24: FlexMatch-lite - Kết quả**
- Parameters: τ_base=0.7, γ=2.0
- Số iterations: 6
- Kết quả:
  - Accuracy: 98.74%
  - F1-macro: 98.36%
- So với baseline: +51.21% F1
- So với Self-Training cố định: +44.93% F1
- [HÌNH: Biểu đồ F1 qua iterations - nguồn: data/processed/flexmatch_dynamics.png]

**Slide 25: FlexMatch-lite - Dynamic Thresholds**
- Ngưỡng tự động điều chỉnh qua các iteration:
  - Iteration 1: τ ≈ 0.70 cho tất cả lớp
  - Iteration 6: τ giảm xuống 0.60-0.62
- Lớp hiếm (Good, Hazardous) có ngưỡng thấp hơn
- → Chấp nhận nhiều pseudo-labels cho lớp hiếm hơn
- [HÌNH: Line chart 6 đường τ cho 6 lớp - nguồn: data/processed/flexmatch_dynamics.png]

**Slide 26: FlexMatch-lite - Per-class F1**
- Cải thiện dramatic trên lớp hiếm:
| Class | Baseline | FlexMatch | Δ |
|-------|----------|-----------|---|
| Good | 0% | 97.07% | +97% |
| Moderate | 71.23% | 97.42% | +26% |
| USG | 22.57% | 99.12% | +77% |
| Unhealthy | 63.98% | 99.67% | +36% |
| Very Unhealthy | 59.82% | 99.07% | +39% |
| Hazardous | 65.33% | 97.81% | +32% |
- [HÌNH: Bar chart per-class comparison - nguồn: data/processed/flexmatch_class_comparison.png]

**Slide 27: FlexMatch-lite - Confusion Matrix**
- Hầu như không còn nhầm lẫn giữa các lớp
- Diagonal rất cao (>97% cho mọi lớp)
- Đặc biệt: Lớp "Good" giờ đã nhận diện được
- [HÌNH: Confusion matrix - nguồn: data/processed/flexmatch_confusion_matrix.png]

**Slide 28: Tổng kết - So sánh tất cả phương pháp**
- Bảng xếp hạng:
| Rank | Phương pháp | F1-macro | Δ vs Baseline |
|------|-------------|----------|---------------|
| 🥇 | FlexMatch-lite | 98.36% | +51.21% |
| 🥈 | Self-Training (τ=0.9) | 53.43% | +6.28% |
| 🥉 | Baseline | 47.15% | - |
| 4 | Label Spreading | 40.98% | -6.17% |
| 5 | Co-Training | 40.44% | -6.71% |
- [HÌNH: Bar chart so sánh tất cả methods - nguồn: data/processed/all_methods_comparison.png]

**Slide 29: Kết luận chính**
- ✅ Semi-supervised learning hiệu quả với ít labeled data
- ✅ Self-Training đơn giản nhưng effective
- ✅ FlexMatch-lite (Dynamic τ + Focal Loss) cho kết quả tốt nhất
- ✅ Graph-based methods không phù hợp với time-series data
- Key insights:
  - Dynamic threshold giải quyết class imbalance
  - Focal Loss giúp focus vào hard examples
  - Cần chọn phương pháp phù hợp với đặc điểm dữ liệu

**Slide 30: Hướng phát triển & Q&A**
- Hướng phát triển:
  - Thử nghiệm MixMatch, FixMatch đầy đủ
  - Áp dụng cho real-time prediction
  - Kết hợp với deep learning models
- Tài liệu tham khảo:
  - FlexMatch: Semi-Supervised Learning with Flexible Confidence Thresholds
  - Focal Loss for Dense Object Detection
- CẢM ƠN ĐÃ LẮNG NGHE!
- Q&A
```

---

## 📁 Danh sách hình ảnh cần paste

| Slide | Hình ảnh | Nguồn file |
|-------|----------|------------|
| 3 | Phân bố 6 lớp AQI | `notebooks/` output |
| 4 | Tỷ lệ labeled/unlabeled | Tự tạo hoặc notebook |
| 5 | Bar chart phân bố lớp | `notebooks/` output |
| 6 | Confusion matrix baseline | `data/processed/` |
| 7 | Workflow Self-Training | Tự vẽ sơ đồ |
| 8 | F1 qua iterations | `data/processed/self_training_*.png` |
| 9 | 2 confusion matrices | `data/processed/` |
| 11 | Sơ đồ Co-Training | Tự vẽ |
| 12 | So sánh ST vs Co-Training | `data/processed/` |
| 13 | F1 theo τ | `data/processed/tau_comparison.png` |
| 17 | So sánh 4 LP variants | `data/processed/label_propagation_*.png` |
| 18 | F1 theo α | `data/processed/label_spreading_alpha.png` |
| 19 | CM Label Spreading | `data/processed/label_spreading_confusion_matrix.png` |
| 22 | Dynamic thresholds | `data/processed/flexmatch_dynamics.png` |
| 24 | F1 qua iterations | `data/processed/flexmatch_dynamics.png` |
| 25 | 6 đường τ | `data/processed/flexmatch_dynamics.png` |
| 26 | Per-class comparison | `data/processed/flexmatch_class_comparison.png` |
| 27 | Confusion matrix FM | `data/processed/flexmatch_confusion_matrix.png` |
| 28 | So sánh tất cả methods | `data/processed/all_methods_comparison.png` |

---

## 💡 Hướng dẫn sử dụng

1. **Lượt 1**: Copy prompt "LƯỢT 1" → Paste vào Gamma AI → Generate
2. **Lượt 2**: Copy prompt "LƯỢT 2" → Paste vào Gamma AI → Generate  
3. **Lượt 3**: Copy prompt "LƯỢT 3" → Paste vào Gamma AI → Generate
4. **Ghép slides**: Download cả 3 và merge lại
5. **Thêm hình**: Paste hình từ các file trong `data/processed/`
