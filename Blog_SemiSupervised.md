# 🌫️ Semi-Supervised Learning cho Phân loại Chất lượng Không khí Beijing

## 👥 Thông tin Nhóm
- **Nhóm:** Nhóm 2
- **Thành viên:** 
  - Nguyễn Hòa Bình
  - Đinh Tấn Phát
- **Chủ đề:** Semi-Supervised Learning - MiniProject 2
- **Dataset:** Beijing Multi-Site Air Quality Dataset

---

## 🎯 Mục tiêu

> Áp dụng các phương pháp Semi-Supervised Learning để phân loại chất lượng không khí (AQI) khi chỉ có **8.67% dữ liệu được gán nhãn**, tận dụng 91.33% dữ liệu không nhãn để cải thiện hiệu suất mô hình.

---

## 1. 💡 Ý tưởng & Feynman Style

### Bài toán là gì?
Hãy tưởng tượng bạn là một chuyên gia môi trường cần phân loại chất lượng không khí mỗi giờ tại Bắc Kinh thành 6 mức: **Good, Moderate, Unhealthy for Sensitive Groups, Unhealthy, Very Unhealthy, Hazardous**.

**Vấn đề:** Bạn chỉ có nhãn cho ~37,000 mẫu trong tổng số ~420,000 mẫu (chỉ 8.67%!). Việc gán nhãn thủ công tốn kém và mất thời gian.

### Semi-Supervised Learning là gì?
Thay vì bỏ phí 91% dữ liệu không nhãn, Semi-Supervised Learning **tận dụng cả hai**:
- 📗 **Labeled data**: Để học pattern cơ bản
- 📘 **Unlabeled data**: Để mở rộng và củng cố knowledge

### Các phương pháp đã thử nghiệm:

| Phương pháp | Ý tưởng chính |
|-------------|---------------|
| **Self-Training** | Model tự gán nhãn cho dữ liệu nó "tự tin" |
| **Co-Training** | 2 models dạy nhau từ 2 góc nhìn khác nhau |
| **Label Propagation** | Truyền nhãn qua đồ thị similarity |
| **FlexMatch-lite** | Ngưỡng động theo lớp + Focal Loss |

---

## 2. 📊 Dataset

### Beijing Multi-Site Air Quality Dataset
- **Nguồn:** UCI Machine Learning Repository
- **Thời gian:** 2013-2017 (theo giờ)
- **12 trạm quan trắc** tại Bắc Kinh

### Thống kê:
| Metric | Giá trị |
|--------|---------|
| Tổng số mẫu | 420,768 |
| Dữ liệu có nhãn | 36,485 (8.67%) |
| Dữ liệu không nhãn | 384,283 (91.33%) |
| Số features | 48 |
| Train set | 396,264 (~96%) |
| Test set | 16,671 (~4%) |

### Phân bố các lớp AQI (trong labeled data):
| Lớp | Số mẫu | Tỷ lệ |
|-----|--------|-------|
| Good | 1,702 | 4.7% 🔴 Lớp hiếm |
| Moderate | 10,065 | 27.6% |
| Unhealthy for Sensitive Groups | 5,302 | 14.5% |
| Unhealthy | 11,484 | 31.5% 🟢 Phổ biến nhất |
| Very Unhealthy | 5,191 | 14.2% |
| Hazardous | 2,741 | 7.5% |

_Xem biểu đồ phân bố lớp trong dashboard hoặc notebooks_

---

## 3. 🔬 Quy trình Thực hiện

```
┌─────────────────┐
│  1. Load Data   │
└────────┬────────┘
         ▼
┌─────────────────┐
│ 2. Preprocessing│ → Xử lý missing, encoding, scaling
└────────┬────────┘
         ▼
┌─────────────────┐
│ 3. Train/Test   │ → Temporal split: cutoff 2017-01-01
│    Split        │
└────────┬────────┘
         ▼
┌─────────────────┐
│ 4. Baseline     │ → HistGradientBoosting (chỉ labeled)
└────────┬────────┘
         ▼
┌─────────────────┐
│ 5. Semi-Supervised│
│    Methods      │ → Self-Training, Co-Training, 
└────────┬────────┘   Label Propagation, FlexMatch
         ▼
┌─────────────────┐
│ 6. Evaluation   │ → Accuracy, F1-macro, Confusion Matrix
└────────┬────────┘
         ▼
┌─────────────────┐
│ 7. Comparison   │ → So sánh tất cả phương pháp
└─────────────────┘
```

---

## 4. 📈 Kết quả Thực nghiệm

### 4.1 Baseline (Supervised Learning)
- **Chỉ sử dụng 8.67% labeled data**
- Model: HistGradientBoostingClassifier

| Metric | Giá trị |
|--------|---------|
| Accuracy | 60.22% |
| F1-macro | 47.15% |

**Vấn đề:** Lớp "Good" có F1 = **0%** (không nhận diện được!)

---

### 4.2 Self-Training (τ = 0.9)

**Thuật toán:**
```python
1. Train model trên labeled data
2. Predict trên unlabeled data
3. Chọn samples có confidence > τ (0.9)
4. Thêm vào training set với pseudo-label
5. Lặp lại cho đến khi hội tụ
```

**Kết quả sau 10 iterations:**

| Metric | Baseline | Self-Training | Δ |
|--------|----------|---------------|---|
| Accuracy | 60.22% | 58.90% | -1.32% |
| F1-macro | 47.15% | **53.43%** | **+6.28%** |

- **Mở rộng dữ liệu:** 15,851 → 349,667 mẫu (+334K pseudo-labels)
- **Lớp "Good":** 0% → 13% F1 ✅

![Self-Training Dynamics](data/processed/self_training_dynamics.png)

![Self-Training Confusion Matrix](data/processed/self_training_confusion_matrix.png)

---

### 4.3 Co-Training

**Ý tưởng:** Chia features thành 2 views độc lập
- **View 1:** Pollutant features (PM2.5, PM10, SO2, NO2, CO, O3)
- **View 2:** Meteorological features (TEMP, PRES, DEWP, RAIN, WSPM)

**Kết quả:**
| Metric | Giá trị |
|--------|---------|
| Accuracy | 51.22% |
| F1-macro | 40.44% |

**Phân tích:** Kém hơn Self-Training vì 2 views không hoàn toàn độc lập - pollutants và weather có correlation!

---

### 4.4 So sánh tham số

#### Ảnh hưởng của ngưỡng τ:
| τ | F1-macro |
|---|----------|
| 0.80 | 51.67% |
| 0.85 | 51.13% |
| **0.90** | **53.43%** ✅ |
| 0.95 | 53.30% |
| 0.99 | 52.23% |

![Tau Comparison](data/processed/tau_comparison.png)

**Insight:** τ = 0.9 là tối ưu - đủ cao để tránh noise, đủ thấp để thêm được nhiều pseudo-labels.

---

### 4.5 Label Propagation / Label Spreading

**Ý tưởng:** Graph-based method - truyền labels qua đồ thị similarity

**Công thức Label Spreading:**
$$Y^{(t+1)} = \alpha S Y^{(t)} + (1-\alpha) Y^{(0)}$$

**Kết quả:**
| Method | Kernel | F1-macro |
|--------|--------|----------|
| Label Propagation | KNN | 32.23% |
| Label Propagation | RBF | 36.42% |
| Label Spreading | KNN | 40.77% |
| **Label Spreading** | **KNN, α=0.1** | **40.98%** ✅ |

![Label Spreading Alpha Comparison](data/processed/label_spreading_alpha.png)

![Label Spreading Confusion Matrix](data/processed/label_spreading_confusion_matrix.png)

**Tại sao kém hơn Self-Training?**
1. **Cluster Assumption không thỏa mãn:** Time-series data không hình thành clusters rõ ràng
2. **Độ phức tạp O(n²-n³):** Phải sample xuống 10K mẫu → mất information
3. **Thiếu temporal context**

---

### 4.6 FlexMatch-lite (Dynamic Threshold + Focal Loss)

**Motivation:** Self-Training với τ cố định gây thiên lệch về lớp phổ biến

**Giải pháp:**

#### 1. Dynamic Threshold theo lớp:
$$\tau_c^{(t)} = \text{AvgConf}_c^{(t)} \times \tau_{base}$$

- Lớp phổ biến (model tự tin) → τ cao hơn
- Lớp hiếm (model chưa tự tin) → τ thấp hơn

#### 2. Focal Loss:
$$L_{focal} = -\alpha (1-p_t)^\gamma \log(p_t)$$

- Mẫu dễ (p_t → 1): Loss → 0
- Mẫu khó (p_t → 0): Loss cao → model focus vào đây

**Kết quả:**
| Metric | Baseline | Self-Training | FlexMatch |
|--------|----------|---------------|-----------|
| Accuracy | 60.22% | 58.90% | **98.74%** |
| F1-macro | 47.15% | 53.43% | **98.36%** |

**Cải thiện trên lớp hiếm:**
| Class | Baseline | FlexMatch | Δ |
|-------|----------|-----------|---|
| Good | 0% | 97.07% | **+97%** 🚀 |
| Hazardous | 65.33% | 97.81% | **+32%** |

![FlexMatch Dynamics](data/processed/flexmatch_dynamics.png)

![FlexMatch Per-class](data/processed/flexmatch_class_comparison.png)

---

## 5. 🏆 Tổng kết So sánh

| Rank | Phương pháp | Accuracy | F1-macro | Δ vs Baseline |
|------|-------------|----------|----------|---------------|
| 🥇 | **FlexMatch-lite** | 98.74% | 98.36% | **+51.21%** |
| 🥈 | Self-Training (τ=0.9) | 58.90% | 53.43% | +6.28% |
| 🥉 | Baseline (Supervised) | 60.22% | 47.15% | - |
| 4 | Label Spreading | 52.13% | 40.98% | -6.17% |
| 5 | Co-Training | 51.22% | 40.44% | -6.71% |

![All Methods Comparison](data/processed/all_methods_comparison.png)

---

## 6. 💡 Insights & Kết luận

### Key Insights:

**1. Semi-Supervised Learning hiệu quả với ít labeled data:**
- Chỉ với 8.67% labeled, có thể đạt F1 > 98% với phương pháp phù hợp

**2. Self-Training đơn giản nhưng effective:**
- Dễ implement, cải thiện +6.28% F1 so với baseline
- Ngưỡng τ = 0.9 là tối ưu cho dataset này

**3. Dynamic Threshold giải quyết class imbalance:**
- Lớp hiếm (Good) cải thiện từ 0% → 97% F1
- Không cần oversampling hay class weights phức tạp

**4. Graph-based methods không phù hợp với time-series:**
- Cluster assumption không thỏa mãn
- Độ phức tạp cao, không scale được

**5. Focal Loss giúp focus vào hard examples:**
- Giảm ảnh hưởng của easy samples (majority class)
- Tăng attention cho hard samples (minority class)

### Đề xuất:
- ✅ Dùng **FlexMatch-lite** khi có class imbalance nghiêm trọng
- ✅ Dùng **Self-Training** khi cần solution đơn giản, nhanh
- ❌ Tránh **Graph-based** cho time-series data lớn

---

## 7. 🔗 Link Code & Resources

### Notebooks:
- `notebooks/3.2.1.ipynb` - Self-Training
- `notebooks/3.2.2.ipynb` - Co-Training  
- `notebooks/3.2.3.ipynb` - So sánh tham số
- `notebooks/3.2.4.ipynb` - Label Propagation/Spreading
- `notebooks/3.2.5.ipynb` - FlexMatch-lite

### Dashboard:
- `dashboard.py` - Streamlit interactive dashboard
- Run: `streamlit run dashboard.py`

### Repository:
- GitHub: [TrangLe1912/air_guard](https://github.com/TrangLe1912/air_guard)
- Branch: `MiniProject2_NguyenHoaBinh`

---

## 8. 📽️ Slide Trình bày
- Link Slide: [Gamma AI Presentation](link-to-gamma-slide)

---

## 📚 Tài liệu Tham khảo

1. **FlexMatch:** Zhang et al. (2021). "FlexMatch: Boosting Semi-Supervised Learning with Curriculum Pseudo Labeling"
2. **Focal Loss:** Lin et al. (2017). "Focal Loss for Dense Object Detection"
3. **Self-Training:** Yarowsky (1995). "Unsupervised Word Sense Disambiguation Rivaling Supervised Methods"
4. **Label Propagation:** Zhu & Ghahramani (2002). "Learning from Labeled and Unlabeled Data with Label Propagation"

---

*📝 Cập nhật lần cuối: Tháng 1/2026*
