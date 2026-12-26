# Bài kiểm tra lần 3 — nhom13 — amd

- Fork: <https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus> · Nhánh: `gd6-evaluation-xai`
- Thành viên và vai trò: MSSV 20233811 (nhóm một người, giữ mọi vai trò)
- SHA nộp KT2: `97efd9be861c2b90f282b31a981adb4731f98b39` · KT1: `kiem_tra_lan_1.pdf`, link trên Drive: ⏳ **CHỜ SV**

Quy ước trong bài:

- `NB:n` là dòng n của file `src/AMD_ODIR5K_ResNet18_CBAM_FocalLoss_Thuc_nghiem.ipynb` (mở dạng văn bản); "ô k, dòng n" đếm ô từ 1 như công cụ review của lớp. `results/`, `src/`, `docs/`, `report/` tính từ `submissions/amd_nhom13/`.
- "Báo cáo v2" là `report/176336_Report_N13_20233811_v2.docx` tại commit `2a2d465` (bản ngày 19/12/2026). "Báo cáo v3" là bản hiện tại.
- ⏳ là ô chưa đủ bằng chứng, chưa được coi là trả lời: **CHỜ COLAB** (cần chạy lại trên GPU và tải bộ ảnh), **CHỜ SV** (sinh viên phải tự xác nhận).

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

KT2 của nhóm không theo mẫu A1–C3 của đề: không có bảng gap (A3), timeline (B4), PROBAST+AI (C3) và chưa có kết quả (B1). Các dòng dưới dẫn đúng mục thật có trong KT2; ngoài KT1 và KT2 còn đối chiếu với `report/bao_cao_m1.md` (20/10/2026, viết tắt M1). Trang của KT1 tính theo `kiem_tra_lan_1.pdf`.

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 câu 1.1 (tr. 1); M1 mục 2; KT2 mục 1 | Quần thể: người cao tuổi có nguy cơ AMD. X: ảnh đáy mắt. Y: 2 lớp, có và không mắc AMD; phân loại nhị phân có giám sát | **X, Y giữ đúng KT1.** M1 và KT2 từng đổi sang 4 lớp rồi 3 lớp, nay quay lại 2 lớp vì ODIR-5K không có nhãn giai đoạn. **Quần thể lệch:** nhóm không lọc theo tuổi, và lớp "không mắc AMD" chỉ gồm mắt Normal, không gồm mắt có bệnh khác | `kiem_tra_lan_1.pdf` tr. 1; `bao_cao_m1.md:12-13`; `kiem_tra_lan_2.md:14-19`; `NB:272` |
| Metric chính + lý do FP/FN | KT1 câu 1.2 (tr. 1–2); KT2 mục 4 | Sensitivity là độ đo ưu tiên chính, vì FN làm chậm chẩn đoán, gây mất thị lực không hồi phục, còn FP chỉ gây lo lắng và tốn chi phí kiểm tra thêm | **Giữ, nhưng kết quả chưa đáp ứng.** Sensitivity 0,484 (baseline) và 0,355 (đề xuất). Epoch được chọn theo Macro-F1, chưa theo Sensitivity. Thêm PR-AUC vì AMD chỉ chiếm 6,7% tập test | `kiem_tra_lan_2.md:51`, `results/test_metrics_ci95.csv:5,35`, `NB:1027` |
| Gap G1 = Khoảng trống 1 của KT1: chia theo ảnh thay vì theo bệnh nhân | KT1 câu 2.2 (tr. 3); `report/ma_tran_y_van.md:27`; KT2 không có A3 | Chia theo bệnh nhân. KT1 yêu cầu xác nhận gap bằng bài báo cụ thể | **Đã giải quyết trong thiết kế.** Gap được xác nhận ở hai bài [3], [8]: không nêu có chia theo bệnh nhân hay không | `NB:794-795`, `NB:800-802`, `results/split_assignments.csv` |
| Gap G2: tập đánh giá bị cân bằng nhân tạo | `ma_tran_y_van.md:28` | Đánh giá trên phân bố thật, có PR-AUC | **Đã giải quyết một phần:** giữ tỉ lệ AMD của dữ liệu, nhưng đã loại bệnh khác nên chưa phải phân bố sàng lọc thật | `results/split_summary.csv` |
| Gap G3: lợi ích của khối chú ý chưa chắc chắn | `ma_tran_y_van.md:29` | Ablation 4 cấu hình × 3 seed | **Đã thử, chưa kết luận được:** độ lệch giữa các seed lớn | `results/ablation_mean_std.csv` |
| Gap G4 = Khoảng trống 2 của KT1: khác bộ dữ liệu, khác cách chia nên khó so sánh; chưa chứng minh tổng quát hóa trên dữ liệu độc lập | KT1 câu 2.2 (tr. 3); `ma_tran_y_van.md:30`; KT2 mục 6 | Kiểm định trên dữ liệu độc lập | **Chưa giải quyết.** Chỉ mới nêu rõ các điểm không so sánh được (B5) | Không có kết quả nào ngoài ODIR-5K |
| Baseline | KT1 câu 2.2 (tr. 3); M1 mục 4; KT2 mục 3 | KT1: ResNet-50 và EfficientNet-B0. M1: ResNet-18. KT2: ResNet50 | **Lệch cam kết.** Chỉ chạy ResNet-18 (3 seed). ResNet-50 và EfficientNet-B0 chưa chạy | `results/test_metrics_all_seeds.csv:2-4` |
| Cách chia tập / leakage | KT1 câu 4.2 (tr. 7–8); KT2 mục 2 | Chia theo mã bệnh nhân, có 3 lệnh assert, chỉ fit trên train, test chỉ dùng cuối cùng; có thể dùng Stratified Group Fold | **Đã làm:** 70/15/15 theo `patient_id` (1.389/298/298 bệnh nhân), đủ 3 assert của KT1 và thêm một assert tổng số ảnh. Dùng `GroupShuffleSplit`, không phân tầng nên tỉ lệ AMD các tập lệch nhau: 8,7%, 9,4%, 6,7% | `NB:794-803`, `results/split_summary.csv` |
| Tiền xử lý | KT1 câu 4.1 (tr. 6–7) | Resize, chuẩn hóa pixel, CLAHE, cắt viền đen và căn giữa, tăng cường dữ liệu | **Làm 3/5:** có resize, chuẩn hóa, tăng cường. Không dùng CLAHE, không cắt viền đen | `NB:532`, `NB:841-848` |
| EDA về tuổi, giới, chất lượng ảnh | KT1 câu 3.1 (tr. 4–5) | Thống kê tuổi, giới; so hiệu suất giữa các nhóm tuổi, giới; tỉ lệ ảnh mờ; histogram độ sáng | **Chưa làm,** mới có phân bố nhãn ở cấp ảnh và cấp bệnh nhân. Tuổi, giới, kích thước ảnh: ⏳ **CHỜ COLAB** | Notebook ô 7; `src/kiem_tra_du_lieu.py` |
| Ảnh trùng hoặc gần trùng | KT1 câu 3.2 (tr. 6) | Nêu là nguồn rò rỉ dữ liệu | **Chưa kiểm tra:** ⏳ **CHỜ COLAB** | `src/kiem_tra_du_lieu.py` |
| Giảm nguy cơ 1: chỉ báo cáo cuối trên test | KT2 mục 4 (KT2 không có C3) | Không dùng test để chỉnh tham số | **Đã làm:** checkpoint chọn theo Macro-F1 trên validation, ngưỡng cố định 0,5 | `NB:1027`, `NB:103` |
| Giảm nguy cơ 2: hiệu chỉnh xác suất | KT2 mục 7 | Calibration | **Một phần:** có đường hiệu chuẩn và Brier, chưa hiệu chỉnh lại | `results/roc_pr_calibration.png`, `test_metrics_ci95.csv:11,41` |
| Giảm nguy cơ 3: bác sĩ xem ca khó | KT2 mục 7 | Mời bác sĩ xem | **Chưa làm** | Báo cáo v3, mục 8.4 |
| Giải thích mô hình | M1 mục 4; KT2 mục 5 | Grad-CAM trên vùng hoàng điểm | **Đã làm** 12 ca; một số ca sai có vùng nóng ở rìa ảnh | `NB:2088`, `results/gradcam_cases.png` |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Dữ liệu: AREDS → ODIR-5K | KT2 mục 2; M1 mục 3 | AREDS phải xin quyền truy cập (README ngày 20/10); ODIR-5K tải được công khai | `git show 87a9699:submissions/amd_nhom13/README.md`; `results/run_config.json` |
| 2 | **Đính chính:** "30.000–40.000 ảnh mỗi lớp" không có nguồn. Số thật: 266 ảnh AMD, 2.873 ảnh Normal | KT2 mục 2, dòng 25 | Viết khi chưa có dữ liệu | `kiem_tra_lan_2.md:25`; `split_summary.csv` |
| 3 | **Đính chính:** ba chỗ còn để mẫu chưa điền: tỉ lệ chia, kích thước ảnh, learning rate. Giá trị thật: 70/15/15, 224×224, 1e-4 | KT2 dòng 26, 35, 43 | Sót khi nộp | `NB:93-104`, `run_config.json` |
| 4 | KT1: 2 lớp → M1: 4 lớp → KT2: 3 lớp → hiện nay: 2 lớp | KT1 câu 1.1; M1 mục 2; KT2 mục 1 | Không có nhãn giai đoạn trong ODIR-5K nên quay lại đúng KT1 | `docs/datasheet_odir5k.md`, mục 2 |
| 5 | ResNet-50, EfficientNet-B0 → ResNet-18; đề xuất thêm CBAM và Focal Loss | KT1 câu 2.2; KT2 mục 3 | Theo baseline của M1, cũng là baseline hồ sơ đề tài yêu cầu (`rubric/topics/amd.json`). Hệ quả: chỉ còn một baseline thay vì hai | `NB` ô 13 (mục 5 của notebook) |
| 6 | Cross-entropy có trọng số lớp → lấy mẫu có trọng số; Adam → AdamW | KT2 mục 3 | Cân bằng lớp ngay khi lấy batch; dùng cả hai cách sẽ bù mất cân bằng hai lần | `NB:867`; có từ bản notebook `d7a2445` |
| 7 | Không dùng cắt viền đen, CLAHE, ROI hoàng điểm. Sơ đồ quy trình ở báo cáo v3 (mục 4.1) vẫn vẽ bước ROI, trong khi thí nghiệm dùng toàn ảnh | KT1 câu 4.1; KT2 mục 3 | Giữ pipeline đơn giản; sơ đồ cần sửa trước Final | `NB:841-848`; báo cáo v3, mục 4.3 |
| 8 | Bỏ bộ 558 ảnh cân bằng 1:1 của báo cáo v2, dùng 3.139 ảnh | Báo cáo v2, Bảng 3.2 | Cân bằng cả tập test làm sai lệch đánh giá (xem D5) | commit `3ccbcfc`, [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1) |
| 9 | **Đính chính:** kết quả baseline trong báo cáo v2 (85 ảnh, Sensitivity 0,875, ROC-AUC 0,917, "chạy ngày 24/10/2026") không có notebook có output, log hay CSV trong repo, nên coi như không truy được và đã bỏ. Bảng 7.3 của v2 là số **dự kiến**, cũng đã bỏ | Báo cáo v2, Bảng 6.2, 7.3, 7.4 | Quy tắc "số không truy được coi như không có" | Notebook tại `1f5f8f6` không có output; thay bằng `results/` ở [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1) |
| 10 | KT2 (09/11) ghi "chưa chạy thực nghiệm", còn phụ lục báo cáo v2 ghi đã chạy ngày 24/10. Hai câu mâu thuẫn | KT2 dòng 54-55 | ⏳ **CHỜ SV** giải thích | `kiem_tra_lan_2.md:54-55` |
| 11 | Tài liệu [1] của v2 không tìm thấy, thay bằng Yoo và cs. 2019; sửa mô tả bài Fathee (ảnh chụp mạch huỳnh quang) | Báo cáo v2, Bảng 2.1 | Kiểm tra lại trích dẫn | `docs/xac_minh_trich_dan.md`, commit `3ccbcfc`, `bffde7e` |
| 12 | **Đính chính KT1:** câu 4.2 viết `parent_id` trong phần nguyên tắc và dòng `print`; tên đúng là `patient_id` như trong đoạn mã assert | KT1 câu 4.2 (tr. 7–8) | Lỗi gõ | `kiem_tra_lan_1.pdf`; `NB:800-802` |
| 13 | **Đính chính KT1:** câu 2.1 mới nêu tiêu chí và 8 trường của ma trận, chưa có ma trận với bài báo cụ thể. Ma trận 14 bài làm sau, ngày 24/12 | KT1 câu 2.1 (tr. 2–3) | KT1 nêu cách làm, chưa điền bài báo | `report/ma_tran_y_van.md`, commit `bffde7e` |
| 14 | Ba bài trong ma trận nằm ngoài tiêu chí năm 2020–2026: Grassmann 2018, Peng 2019, Yoo 2019 | KT1 câu 2.1 (tr. 2) | Giữ hai bài đầu vì là công trình nền trên AREDS; bài thứ ba thay cho tài liệu [1] sai của báo cáo v2. Còn 11 bài đúng tiêu chí năm. Hạng SJR của từng bài chưa kiểm tra | `ma_tran_y_van.md` |
| 15 | Lấy mẫu có trọng số thay cho SMOTE | KT1 câu 4.2 (tr. 8) | SMOTE nội suy giữa các vector đặc trưng, không hợp với ảnh thô | `NB:867` |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A["ODIR-5K, bản HF<br/>6.392 ảnh"] --> B["Lọc nhãn AMD/Normal<br/>3.139 ảnh, 1.985 BN"]
  B --> C["Resize 224x224"]
  C --> D["Chia theo patient_id<br/>70/15/15 + assert"]
  D --> E["Chuẩn hóa ImageNet<br/>Aug + lấy mẫu trọng số: chỉ train"]
  E --> F["A0 baseline ResNet-18"]
  E --> G["A1, A2, A3 đề xuất"]
  F --> H["Chọn epoch trên validation"]
  G --> H
  H --> I["Test: 10 độ đo<br/>bootstrap theo BN, 95% CI"]
  I --> J["Grad-CAM + ca sai"]
  I --> K["results/*.csv → hình, bảng → báo cáo v3"]
  J --> K
```

Mọi bước đều do 20233811 phụ trách; phần AI hỗ trợ ghi ở mục F. Bước 1–7 nằm trong cùng một notebook.

| Bước | Script / notebook | Đầu vào | Đầu ra (file, SHA-256 rút gọn) | Nhánh |
|---|---|---|---|---|
| 1. Tải dữ liệu | `NB:291` | Hugging Face `bumbledeep/odir`, 397 MB | Bảng 6.392 dòng; checksum ⏳ **CHỜ COLAB** | `submit/amd-nhom13` |
| 2. Lọc nhãn | `NB:272`, `NB:298` | Cột `label` | 3.139 ảnh | như trên |
| 3. Resize | `NB:532` | Ảnh gốc | Mảng 3.139×224×224×3 trong RAM, không lưu | như trên |
| 4. Chia tập | `NB:794-803` | `patient_id` | `split_assignments.csv` (`1a56c1ac…`), `split_summary.csv` (`392b360d…`) | như trên |
| 5. Huấn luyện 12 mô hình | `NB:1027` và ô 15, 16 | Train, validation | `training_history.csv` (`acfe6a0e…`); trọng số không lưu | như trên |
| 6. Đánh giá, 95% CI | Ô 18, 20 | Test | `test_probabilities.csv` (`3e92ed02…`), `test_metrics_ci95.csv` (`7c3f8323…`), `difference_proposed_minus_baseline.csv` (`443a500a…`), `ablation_mean_std.csv` (`e7f49123…`) | như trên |
| 7. Grad-CAM, ca sai | `NB:2088` | Mô hình A3 seed 42 | `gradcam_cases.png`, `test_predictions_proposed.csv` (`9020e0d4…`) | như trên |
| 8. Hình cho báo cáo | `src/ve_hinh_bao_cao.py` | `results/*.csv` | `results/hinh_bao_cao/` (9 hình) | như trên |
| 9. Kiểm tra tái lập | `src/so_sanh_tai_lap.py` | `results/` | Báo cáo trên màn hình; danh sách đầy đủ ở `results/SHA256SUMS` | `gd6-evaluation-xai` |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Scaler | Không học từ dữ liệu: dùng mean/std cố định của ImageNet | `NB:841` |
| Imputer | Không áp dụng — đầu vào là ảnh; thiếu `patient_id` thì dừng chương trình | Notebook ô 5, dòng 13-14 (`check_table`) |
| Encoder | Không học: ánh xạ nhãn cố định AMD → 1, Normal → 0 | `NB:272` |
| Chọn đặc trưng | Không áp dụng — CNN học trực tiếp từ ảnh | — |
| SMOTE / oversampling | Không dùng SMOTE. Oversampling bằng `WeightedRandomSampler`, trọng số tính từ nhãn **train** | `NB:867` |
| Augmentation | Chỉ **train**; validation và test dùng `eval_tfms` | `NB:843` |
| Siêu tham số | Đặt trước, không dò | `NB:93-104` |
| Chọn epoch, giảm learning rate, dừng sớm | **Validation** (Macro-F1) | `NB:1027` |
| Ngưỡng quyết định | Cố định 0,5, không học từ tập nào | `NB:103` |

- **assert không trùng ID** (`NB:800-803`), kiểm tra lại độc lập ngày 26/12/2026 bằng `src/so_sanh_tai_lap.py`: 0 bệnh nhân nằm ở hai tập.

  ```python
  assert train_patients.isdisjoint(val_patients)
  assert train_patients.isdisjoint(test_patients)
  assert val_patients.isdisjoint(test_patients)
  assert len(train_idx) + len(val_idx) + len(test_idx) == len(meta)
  ```

- **T0 và các biến có tại T0:** T0 là lúc chụp xong ảnh đáy mắt, trước khi có người đọc. Đầu vào duy nhất là điểm ảnh RGB. `age`, `sex` có tại T0 nhưng không dùng. `label`, `label_code` chỉ có sau T0 (do người đọc gán) nên chỉ dùng làm nhãn, không đưa vào mô hình.
- **Ngưỡng quyết định chọn trên tập nào:** không chọn trên tập nào, giữ 0,5 (`NB:103`). Hệ quả là Sensitivity thấp, xem E3.
- **Lỗ hổng còn lại:** mã bệnh nhân khác nhau không bảo đảm ảnh khác nhau. Kiểm tra ảnh trùng, gần trùng: ⏳ **CHỜ COLAB** (`src/kiem_tra_du_lieu.py`).

### A3. Tái lập từ clone sạch

- **Lệnh tái lập** (cần GPU):

  ```bash
  git clone -b gd6-evaluation-xai https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus.git
  cd 176336_N13_AMD-Fundus/submissions/amd_nhom13 && bash run_all.sh
  python src/so_sanh_tai_lap.py --moi src/amd_odir5k_outputs
  ```

- **Môi trường của lần chạy đã nộp:** Python 3.13.18, PyTorch 2.14.1+cu130, `requirements.txt` cố định phiên bản; seed chia tập 42, seed huấn luyện 42/43/44; Google Colab, Tesla T4; 14:15–14:38 ngày 24/12/2026 (giờ Việt Nam), huấn luyện 20,5 phút (`results/run_config.json`).
- **Đã làm ngày 26/12/2026, không cần GPU:** clone mới tại `62e004f4681952b675af05a27dac6ce18b761596`, Python 3.13.18, numpy 2.4.6, scikit-learn 1.6.1. Chạy lại đúng đoạn mã đánh giá của notebook trên `test_probabilities.csv` (2.000 lần bootstrap, 51 giây): `test_metrics_ci95.csv` và `difference_…csv` lệch 0; `ablation_mean_std.csv` giống hệt; độ đo của 12 mô hình lệch tối đa 1,1×10⁻¹⁶. Vẽ lại được đủ 9 hình, kích thước ảnh lệch 1–2 pixel. Đây là tái lập phần **đánh giá**, chưa phải huấn luyện lại.
- **Huấn luyện lại từ clone sạch:** ⏳ **CHỜ COLAB**.

| Chỉ số (seed 42) | KT2 B1 | Báo cáo v2 | Báo cáo v3 | Tính lại từ xác suất (26/12, `62e004f`) | Huấn luyện lại |
|---|---|---|---|---|---|
| Baseline: Sensitivity | Chưa chạy | 0,875 | 0,484 | 0,484 | ⏳ |
| Baseline: Specificity | Chưa chạy | 0,757 | 0,988 | 0,988 | ⏳ |
| Baseline: ROC-AUC | Chưa chạy | 0,917 | 0,884 | 0,884 | ⏳ |
| Baseline: PR-AUC | Chưa chạy | Không có | 0,587 | 0,587 | ⏳ |
| Đề xuất: Sensitivity | Chưa chạy | 0,896 (dự kiến) | 0,355 | 0,355 | ⏳ |
| Đề xuất: ROC-AUC | Chưa chạy | 0,928 (dự kiến) | 0,908 | 0,908 | ⏳ |
| Đề xuất: PR-AUC | Chưa chạy | Không có | 0,611 | 0,611 | ⏳ |

**Vì sao v2 và v3 lệch nhau:** tập test khác nhau (85 ảnh, 56,5% AMD so với 465 ảnh, 6,7% AMD), v2 giảm mẫu Normal về 1:1, và cột "dự kiến" của v2 không phải kết quả chạy.

## B. Review

### B1. Review tự động

- Ngày chạy: 26/12/2026. SHA được review:

  | Lần | SHA | ✅ | ⚠️ | ❌ | Thay đổi trước lần này |
  |---|---|---|---|---|---|
  | 1 | `62e004f4681952b675af05a27dac6ce18b761596` | 39 | 3 | 0 | Bản nộp của PR #41 |
  | 2 | `6b831e28e6bac15f16261691bfa9dfbd581bf990` | 39 | 3 | 0 | Thêm DOI còn thiếu |
  | 3 | `c9dd20112c617bde719ef9ed3540a36ee29b3e53` | 40 | 2 | 1 | Thêm bản nháp bài này; phát sinh một ❌ giả |
  | 4 | Commit ngay sau lần 3 | 40 | 3 | 0 | Sửa cách viết gây ❌ giả |

- Lệnh: `python scripts/validate_submission.py submissions/amd_nhom13` → `[PASSED]`; `python scripts/review_project.py submissions/amd_nhom13 --milestone final --online`
- Bảng dưới là dự báo theo tiêu chí; các mốc M1–M4 không đổi màu qua bốn lần chạy.

| Mốc | Tiêu chí | Dự báo | Ghi chú |
|---|---|---|---|
| M0 | Cấu trúc & thông tin bài nộp | 🟢 | |
| M1 | Tính cấp thiết & phát biểu bài toán | 🟢 | |
| M1 | Khảo sát y văn | 🟢 | |
| M1 | Thẩm định & khám phá dữ liệu (EDA) | 🟢 | Nhóm thấy quá lạc quan: chưa có thống kê tuổi, giới |
| M1 | Kỷ luật Git & báo cáo tuần | 🟡 | ⚠️ `M1.GIT` |
| M2 | Chống rò rỉ (Zero-Leakage) | 🟢 | |
| M2 | Tiền xử lý đặc thù y sinh | 🟢 | Có một mục ✅ sai, xem B2 |
| M2 | Mô hình baseline đối chứng | 🟢 | Có một mục ✅ sai, xem B2 |
| M2 | Quy trình Pull Request & Review | 👤 | GV đánh giá |
| M3 | Tính sáng tạo & hợp lý của mô hình | 👤 | GV đánh giá |
| M3 | Ablation Study | 🟢 | |
| M3 | Huấn luyện & chống quá khớp | 🟢 | |
| M3 | Theo dõi huấn luyện | 🟡 | ⚠️ `M3.TRACKING` |
| M4 | Đa độ đo & khoảng tin cậy | 🟢 | |
| M4 | XAI | 🟢 | Một mục 👤 |
| M4 | Phân tích lỗi sai | 🟢 | |
| FINAL | Bài báo IEEE · Tái lập · Slide | 🟢 🟢 🟢 | |
| FINAL | Vấn đáp | 👤 | GV đánh giá |
| Liêm chính | Trích dẫn truy vết được | ⚠️ | `I.CITATION_INTEGRITY` |
| Liêm chính | Số liệu truy vết được tới output | ✅ | Tìm thấy 66/77 số trong bảng; các số còn lại là số của báo cáo v2 hoặc của bài báo khác |

### B2. Xử lý phát hiện

Người xử lý mọi mục: 20233811, có Claude hỗ trợ.

| Mã check | Mức | file:dòng | Lỗi thật / dương tính giả | Hành động | Kết quả review lại |
|---|---|---|---|---|---|
| `M1.GIT` | ⚠️ | Lịch sử git | **Lỗi thật.** Chỉ có `gd5-proposed-model`; không có Issue tuần | Tạo thêm `gd6-evaluation-xai` là nhánh nộp bài này. Không tạo lùi gd1–gd4 vì sẽ là lịch sử giả | Vẫn ⚠️: còn thiếu gd1–gd4, gd7 và Issue tuần |
| `M3.TRACKING` | ⚠️ | Ô 16, dòng 20-21 | **Lỗi thật ở mức nhẹ.** Có `training_history.csv` (116 epoch của 12 lần chạy) và đường huấn luyện, chưa có dashboard công khai | Giải trình; nếu phải huấn luyện lại cho Final thì thêm TensorBoard | Vẫn ⚠️ |
| `I.CITATION_INTEGRITY` | ⚠️ | `references.bib:225` | **Một nửa thật:** `li2021odir` thiếu DOI. **Một nửa giả:** "DOI không xác minh được" do máy chạy bị chặn `api.crossref.org` (HTTP 403), không phải DOI sai | Thêm DOI `10.1007/978-3-030-71058-3_11` ở `6b831e2` | Hết lỗi thiếu DOI (23/23). Phần Crossref: ⏳ **CHỜ COLAB** |
| `I.CITATION_INTEGRITY` (lần 3) | ❌ | `kiem_tra_lan_3.md` tại `c9dd201` | **Dương tính giả.** Công cụ coi chuỗi trong dấu nháy ngược có dạng chữ + 4 số + chữ là mã trích dẫn (`scripts/review_project.py:299`), nên nhận nhầm SHA b1079dd | Viết SHA này thành liên kết | Hết ❌ |

**Các mục ✅ mà nhóm cho là công cụ kết luận sai theo hướng có lợi cho nhóm:**

| Mã check | Vì sao sai | Thực tế |
|---|---|---|
| `T.MACULA_ROI` ✅ | Bắt chữ "MACULA" trong chuỗi nhãn `AGE RELATED MACULAR DEGENERATION` (`NB:272`, thân hàm), không phải code cắt ảnh | **Chưa cắt ROI hoàng điểm** |
| `M2.BASELINE` ✅ (≥ 2 baseline) | Đếm cả `ChannelAttention`, `FocalLoss`… là "mô hình" | Chỉ có **một** baseline là ResNet-18; KT1 cam kết hai |
| `M2.LEAK_RESAMPLE` ➖ ("không dùng oversampling") | Không nhận ra `WeightedRandomSampler` | Có oversampling, chỉ trên train (`NB:867`) |
| `M4.METRICS` ✅ ("multiclass; Dice, Kappa") | Hồ sơ đề tài gốc là đa lớp; Dice và Kappa lấy từ bảng y văn | Bài toán nhị phân; không tính Dice hay Kappa |

### B3. Review nội bộ qua PR

**Chưa đạt.** Fork có 0 Pull Request nội bộ (GitHub API, 26/12/2026). Nhóm chỉ có một thành viên nên không có reviewer khác tác giả. Nhóm không tự mở rồi tự duyệt PR cho đủ số. ⏳ **CHỜ SV:** hỏi giảng viên cách áp dụng yêu cầu này cho nhóm một người.

Review thật duy nhất là của giảng viên ở PR nộp bài. PR này nằm trên repo lớp, không phải trên fork, nên nhóm chỉ nêu để tham khảo:

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| [#41](https://github.com/fossbk-spec/hmyt-project/pull/41) | 20233811 | Giảng viên | (1) Khôi phục thư mục ví dụ đã xóa nhầm | `2a2d465` | Kiểm tra `git status` trước khi commit |
| #41 | 20233811 | Giảng viên | (2) README là của đề tài khác; (3) `submission.json` và thân PR sai thông tin | `3ccbcfc` | Đọc lại file mẫu sau khi chép |
| #41 | 20233811 | Giảng viên | (4) Notebook chưa chạy | [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1) | Chỉ báo cáo số có output |
| #41 | 20233811 | Giảng viên | (5) Thiếu tài liệu, PR-AUC, khoảng tin cậy 95% | `3ccbcfc`, [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1) | Đối chiếu rubric trước khi nộp |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | **Chưa** | Có nguồn và link (`README.md`, mục Dữ liệu); chưa có phiên bản, giấy phép | Chạy `src/kiem_tra_du_lieu.py`; đọc và ghi lại điều khoản |
| Chia theo bệnh nhân + assert | Đạt | `NB:794-803` | |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | Không có scaler hay imputer học từ dữ liệu (`NB:841`); lấy mẫu có trọng số chỉ trên train (`NB:867`) | |
| Cố định random seed | Đạt | `NB:93`, hàm `set_seed`; chưa chứng minh huấn luyện lại ra đúng số cũ | |
| `requirements.txt` cố định phiên bản; README có lệnh tái lập | Đạt | `requirements.txt`, `run_all.sh`, `README.md`, mục "Cách chạy lại" | |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Đạt | `results/test_metrics_ci95.csv` | |
| XAI + phân tích lỗi | Đạt | `results/gradcam_cases.png` (4 TP, 4 FP, 4 FN), báo cáo v3 mục 7.5; chưa có bác sĩ xác nhận | |
| Số liệu truy vết được tới output | Đạt | `src/so_sanh_tai_lap.py` → 16/16 mục OK | |
| Trích dẫn có trong `.bib`, DOI đã xác minh | **Chưa** | 23/23 có DOI; `mathieu2024deepalienornet` chưa thấy DOI ở nguồn đối chiếu (`docs/xac_minh_trich_dan.md`) | Chạy `--online` trên máy có mạng |
| AI Disclosure + `docs/ai_disclosure_log.md` | **Chưa** | Có đủ hai nơi; ô xác nhận của sinh viên (mục 5 của log) chưa đánh dấu | ⏳ **CHỜ SV** đọc và xác nhận |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2:** không so được từng bài, vì KT1 chỉ nêu 8 trường và tiêu chí chọn, KT2 không có ma trận. Đối chiếu 8 trường của KT1 với ma trận hiện tại: có đủ tên bài, năm, dữ liệu, mô hình, độ đo và kết quả, hạn chế; **thiếu cột cách chia dữ liệu (Data Split Protocol)**, hiện chỉ nhắc tới ở G1. Báo cáo v2 có 5 bài trong bảng; bản hiện tại có 14 bài: giữ 4, thay 1 (tài liệu [1]), thêm 9.

| # bài | Số liệu trong ma trận | Vị trí trong bài gốc | Khớp? |
|---|---|---|---|
| 1. Hsu 2026 [22] | Kiểm định ngoài: Specificity 96,44% | Phần tóm tắt (937 ảnh); toàn văn chưa đọc | Khớp. Lưu ý: tập test nội bộ là 92,43% |
| 2. Peng 2019 [19] | AMD muộn: AUC 0,97 | Phần tóm tắt, mục Results (bản arXiv 1811.07492) | Khớp |
| 3. Grassmann 2018 [18] | Kappa có trọng số 92% | Bảng 2, trang 5 (bản PDF của Helmholtz Munich): 92,14% | Khớp sau khi làm tròn |

- **Cách chọn ngẫu nhiên:** tách cột kết quả của `report/ma_tran_y_van.md` thành 31 số liệu theo thứ tự trong bảng, rồi chạy `random.Random(42).sample(range(31), 3)` → vị trí 20, 3, 0.
- **Kết quả kiểm DOI (`--online`):** ngày 26/12/2026 không kết nối được Crossref (HTTP 403) nên chưa xác minh tự động được DOI nào. ⏳ **CHỜ COLAB**.
- **So sánh với y văn bằng kết quả cuối:**

| Công trình | Dữ liệu | Kết quả của họ | Kết quả của nhóm | Vì sao không công bằng |
|---|---|---|---|---|
| Agarwal 2026 [8] | ODIR, 270 Normal + 266 AMD | Accuracy 95,43% | Accuracy 0,955 / 0,948 | Accuracy gần bằng nhau nhưng khác ý nghĩa: ở tập test của nhóm, đoán toàn Normal đã đạt 0,933 |
| Shi 2025 [9] | ADAM, 400 ảnh | AUC 0,96 | ROC-AUC 0,884 / 0,908 | Khác dữ liệu, có nhãn tổn thương để học đa nhiệm |
| Hsu 2026 [22] | 937 ảnh kiểm định ngoài | Sensitivity 90,03% | 0,484 / 0,355 | Họ phát hiện AMD cần chuyển tuyến và chọn ngưỡng khác; nhóm giữ 0,5 và chưa kiểm định ngoài |

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

KT2 không có timeline, người phụ trách hay ngày dự kiến, nên **không tính được số ngày lệch theo KT2**. Nhóm đối chiếu với hai kế hoạch có thật: M1 mục 5 (20/10/2026) và Bảng 4.1 của báo cáo v2 (14 tuần, không ghi ngày). Phụ trách mọi việc: 20233811.

| Việc | Mốc | Dự kiến | Ngày xong | Bằng chứng | Lệch + lý do |
|---|---|---|---|---|---|
| Kế hoạch đề tài | M1 | Tuần 1–2 | 20/10/2026 | `87a9699`, PR #7 | Không tính được: kế hoạch không ghi ngày |
| Xin quyền và tải dữ liệu | M1 | M1 mục 5; tuần 3 | Bỏ AREDS; ODIR-5K tải lại 24/12/2026 | `run_config.json` | Đổi dữ liệu |
| Phân tích dữ liệu, chia tập theo bệnh nhân | M2 | M1 mục 5; tuần 4 | 24/12/2026 | `split_summary.csv`, [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1) | Bản đầu ở báo cáo v2 (19/12) không còn output |
| Tiền xử lý, tăng cường dữ liệu | M2 | Tuần 5–6 | 24/12/2026 | `NB:841-848` | Mã có từ 19/12 (`d7a2445`), chạy thật 24/12 |
| Baseline ResNet-18 | M2 | M1 mục 5; tuần 7–9 | 24/12/2026 | `test_metrics_all_seeds.csv` | Trễ: tới 19/12 notebook vẫn chưa có output |
| Mô hình đề xuất, ablation | M3 | Tuần 10–11 | 24/12/2026 | `ablation_mean_std.csv` | Trễ cùng lý do |
| Kiểm tra trên dữ liệu mới | M4 | Tuần 12 | **Chưa làm** | — | Chưa có bộ dữ liệu ngoài đã xử lý |
| Grad-CAM, phân tích lỗi | M4 | M1 mục 5; tuần 13 | 24/12/2026 | `gradcam_cases.png` | Trễ cùng lý do |
| Báo cáo, slide | Final | Tuần 14 | Bản v2 19/12, bản v3 24/12/2026 | `d7a2445`, `a890229` | Sửa theo PR #41 |
| Phát sinh: sửa PR #41 | Final | Không có trong kế hoạch | 24/12/2026 | `2a2d465` … `62e004f` | 5 nhận xét của giảng viên |
| Phát sinh: bài kiểm tra 3 | — | Đề ngày 21/12/2026 | Đang làm | Nhánh `gd6-evaluation-xai` | — |

**Nguyên nhân chính:** kế hoạch không gắn ngày và không có Issue tuần, nên việc chưa chạy notebook chỉ lộ ra khi giảng viên review. ⏳ **CHỜ SV:** bổ sung lý do thật của từng việc trễ.

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1, gd2, gd3, gd4 | Không | — |
| `gd5-proposed-model` | Có | `97efd9be861c2b90f282b31a981adb4731f98b39` |
| `gd6-evaluation-xai` | Có | SHA trong comment xác nhận nộp bài |
| gd7 (`gd7-ieee-paper`) | Không | — |
| `submit/amd-nhom13` (nhánh của PR #41) | Có | `62e004f4681952b675af05a27dac6ce18b761596` |

- **Issue báo cáo tuần:** 0 / 15 tuần. Fork đang tắt tính năng Issues (`has_issues: false`).
- **Commit đúng quy ước:** 7/12 = 58%, tính tới `6b831e2`. **Cả 7 commit đúng quy ước là của Claude; 5 commit của sinh viên đều chưa đúng** (ví dụ "Report"). Lệnh đếm:

  ```bash
  git log --no-merges --author='thomphuong50\|Claude' --format=%s 006a1c7..6b831e2 \
    | grep -cE '^(feat|fix|docs|style|refactor|test|chore|perf|build|ci)\([^)]+\): .+'
  ```

- **Commit theo thành viên:** 20233811: 5 · Claude (công cụ AI, không phải thành viên): 7. Lệnh: `git shortlog -sn --no-merges --author='thomphuong50\|Claude' 006a1c7..6b831e2`.

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Conceptualization, Methodology | 20233811 | Chọn đề tài, thiết kế ResNet-18 + CBAM + Focal Loss, chia theo bệnh nhân | `87a9699`; notebook bản đầu ở `d7a2445` | KT1 không có bảng đóng góp |
| Software, Investigation | 20233811; Claude viết lại notebook | Notebook, lần chạy Colab 24/12 | `3ccbcfc`, [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1), `run_config.json` | Như trên |
| Data curation, Validation | 20233811; Claude viết script | Phân tập, datasheet, kiểm tra tái lập | `split_assignments.csv`, `docs/datasheet_odir5k.md`, `6b831e2` | Như trên |
| Writing, Visualization | 20233811; Claude viết và cập nhật bản v3 | Báo cáo, slide | `d7a2445` (bản v2), `a890229` (bản v3) | Như trên |

Nhóm một người nên không có chuyển vai trò giữa các thành viên. Công cụ AI không phải tác giả; phạm vi hỗ trợ ghi ở mục F.

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 mục 6) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Ít loại máy chụp, ít quần thể | Dữ liệu từ nhiều máy (Canon, Zeiss, Kowa) nhưng chỉ ở Trung Quốc; chưa đo được ảnh hưởng | Nêu trong hạn chế, chưa kiểm định ngoài | `docs/datasheet_odir5k.md`, mục 3 và 6 |
| Nhãn khác nhau giữa bác sĩ | Xảy ra ở dạng khác: bản dữ liệu chỉ giữ một nhãn mỗi mắt nên mất một số ca AMD; một ca FP (p = 0,88) có nhiều đốm vàng dù nhãn Normal | Ghi vào datasheet; chưa sửa nhãn | Datasheet mục 3; báo cáo v3 mục 7.5 |
| Ít ca AMD muộn, lệch lớp | Không có nhãn giai đoạn; lệch lớp 1:10,8 | Chuyển 2 lớp, lấy mẫu có trọng số, báo cáo PR-AUC | `split_summary.csv`, `NB:867` |
| Chất lượng ảnh kém | Chưa lọc và chưa đo | Chưa xử lý | `docs/phu_luc_tripod_probast.md`, mục 11 |
| Cần kiểm chứng ngoài | Chưa làm | Hạ mức kết luận xuống "kiểm định nội bộ" | Báo cáo v3 mục 8.4 |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| Muộn nhất 19/12/2026 | Dùng ODIR-5K, 2 lớp | AREDS hoặc iChallenge-AMD với 3–4 giai đoạn | ODIR-5K tải được ngay, có mã bệnh nhân; không có nhãn giai đoạn | `d7a2445`; M1 mục 3 |
| 19/12/2026 (mã), 24/12/2026 (kết quả) | Giữ phân bố lớp thật ở validation và test | Giảm mẫu Normal về 1:1 như kết quả trong báo cáo v2 | Cân bằng tập test làm Accuracy và Precision không phản ánh thực tế | `d7a2445` (notebook), [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1); báo cáo v3 mục 3.3 |
| 24/12/2026 | Bỏ trọng số α của Focal Loss | α theo tần suất lớp (bản notebook 19/12) | Tập train đã cân bằng bằng lấy mẫu; thêm α là bù hai lần | `3ccbcfc`, notebook mục 5 |
| 24/12/2026 | Bootstrap theo bệnh nhân, ablation 3 seed | Một seed, không có CI (báo cáo v2) | Hai mắt của một người không độc lập; cần biết dao động | `NB:1594` |

Hai quyết định cuối do Claude đề xuất khi sửa bài theo nhận xét của giảng viên. ⏳ **CHỜ SV** xác nhận đã hiểu và đồng ý.

- **Rủi ro còn lại đến Final:** Sensitivity thấp ở ngưỡng 0,5; giấy phép và phiên bản dữ liệu chưa rõ; có thể còn ảnh trùng; trọng số mô hình không được lưu nên muốn dự đoán lại phải huấn luyện lại; sinh viên chưa nắm hết phần do AI viết khi vấn đáp.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Có kế hoạch dữ liệu sơ bộ ở M1; DMP đầu tiên viết ngày 26/12 | `bao_cao_m1.md` mục 3; D2; `dmp.json` | DMP viết sau khi đã chạy xong, nên không ngăn được lỗi ở D5 |
| 2. Thu thập | Không thu thập mới; tải ODIR-5K từ Hugging Face | `NB:291`, `run_config.json` | Không lưu revision và checksum của lần tải 24/12 |
| 3. Xử lý và làm sạch | Giữ hai nhãn AMD và Normal, loại 3.253 ảnh | `NB:272`, `NB:298` | Không lọc ảnh mờ; chưa tìm ảnh trùng |
| 4. Chuẩn hóa | Resize 224×224, chuẩn hóa ImageNet; nhãn về 0/1 | `NB:532`, `NB:841` | Chưa ánh xạ sang ICD-10 hay SNOMED CT |
| 5. Phân tích và tái lập | Chia theo bệnh nhân, 3 seed, 95% CI, checksum kết quả | `results/SHA256SUMS`, `src/so_sanh_tai_lap.py` | Chưa huấn luyện lại từ clone sạch |
| 6. FAIR và chia sẻ | Mã, kết quả, danh sách phân tập công khai trên GitHub | `results/`, `docs/datasheet_odir5k.md` | Chưa có DOI hay bản Release; repo chưa ghi giấy phép cho phần của nhóm |
| 7. Lưu trữ và hủy an toàn | Bộ ảnh chỉ nằm trong phiên Colab, mất khi phiên đóng | Repo không chứa bộ ảnh | Trọng số `.pt` cũng mất theo phiên Colab |
| Lớp ngang: quản trị | Một người quyết định; thay đổi ghi ở 0.2 và C4 | Lịch sử git | Không có người kiểm tra chéo |
| Lớp ngang: bảo mật, riêng tư | Chỉ dùng mã số bệnh nhân; đổi tên file từ họ tên sang MSSV | `2a2d465` | Lịch sử git trước commit này vẫn còn tên file cũ |
| Lớp ngang: pháp lý, đạo đức | Dữ liệu công khai đã khử định danh theo trang chính thức | [OIA-ODIR](https://github.com/nkicsl/OIA-ODIR) | Trang chính thức không nêu giấy phép |
| Lớp ngang: Data Steward | 20233811 | D2, thành tố 6 | Chưa có lịch kiểm tra trước ngày 26/12 |

### D2. DMP rút gọn

**1. Loại dữ liệu**

| Loại | Nội dung | Định dạng, dung lượng | Số mẫu |
|---|---|---|---|
| Thô | ODIR-5K, bản `bumbledeep/odir`: ảnh đáy mắt và 5 cột thông tin | Một file Parquet, 397 MB | 6.392 ảnh |
| Dẫn xuất trung gian | Ảnh 224×224 RGB | Mảng `uint8` trong RAM, 473 MB, không lưu | 3.139 ảnh |
| Dẫn xuất lưu lại | Danh sách phân tập, xác suất, độ đo, lịch sử huấn luyện, hình | CSV, JSON, PNG; khoảng 4,6 MB trong `results/` | 3.139 dòng phân tập; 465 dòng xác suất × 12 mô hình |
| Trọng số | 4 mô hình seed 42 | `.pt`, chỉ có trong phiên Colab | Không còn giữ |

**2. Công cụ, phần mềm, mã nguồn.** Python 3.13, `datasets` 5.0.1 để đọc Parquet, PyTorch 2.14.1, scikit-learn 1.6.1 (đủ danh sách ở `requirements.txt`). Mã: notebook và ba script trong `src/`. Muốn kiểm tra kết quả chỉ cần `src/so_sanh_tai_lap.py`, không cần GPU hay bộ ảnh.

**3. Chuẩn dữ liệu.** DICOM: Không áp dụng — bản phân phối là ảnh thường trong Parquet, không có thẻ DICOM. ICD-10 và SNOMED CT: chưa dùng; nhãn là chuỗi tự do của ODIR (`normal`, `age_related_macular_degeneration`). Hệ quả: muốn ghép với bệnh án hoặc bộ dữ liệu khác phải ánh xạ tay, và nhãn không cho biết giai đoạn AMD. Ánh xạ dự kiến: AMD → ICD-10 H35.3. Mô tả dữ liệu theo mẫu datasheet: `docs/datasheet_odir5k.md`.

**4. Bảo tồn, kho lưu trữ, thời hạn**

- *Dữ liệu thô:* không sao chép vào repo; nguồn là Hugging Face. Revision và SHA-256: ⏳ **CHỜ COLAB**.
- *Kết quả, mã nguồn:* GitHub công khai; định danh là commit SHA và `results/SHA256SUMS`. Kế hoạch: tạo Release khi nộp Final.
- *Trọng số:* chưa lưu. Kế hoạch: lần huấn luyện tới lưu 4 file `.pt` lên Google Drive của nhóm kèm SHA-256.
- *Chia sẻ công khai:* mã, kết quả, danh sách phân tập. *Không chia sẻ:* bộ ảnh gốc.
- *Khi kết thúc học phần:* ODIR-5K không cần cấp quyền nên không có nghĩa vụ hủy theo DUA; nhóm xóa bản tải tạm. Repo giữ nguyên vì là hồ sơ nộp bài.

**5. Truy cập, tái sử dụng, quyền riêng tư**

- *Căn cứ được dùng:* dữ liệu do ban tổ chức ODIR 2019 công bố để tải; nhóm chỉ dùng cho học tập. *Giấy phép:* chưa rõ; trang chính thức không nêu. Nhóm không phân phối lại bộ ảnh.
- *Khử định danh:* trang chính thức cho biết thông tin định danh được loại bỏ; nhóm chỉ thấy `patient_id` dạng số.
- *Rủi ro tái định danh đặc thù của ảnh đáy mắt:* (a) mạng mạch võng mạc là đặc trưng sinh trắc, ảnh có thể khớp với ảnh khác của cùng người; (b) chữ hoặc ký hiệu máy chụp in trên ảnh; (c) EXIF; (d) ghép tuổi, giới với mã bệnh nhân.
- *Đã làm:* không commit bộ ảnh; không đưa tuổi, giới vào `results/`. *Còn hở:* `sample_images.png`, `gradcam_cases.png` và notebook có một số ảnh minh họa; `split_assignments.csv` có `patient_id` của bộ công khai. Kiểm tra EXIF: ⏳ **CHỜ COLAB**.

**6. Giám sát thực hiện.** Data Steward: 20233811. Kiểm tra trước mỗi lần nộp: (1) `validate_submission.py`; (2) `src/so_sanh_tai_lap.py`; (3) không có ảnh bệnh nhân mới hay họ tên trong file. Lần đầu: 26/12/2026, cả (1) và (2) đạt. Chưa có Issue theo dõi định kỳ.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm |
|---|---|
| Protocol (làm gì, vì sao) | `report/bao_cao_m1.md`; báo cáo v3 mục 7.3 (thiết kế thực nghiệm); `kiem_tra_lan_1.pdf` Phần I và IV |
| DMP (quản lý dữ liệu thế nào) | Mục D2 và `report/bai_kiem_tra/dmp.json` |
| CRF / bảng biến | Không có CRF vì không thu thập mới. Vai trò tương đương: bảng dưới đây và `results/split_assignments.csv`, mỗi dòng là một mắt tại một lần chụp |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| `image` | Ảnh đáy mắt màu của một mắt; **đầu vào duy nhất** | Ảnh RGB | Điểm ảnh | 0–255; resize 224×224 | Có | Cột `image` | 0% trong 3.139 ảnh (đọc được hết) |
| `patient_id` | Mã bệnh nhân; dùng để **chia tập** | Số nguyên | — | 0–4689 trong phần giữ lại; 1.985 giá trị | Có | Cột `patient_id` | 0% |
| `label` | Nhãn bệnh của mắt; dùng để **lọc và gán nhãn** | Chuỗi | — | 8 giá trị, xem `docs/datasheet_odir5k.md` | **Không**, do người đọc gán sau | Cột `label` | 0% trong phần giữ lại |
| `label_code` | Mã số của nhãn; không dùng, để tránh suy diễn sai | Chưa kiểm tra | — | ⏳ **CHỜ COLAB** | Không | Cột `label_code` | ⏳ |
| `age` | Tuổi bệnh nhân; không đưa vào mô hình | Số | Năm | ⏳ **CHỜ COLAB** | Có | Cột `age` | ⏳ |
| `sex` | Giới; không đưa vào mô hình | Chuỗi | — | ⏳ **CHỜ COLAB** | Có | Cột `sex` | ⏳ |
| `raw_index` | Số thứ tự dòng trong bản gốc; khóa truy vết | Số nguyên | — | 0–6386 trong phần giữ lại | Không phải dữ liệu lâm sàng | Tạo ở `NB:291` | 0% |
| `target` | Nhãn số | Số nguyên | — | 1 = AMD, 0 = Normal | Không | Từ `label`, `NB:272` | 0% |
| `class_name` | Tên lớp | Chuỗi | — | `AMD`, `Normal` | Không | Từ `target` | 0% |
| `split` | Tập được chia vào | Chuỗi | — | `train`, `val`, `test` | Không phải dữ liệu lâm sàng | `NB:794-795` | 0% |
| `prob_AMD` | Xác suất AMD do mô hình đề xuất dự đoán | Số thực | — | 0–1 | Đầu ra | `test_predictions_proposed.csv` | 0% trong 465 ảnh test |
| `outcome` | Loại kết quả ở ngưỡng 0,5 | Chuỗi | — | TP, FP, FN, TN | Đầu ra | như trên | 0% |

Bản dữ liệu không ghi mắt trái hay mắt phải, máy chụp, ngày chụp, nên không phân tích theo các yếu tố này được.

### D4. Truy vết nguồn gốc

```mermaid
flowchart TD
  A["ODIR-5K gốc<br/>5.000 BN / 10.000 ảnh"] --> B["Bản một nhãn mỗi mắt trên Hugging Face<br/>6.392 ảnh"]
  B -->|"loại 3.253 ảnh nhãn bệnh khác"| C["AMD + Normal<br/>1.985 BN / 3.139 ảnh"]
  C --> D["AMD: 154 BN / 266 ảnh<br/>Normal: 1.852 BN / 2.873 ảnh"]
  D --> E["Train<br/>1.389 BN / 2.196 ảnh<br/>190 AMD"]
  D --> F["Validation<br/>298 BN / 478 ảnh<br/>45 AMD"]
  D --> G["Test<br/>298 BN / 465 ảnh<br/>31 AMD của 16 BN"]
```

- 154 + 1.852 = 2.006, nhiều hơn 1.985 đúng 21 người: họ có một mắt AMD và một mắt Normal (output notebook ô 7).
- **So với KT1 (EDA):** KT1 Phần III chỉ nêu các thống kê cần làm, không có con số nào, nên không có số để đối chiếu. Bảng trên là lần đầu nhóm có đủ số ở cả hai cấp độ ảnh và bệnh nhân mà KT1 câu 3.2 yêu cầu. **So với KT2 B1:** KT2 chưa có cỡ mẫu thật (đính chính số 2 ở 0.2).
- **So với báo cáo v2:** 558 ảnh (279 AMD + 279 Normal) thành 3.139 ảnh, vì không còn giảm mẫu Normal. Số AMD là 279 ở v2 và 266 hiện nay. Cách giải thích hợp lý nhất: v2 gán nhãn theo từ khóa chẩn đoán, còn bản hiện tại dùng cột một nhãn. Nghiên cứu [arXiv 2611.39106](https://arxiv.org/pdf/2611.39106) (Bảng 2) cũng thấy 266 so với 278 giữa hai cách trên cùng bộ dữ liệu. Nhóm chưa chứng minh được vì mã của v2 không có trong repo.
- **Phiên bản + checksum:** KT2 không ghi. Dữ liệu thô: ⏳ **CHỜ COLAB**. Danh sách phân tập: SHA-256 `1a56c1ac6af0bc83e9e8d5172aff95ff19560965ebde545361eb17cb5ed453bf`.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Chỉ giữ nhãn ghi rõ AMD hoặc Normal | Loại 3.253 ảnh | `NB:272`, `NB:298` | Đúng phạm vi hai lớp; không suy diễn từ `label_code` |
| Dừng nếu thiếu `patient_id` | 0 ảnh | Notebook ô 5, dòng 13-14 | Không chia theo bệnh nhân được nếu thiếu mã |
| Không giảm mẫu Normal | Giữ lại toàn bộ 2.873 ảnh Normal | Ô 9 | Giữ phân bố lớp |
| Không loại ảnh mờ, thiếu sáng | 0 ảnh bị loại; chưa đếm được số ảnh kém | — | Chưa có tiêu chí chất lượng; là khoảng trống |
| Không sửa nhãn bị rút gọn | Ước tính khoảng 12 mắt AMD bị mất trên toàn bộ dữ liệu (theo arXiv 2611.39106) | — | Bản đang dùng không có cột từ khóa gốc |

### D5. Lỗi thượng nguồn

- **Lỗi:** giảm mẫu lớp Normal về 1:1 **trước khi** chia tập, nên cả tập validation và test cũng bị cân bằng nhân tạo (test có 56,5% AMD).
- **Phát hiện ở đâu, khi nào:** báo cáo v2 (19/12/2026, mục 6.6) nêu đây là hạn chế nhưng vẫn dùng kết quả đó. Notebook cùng ngày (`d7a2445`) đã giữ toàn bộ ảnh Normal nhưng chưa được chạy. Tới 24/12/2026, sau nhận xét của giảng viên, mới có kết quả thay thế.
- **Gốc ở giai đoạn:** 3 (xử lý và làm sạch). Hậu quả hiện ra ở giai đoạn 5 (phân tích).
- **Chi phí sửa:** 2 commit (`3ccbcfc`, [b1079dd](https://github.com/thomphuong50-pixel/176336_N13_AMD-Fundus/commit/b1079dded370d19395a5f5f8666b740dbcdd0ca1)), cách nhau 73 phút, trong đó huấn luyện lại 12 mô hình mất 20,5 phút; không có nhật ký giờ công. Toàn bộ số liệu ở Chương 3, 6, 7 của báo cáo và các slide kết quả phải thay. Baseline: Accuracy 0,824 → 0,955 nhưng Sensitivity 0,875 → 0,484. Hai lần chạy khác nhiều yếu tố nên không quy hết chênh lệch cho riêng lỗi này.
- **Mục DMP lẽ ra đã chặn:** thành tố 1 (phải ghi số mẫu của từng bước) và thành tố 6 (kiểm tra tỉ lệ lớp của test trước khi huấn luyện).
- **Lỗi thượng nguồn thứ hai, chưa sửa:** bản dữ liệu chỉ giữ một nhãn mỗi mắt, phát hiện ngày 26/12/2026 khi làm bài này. Gốc ở giai đoạn 3 nhưng do bên phân phối lại gây ra. Muốn sửa phải quay về file chú thích gốc có từ khóa chẩn đoán rồi chạy lại toàn bộ.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

KT1 (câu 1.1, 1.2) đặt bài toán: sàng lọc và hỗ trợ phát hiện AMD ở người cao tuổi qua ảnh đáy mắt, với Sensitivity là độ đo chính.

| Câu hỏi | Gap | Phương pháp | Kết quả (95% CI) | Hạn chế |
|---|---|---|---|---|
| Từ một ảnh đáy mắt, mô hình có phát hiện được AMD để hỗ trợ sàng lọc, ưu tiên không bỏ sót? (KT1) | G1, G2 | Chia theo bệnh nhân, giữ phân bố lớp, ResNet-18 | Sensitivity 0,484 (0,250–0,730); Specificity 0,988 (0,978–0,998); PR-AUC 0,587 (0,340–0,790) | Test chỉ có 16 bệnh nhân AMD; ngưỡng 0,5 |
| CBAM và Focal Loss có giúp tốt hơn baseline? (thêm sau KT1) | G3 | Ablation 4 cấu hình × 3 seed; bootstrap ghép cặp | Chênh lệch Sensitivity −0,129 (−0,308 đến 0,033); PR-AUC +0,023 (−0,105 đến 0,158) | Mọi khoảng tin cậy đều chứa 0 |
| Mô hình có tổng quát trên dữ liệu độc lập? (Khoảng trống 2 của KT1) | G4 | Chưa làm | Không có | Một nguồn dữ liệu, chưa kiểm định ngoài |

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không:** trả lời được một phần, và câu trả lời là **chưa đủ để sàng lọc**. Mô hình xếp hạng ảnh khá tốt (ROC-AUC 0,884 và 0,908) nhưng ở ngưỡng 0,5 bỏ sót 16/31 và 20/31 ảnh AMD, trái với ưu tiên ở KT1 là giảm FN. Chưa có bằng chứng mô hình đề xuất tốt hơn baseline.

### E2. PROBAST+AI lần 2

KT2 không có bảng PROBAST+AI. Cột thứ hai lấy từ lần tự đánh giá đầu tiên của nhóm: phụ lục báo cáo v2, Bảng PL.3.

| Miền | Lần đầu (báo cáo v2, 19/12) | Hiện nay (đánh giá mô hình) | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Chưa rõ | **Cao** | Bỏ cân bằng 1:1 là tốt hơn, nhưng nhìn lại thì loại hết bệnh khác tạo quần thể không giống sàng lọc thật | `docs/phu_luc_tripod_probast.md`, mục B |
| Biến dự báo | Chưa rõ | Chưa rõ | Không đổi: ảnh đã qua xử lý của bên thứ ba, chưa biết các bước | `docs/datasheet_odir5k.md`, mục 4 |
| Kết cục | Chưa rõ | Chưa rõ, nghiêng về cao | Có thêm bằng chứng nhãn bị rút gọn (266 so với 278 mắt AMD); chưa biết độ đồng thuận | Datasheet, mục 3 |
| Phân tích | Cao | Cao | Đã thêm 95% CI, 3 seed, Brier; vẫn ít ca AMD, một phép chia, chưa kiểm định ngoài | `results/test_metrics_ci95.csv`, `split_summary.csv` |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Bỏ sót hơn nửa số ảnh AMD ở ngưỡng 0,5; ngưỡng không được chọn theo mục tiêu lâm sàng | `run_config.json`: FN 16 và 20 trên 31 | Không thể nói mô hình dùng được cho sàng lọc | **Được:** lưu xác suất validation, chọn ngưỡng trên validation, rồi báo cáo trên test |
| 2 | Quá ít bệnh nhân AMD trong test (16 người), một phép chia, không kiểm định ngoài | `split_assignments.csv`; khoảng tin cậy Sensitivity rộng 0,48 | Không phân biệt được hai mô hình; kết quả có thể đổi nếu chia khác | **Một phần:** cross-validation theo bệnh nhân làm được; kiểm định ngoài khó kịp |
| 3 | Chất lượng và nguồn gốc nhãn: mỗi mắt một nhãn, không rõ độ đồng thuận, chưa có phiên bản, giấy phép, chưa kiểm tra ảnh trùng | Datasheet mục 3 và 7; D4 | Độ đo có thể lệch theo hướng chưa biết | **Một phần:** kiểm tra ảnh trùng, phiên bản bằng `src/kiem_tra_du_lieu.py`; gán lại nhãn cần chạy lại từ đầu |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude (Anthropic), 24/12/2026 | Viết lại notebook, script vẽ hình; cập nhật báo cáo v3, slide v3, README; khảo sát y văn 14 bài; tài liệu trong `docs/` | Sinh viên tự chạy notebook trên Colab, đủ 15 ô mã không lỗi. Chi tiết: `docs/ai_disclosure_log.md` |
| Claude (Anthropic), 26/12/2026 | **Soạn toàn bộ bản nháp bài kiểm tra 3 này**, README của thư mục, `dmp.json`, `src/so_sanh_tai_lap.py`, `src/kiem_tra_du_lieu.py`; chạy công cụ review; đối chiếu 3 số liệu y văn; bổ sung một DOI | ⏳ **CHỜ SV:** đọc lại từng phần, đối chiếu file:dòng, điền các ô ⏳ và ghi ở đây đã kiểm tra những gì |
| ChatGPT (OpenAI), Gemini (Google) | Hướng dẫn chạy baseline và mô hình đề xuất (theo khai báo của sinh viên) | ⏳ **CHỜ SV** |

Nhóm chịu trách nhiệm về toàn bộ nội dung. Không đưa dữ liệu cần cấp quyền vào công cụ AI.

## Điểm thưởng

- **maDMP:** `report/bai_kiem_tra/dmp.json`, cùng nội dung với D2. Đã kiểm tra ngày 26/12/2026 bằng JSON Schema 1.2 của RDA DMP Common Standard, kết quả: hợp lệ, không có lỗi.

  ```bash
  pip install jsonschema
  git clone --depth 1 https://github.com/RDA-DMP-Common/RDA-DMP-Common-Standard.git
  python -m jsonschema -i submissions/amd_nhom13/report/bai_kiem_tra/dmp.json \
    RDA-DMP-Common-Standard/examples/JSON/JSON-schema/1.2/maDMP-schema-1.2.json
  ```

- **Review chéo:** Không áp dụng — nhóm chưa được phân công nhóm nào.
