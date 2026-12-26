# Ba bài kiểm tra — nhom13 — amd

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA / link gốc | Ghi chú |
|---|---|---|---|---|---|
| KT1 | [`kiem_tra_lan_1.pdf`](kiem_tra_lan_1.pdf) | ⏳ | MS Teams + Drive `02 Report/` | ⏳ link Drive | Xuất PDF từ bản .docx ngày 26/12/2026. **Che họ tên** ở dòng "Sinh viên thực hiện" và trong thông tin tác giả của file, thay bằng MSSV 20233811. Không sửa nội dung nào khác |
| KT2 | [`kiem_tra_lan_2.md`](kiem_tra_lan_2.md) | 09/11/2026 | Fork, nhánh `gd5-proposed-model` | `97efd9be861c2b90f282b31a981adb4731f98b39` | Chuyển bằng `git mv`, nội dung giống hệt bản gốc |
| KT3 | [`kiem_tra_lan_3.md`](kiem_tra_lan_3.md) | ⏳ | Fork, nhánh `gd6-evaluation-xai` | SHA ghi trong comment xác nhận | Bản nháp, còn các ô ⏳ |

File kèm theo: [`dmp.json`](dmp.json), kế hoạch quản lý dữ liệu theo RDA DMP Common Standard 1.2, cùng nội dung với mục D2 của KT3.

Kiểm tra KT2 không bị sửa (chạy từ thư mục gốc của repo, lệnh không in ra gì là đúng):

```bash
git diff 97efd9be861c2b90f282b31a981adb4731f98b39:submissions/amd_nhom13/report/kiem_tra_lan_2.md \
         HEAD:submissions/amd_nhom13/report/bai_kiem_tra/kiem_tra_lan_2.md
```
