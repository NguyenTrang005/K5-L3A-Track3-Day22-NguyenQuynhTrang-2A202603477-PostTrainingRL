# Chạy Day 22 trên Colab T4

Code CPU đã push lên fork. Đây là bài mới: không dùng adapter Day 21.

1. Mở notebook `notebooks/01_train_colab.ipynb` trên Colab; chọn **Runtime → Change runtime type → T4 GPU**.
2. Trong ô cấu hình, đặt `REPO_URL = "https://github.com/NguyenTrang005/K5-L3A-Track3-Day22-NguyenQuynhTrang-2A202603477-PostTrainingRL.git"`, giữ `BRANCH = "main"`, `STAGE = "dev"`.
3. Chạy từ trên xuống và kết nối Drive. Notebook lưu trong `MyDrive/t3d22`; smoke trước, train GRPO/DAPO mỗi profile 60 bước, rồi sinh completion dev cho base/GRPO/DAPO. Một profile đã train xong sẽ được bỏ qua nếu artifacts trên Drive còn đầy đủ.
4. Tải `t3d22-dev.zip`, đặt ở gốc repo Day 22 và giải nén tại chỗ. Cần thấy `results/own/manifest.json` và `adapters/grpo`, `adapters/dapo` ở gốc, không nằm trong thư mục con `t3d22-dev/`.
5. Nhắn trợ lý sau khi giải nén để kiểm tra run, trace và dev, chọn threshold dựa trên dev rồi lock protocol. **Chưa chuyển STAGE sang heldout ở bước này.**

Lệnh kiểm tra dev trên laptop, đứng trong repo Day 22:

```powershell
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Path .work/tmp -Force | Out-Null
$env:TEMP = Join-Path (Get-Location) '.work/tmp'
$env:TMP = $env:TEMP
python run.py check-run results/own
python run.py trace --source own
python run.py check CP3 --with-own
python run.py eval --source own --split dev
```

Sau khi đọc dev, điền cả năm threshold vào ACCEPTANCE và giải thích trong REPORT. Tiếp đó:

```powershell
python run.py lock-protocol --source own
git add -A
git commit -m "CP4: lock protocol"
git push origin main
```

Commit này phải chứa cả `results/own/` và hai adapter, mỗi adapter không quá 50 MB. Chỉ sau khi push commit lock thành công mới đổi `STAGE = "heldout"` trên Colab và chạy lại từ đầu. Notebook lấy đúng code/adapter từ fork và tải `t3d22-heldout.zip`.

Giải nén held-out vào repo rồi chạy:

```powershell
python run.py eval --source own --split heldout --protocol results/protocol.json
python run.py check CP4 --with-own
git add -A
git commit -m "CP4: evaluate heldout"
git push origin main
python run.py hacking --source own --check
```

Cập nhật REPORT/REFLECTION bằng log thật, chạy `python evaluate.py --out results/score_public.json`, `python run.py check CP5 --with-own` và `python run.py submit-check` rồi commit/push CP5. Học viên tự nộp link fork lên LMS.

Không lưu notebook đã điền ngược lên fork vì cả ba notebook là file frozen. Không thay verifier/ACCEPTANCE/prompting sau khi lock; mô tả cách vá exploit trong REPORT. Không dùng mock để thay bằng chứng GPU. Nếu chưa có GPU, bản CPU dùng `python run.py submit-check --cpu-only`; các mục CHƯA ĐO được giữ nguyên và năm threshold vẫn null.
