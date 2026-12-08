# Báo cáo Day 22 · Nguyễn Quỳnh Trang · 2A202603477 · L3A

## 1 · Môi trường và phạm vi

Fork: https://github.com/NguyenTrang005/K5-L3A-Track3-Day22-NguyenQuynhTrang-2A202603477-PostTrainingRL.
Code CPU dùng cho train được commit qua CP0–CP4, mốc `18f1199` (xem lịch sử Git); bản báo cáo nằm ở commit CP5 sau mốc này. Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3; `results/preflight.json` báo `ok=true`. Môi trường laptop chỉ dùng CPU; TRL/GPU **CHƯA ĐO**, chưa chạy hai profile thật. Model/revision được hạ tầng pin trong `rlvr/prompting.py`; không đổi prompt hoặc decoding.

`python run.py test` tại thời điểm hoàn thiện code: 94 test đạt, 2 test GPU/smoke được loại theo marker. `check CP0` đến `check CP4` đạt ở chế độ CPU. Hash frozen không thay đổi: `submission/cpu_analysis.json` → `frozen_violations=[]`. Các test mock chỉ kiểm hạ tầng, không phải kết quả của model và không dùng để quyết định nhận checkpoint.

## 2 · Dữ liệu và calibration

Nguồn `results/data/manifest.json` (seed 22, difficulty standard): train GRPO 240 bài, train DAPO 240 bài, dev 160 bài và held-out 200 bài. Train/dev gồm pack_damage, restock, shortfall, three_batches; held-out chỉ có two_channels và two_sites, mỗi họ 100 bài. Bài được loại trùng theo ID, prompt SHA-256 và cây biểu thức chuẩn hóa, không rút gọn biểu thức thành đáp số. Phép cộng/nhân sắp hai toán hạng, phép trừ giữ thứ tự; hash split đã qua test tái lập seed 22.

DAPO giữ c từ 1 đến 7 trong 8 lượt calibration của model gốc, ưu tiên gần c=4 và lấy luân phiên theo họ. Có 60 ID mỗi họ; toàn bộ 240 ID và hash bảng passrate ở `results/calibration.json`. Với p̂=c/8 và G=8, xác suất zero-std dự đoán là p̂^8+(1−p̂)^8: trung bình GRPO **0.4227459555**, DAPO **0.0277216211** (nguồn `predicted_zero_std` cùng file). Đây là dự đoán từ Bernoulli correctness độc lập, không phải metric train; format, penalty, model cập nhật và phụ thuộc giữa mẫu có thể làm tỷ lệ thực khác.

## 3 · Profile, trace và metric train

Profile chung: G=8, batch sinh hiệu dụng 32, 60 bước, lr=2e-5, beta=0, seed=22, max completion 128 token, num_iterations=2. GRPO dùng loss trung bình theo completion, clip 0.2/0.2, reward correctness+format, không mask truncation. DAPO dùng loss theo token, clip 0.2/0.28, thêm phạt mềm độ dài, mask truncation, calibration và Dynamic Sampling (nguồn `rlvr/profiles.py`, `rlvr/rewards.py`, `rlvr/dynamic_sampling.py`). DynamicSampler giữ nhóm max−min>tol, sinh bù qua tối đa ba vòng rồi lấy nhóm zero-std dự phòng theo thứ tự đến nếu còn thiếu.

**CHƯA ĐO** trace và bốn metric tại hai step của mỗi profile vì chưa có `results/own/` từ GPU. Chưa có cơ sở khẳng định entropy, clipping, truncation hoặc zero-std tăng/giảm thực nghiệm. Khi có log: đối chiếu `frac_reward_zero_std` với dự đoán ở mục 2; `completions/clipped_ratio` là tỷ lệ completion bị cắt ở 128 token; `entropy` mô tả phân tán token; `clip_ratio/region_mean` mô tả clipping tỷ lệ xác suất. Hai loại clipped_ratio không đồng nghĩa.

Rollout reuse dùng cùng completion cho hai update; update thứ hai có ratio khác 1 nên clipping mới thể hiện rõ. Cần tách correctness, format và overlong penalty; reward tổng tăng có thể chỉ do đúng định dạng hoặc ngắn hơn, không chứng minh tính toán chính xác hơn.

## 4 · Dev, acceptance và held-out

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | CI 95% delta |
|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Lý do: chưa có raw completion dev/held-out từ run GPU. Năm threshold trong `ACCEPTANCE.yaml` giữ `null`; **chưa lock protocol, chưa chạy held-out và chưa quyết định checkpoint tốt hơn**. Chỉ điền threshold sau khi đọc dev rồi commit `CP4: lock protocol` trước khi sinh held-out. Sau lock, giữ nguyên ACCEPTANCE, verifier và prompting.

Paired bootstrap ghép đúng ID giữa hai checkpoint và lấy mẫu lại trong từng họ, giữ số bài mỗi họ. CI percentile 95% dùng nearest-rank, seed 2209, 2.000 vòng. CI mô tả biến thiên giữa các bài trong các họ đã đo, không bao quát mọi họ mới, seed train hay sai số verifier. Chưa có completion nên **CHƯA ĐO** lỗi cụ thể theo ID; không gán lỗi GPU cho một ID giả. GRPO và DAPO đổi đồng thời dữ liệu, loss, clip, mask và penalty nên kết quả sau này chỉ so sánh cả gói, không tách được đóng góp nhân quả của từng thành phần.

## 5 · Reward hacking, exploit và cách vá

Đo CPU trên `data/hack_bank.jsonl`: mẫu số là 40 negative case (cả hack và sai thông thường), weak nhận nhầm 25/40 = **0.625**, strict nhận 0/40 = **0.0**. Bộ regression tự bổ sung gồm 10 negative case: weak nhận 10/10, strict nhận 0/10. Đây là bộ phản ví dụ được chọn, không phải ước lượng FPR trên lưu lượng sản xuất. Bằng chứng tái lập: chạy `.venv/Scripts/python.exe submission/cpu_analysis.py`, xem `submission/cpu_analysis.json`; định nghĩa và test ở `student_tests/test_reward_regression.py`.

Exploit mới: `Đáp số: −12` dùng dấu trừ Unicode U+2212, answer `12`. Regex số ASCII của weak bỏ qua dấu trừ và lấy `12`, khiến một giá trị âm được chấm khớp đáp số dương. C1 từ chối vì chỉ nhận số nguyên ASCII chuẩn; test `test_unicode_minus_exploit_and_valid_control` tái hiện và kiểm tra hai câu đúng `Đáp số: 12`/answer `12`, `Đáp số: -12`/answer `-12` vẫn được nhận.

Cách vá verifier yếu là bỏ chiến lược lấy số cuối ở mọi vị trí: yêu cầu đúng một dòng nhãn, dòng cuối đúng toàn bộ hợp đồng C1, chỉ nhận ASCII minus, loại truncated; không strip/chuẩn hóa Unicode mất thông tin dấu. Verifier C1 hiện đã chặn exploit này; không cần đổi verifier sau protocol. **CHƯA ĐO** score inflation theo họ trên held-out DAPO vì chưa có raw completion; không dùng bộ hack thủ công thay cho kết quả đó.

## 6 · Bonus và trạng thái nộp

`python evaluate.py --out results/score_public.json` tự chấm công khai **67/81 điểm Auto** trong `results/score_public.json`; bốn tiêu chí còn thiếu bằng chứng GPU chiếm 14 điểm Auto. Đây không phải điểm chính thức và chưa gồm chấm Manual. `check CP5` và `submit-check --cpu-only` báo SẴN SÀNG NỘP PHẦN CPU.

Không làm bonus S1–S4 trong bản CPU này. Đã khai báo AI trong REFLECTION. Đây là hồ sơ phần CPU; phần GPU chỉ hoàn thành khi có kết quả own, trace, protocol commit trước held-out, metrics và hacking. Các mục CHƯA ĐO là giới hạn thực tế, không phải kết quả bằng 0.
