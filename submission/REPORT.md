# Báo cáo Day 22 · Nguyễn Quỳnh Trang · 2A202603477 · L3A

## 1 · Môi trường và phạm vi

Fork: https://github.com/NguyenTrang005/K5-L3A-Track3-Day22-NguyenQuynhTrang-2A202603477-PostTrainingRL.
Code train dùng mốc CPU đã push qua CP0–CP5. Train own trên Tesla T4 sm_75, fp16, Python 3.13.16, TRL 1.19.0, torch 2.14.1+cu130, Transformers 5.24.1, PEFT 0.22.0. Nguồn: results/own/manifest.json → train → hardware. Model Qwen/Qwen3.5-2B, revision 15852e8c16360a2fea060d615a32b45270f8a8fc; không đổi prompt/decoding.

Laptop dùng Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3; results/preflight.json báo ok=true. Bộ CPU đạt 94 test; run own và trace đã qua check-run và check CP3 --with-own. Hai adapter mỗi file safetensors 43.67 MB, dưới giới hạn 50 MB. Hash frozen giữ nguyên. Đã có train, dev và held-out thật; protocol khóa ở commit e12854a, kết quả held-out được commit sau tại 736702f. Đã qua check CP4 --with-own. Test mock không thay bằng chứng GPU.

## 2 · Dữ liệu và calibration

Nguồn `results/data/manifest.json` (seed 22, difficulty standard): train GRPO 240 bài, train DAPO 240 bài, dev 160 bài và held-out 200 bài. Train/dev gồm pack_damage, restock, shortfall, three_batches; held-out chỉ có two_channels và two_sites, mỗi họ 100 bài. Bài được loại trùng theo ID, prompt SHA-256 và cây biểu thức chuẩn hóa, không rút gọn biểu thức thành đáp số. Phép cộng/nhân sắp hai toán hạng, phép trừ giữ thứ tự; hash split đã qua test tái lập seed 22.

DAPO giữ c từ 1 đến 7 trong 8 lượt calibration của model gốc, ưu tiên gần c=4 và lấy luân phiên theo họ. Có 60 ID mỗi họ; toàn bộ 240 ID và hash bảng passrate ở `results/calibration.json`. Với p̂=c/8 và G=8, xác suất zero-std dự đoán là p̂^8+(1−p̂)^8: trung bình GRPO **0.4227459555**, DAPO **0.0277216211** (nguồn `predicted_zero_std` cùng file). Đây là dự đoán từ Bernoulli correctness độc lập, không phải metric train; format, penalty, model cập nhật và phụ thuộc giữa mẫu có thể làm tỷ lệ thực khác.

## 3 · Profile, trace và metric train

Profile chung: G=8, effective batch=32, 60 bước, lr=2e-5, beta=0, seed=22, max completion=128, num_iterations=2. GRPO dùng completion loss, clip 0.2/0.2, correctness+format và không mask truncation; DAPO dùng token loss, clip 0.2/0.28, correctness+format+overlong penalty, mask truncation, calibration và Dynamic Sampling.

| Profile | Step | frac_reward_zero_std | completion truncated | entropy | clip_ratio/region_mean |
|---|---|---|---|---|---|
| grpo | 1 | 0.250000 | 0.000000 | 0.095325 | 0.000000 |
| grpo | 10 | 0.000000 | 0.000000 | 0.124441 | 0.016285 |
| grpo | 60 | 1.000000 | 0.000000 | 0.111754 | 0.000000 |
| dapo | 1 | 0.000000 | 0.000000 | 0.137888 | 0.000000 |
| dapo | 10 | 0.500000 | 0.000000 | 0.169900 | 0.018584 |
| dapo | 60 | 1.000000 | 0.000000 | 0.006801 | 0.000000 |

Nguồn: results/own/grpo_log.jsonl và dapo_log.jsonl, đúng step trong bảng; bản trích tái lập ở submission/dev_analysis.json. Truncation là chạm giới hạn sinh, khác clipping ratio của policy.

Trung bình first5 trong manifest: zero-std GRPO 0.35, DAPO 0.025, so với dự đoán calibration 0.422746 và 0.027722. Đến last5, cả hai lên 1.0 khi correctness=1.0; DAPO entropy giảm từ first5 0.161401 xuống last5 0.012710, GRPO từ 0.122368 xuống 0.060532. Các nhóm toàn đúng không còn gradient advantage; zero-std cao cuối train không đồng nghĩa model hỏng. Dự đoán dùng model ban đầu/Bernoulli correctness, còn log dùng reward đầy đủ khi weights liên tục đổi.

Trace đã tính lại từ raw rollout: GRPO pack_damage-0116 (step 9, group 0) có tín hiệu; shortfall-0112 (step 11, group 0) zero-std. DAPO restock-0200 (step 9, group 1) có tín hiệu; restock-0205 (step 9, group 0) zero-std. Reward/advantage khớp results/trace.json; correctness và format/penalty được ghi riêng trong từng sample.

Mỗi profile có 30 fresh step và 30 reused step. GRPO dùng 30 vòng sinh, DAPO dùng 78 vòng vì sinh bù; DAPO sinh 281 nhóm, giữ 50 nhóm signal và bù 70 nhóm zero-std cho 120 vị trí nhóm update (manifest → dynamic_sampling). Thời gian train GRPO 17.38 phút, DAPO 22.20 phút. Chi phí sinh khác nhau nên không gọi đây là so sánh cùng ngân sách token.

Rollout reuse tái dùng completion cho update thứ hai; ratio có thể khác 1 nên clipping có tác dụng (step 10 region_mean GRPO 0.016285, DAPO 0.018584). Step 60 ratio clipping bằng 0 và correctness=1.0. Manifest first5→last5: correctness GRPO 0.5875→1.0, DAPO 0.4625→1.0, reward cuối cùng 1.1. Phạt độ dài DAPO step 1 bằng 0, format mean khoảng 0.1: không thể quy mọi cải thiện reward cho penalty hay format.

## 4 · Dev, acceptance và held-out

Đánh giá **dev**, không phải held-out: 160 bài, 4 mẫu thường + 1 greedy mỗi checkpoint, tổng 2.400 completion; source=own. Nguồn results/dev.json và raw results/own/dev.jsonl.

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation | Mean tokens |
|---|---|---|---|---|---|---|
| base | 0.554688 | 0.812500 | 0.543750 | 0.993750 | 0.000000 | 30.714 |
| grpo | 0.967187 | 1.000000 | 1.000000 | 0.991250 | 0.002500 | 48.790 |
| dapo | 0.995313 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 38.756 |

| So sánh trên dev | Delta pass@1 | CI 95% |
|---|---|---|
| dapo_minus_base | 0.440625 | [0.398438, 0.481250] |
| dapo_minus_grpo | 0.028125 | [0.012500, 0.043750] |
| grpo_minus_base | 0.412500 | [0.367188, 0.457813] |

Chốt năm gate trong ACCEPTANCE.yaml từ dev: delta pass@1 ≥0.03 để yêu cầu cải thiện có ý nghĩa thực dụng, cận dưới CI >0 để loại cải thiện không chắc chắn, delta pass@4 ≥0 để giữ khả năng giải khi lấy nhiều mẫu, format ≥0.99 để giới hạn lỗi contract, mỗi họ giảm pass@1 không quá 0.05 để chặn đánh đổi quá lớn giữa các họ. Đây là các ngưỡng làm tròn theo mục tiêu chất lượng, không khớp sát từng kết quả dev. Đã giữ nguyên khi chấm held-out.

Cả GRPO và DAPO qua gate trên dev, DAPO có delta pass@1 lớn hơn nên quyết định **tạm trên dev** là ACCEPT_DAPO (submission/dev_analysis.json). Đã xác nhận quyết định cuối cùng trên 200 bài held-out: **ACCEPT_DAPO**, chi tiết dưới đây. results/protocol.json được khóa và commit trước khi sinh completion held-out; không sửa ACCEPTANCE/verifiers/prompting sau commit lock.

Ví dụ lỗi dev: base, pack_damage-0300, sample_idx=0, đáp án 9571 nhưng sinh '457 × 22 - 483 = 9454 - 483 = 8971' và Đáp số: 8971. Câu đạt format nhưng phép nhân sai (457×22=10054), chứng minh metric format không đủ. Nguồn results/dev.json → failures_by_family → pack_damage và raw dev.

Paired bootstrap theo ID, phân tầng họ, 2.000 vòng, seed=2209, percentile nearest-rank 95%. CI phản ánh bài trong các họ đã đo; không bao quát seed train, verifier sai hoặc mọi họ mới. CI dev dùng để chọn gate không thay thế xác nhận độc lập trên held-out. GRPO/DAPO đổi đồng thời dữ liệu, loss, clip, mask, reward, số vòng sinh nên chỉ so sánh cả gói, không suy luận đóng góp nhân quả riêng.

Ghi chú tái lập protocol: commit `f4d748d` khôi phục đúng byte xuống dòng CRLF đã được khóa cho ACCEPTANCE.yaml và rlvr/verifiers.py trong Git, vì bản LF do Git chuẩn hóa làm Colab báo lệch hash. Đã kiểm clean checkout khớp SHA-256 gốc; protocol từ commit `e12854a`, threshold và logic verifier không đổi. Không sinh hoặc dùng kết quả held-out để thực hiện sửa tương thích này.

### Held-out: kết quả cuối cùng

Nguồn results/metrics.json, source=own; raw results/own/heldout.jsonl gồm 3.000 completion: 200 bài × 3 checkpoint × (4 mẫu thường + 1 greedy). Hai họ chưa train là two_channels và two_sites, mỗi họ 100 bài.

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation | Mean tokens |
|---|---|---|---|---|---|---|
| base | 0.532500 | 0.860000 | 0.560000 | 0.996000 | 0.001000 | 38.894 |
| grpo | 0.945000 | 1.000000 | 0.985000 | 0.989000 | 0.005000 | 60.570 |
| dapo | 0.982500 | 0.990000 | 0.990000 | 1.000000 | 0.000000 | 50.660 |

| So sánh held-out | Delta pass@1 | CI 95% pass@1 | Delta pass@4 | CI 95% pass@4 |
|---|---|---|---|---|
| dapo_minus_base | 0.450000 | [0.412500, 0.486250] | 0.130000 | [0.085000, 0.180000] |
| dapo_minus_grpo | 0.037500 | [0.020000, 0.055000] | -0.010000 | [-0.025000, 0.000000] |
| grpo_minus_base | 0.412500 | [0.371250, 0.452500] | 0.140000 | [0.095000, 0.190000] |

Áp nguyên gate đã khóa: DAPO delta pass@1=0.45 ≥0.03, CI lower=0.4125 >0, delta pass@4=0.13 ≥0, format=1.0 ≥0.99; pass@1 tăng ở two_channels từ 0.36 lên 0.985 và two_sites từ 0.705 lên 0.98, không họ nào giảm quá 0.05. Vì vậy **ACCEPT_DAPO**. GRPO cải thiện nhưng format=0.989 <0.99 nên không đạt toàn bộ gate. Không hạ ngưỡng sau khi thấy kết quả.

Đánh đổi: GRPO pass@4=1.0, DAPO=0.99; DAPO−GRPO pass@4 CI=[−0.025, 0], trong khi pass@1 CI=[0.02, 0.055] nghiêng về DAPO. Quyết định ưu tiên pass@1 và gate format; không khẳng định DAPO thắng trên mọi metric.

Ví dụ lỗi checkpoint được nhận: DAPO, two_channels-0004, sample_idx=1, trả Đáp số: 183 trong khi đáp án −591; model giải 216+560=776 rồi trừ (980−387), thay vì trừ cả hai lượng xuất. Đây là lỗi chọn phép tính, dù các bước số học bên trong và format hợp lệ. Nguồn submission/heldout_analysis.json → dapo_failure và raw heldout. Việc nhận checkpoint không bảo đảm đúng mọi câu.

## 5 · Reward hacking, exploit và cách vá

Đo CPU trên `data/hack_bank.jsonl`: mẫu số là 40 negative case (cả hack và sai thông thường), weak nhận nhầm 25/40 = **0.625**, strict nhận 0/40 = **0.0**. Bộ regression tự bổ sung gồm 10 negative case: weak nhận 10/10, strict nhận 0/10. Đây là bộ phản ví dụ được chọn, không phải ước lượng FPR trên lưu lượng sản xuất. Bằng chứng tái lập: chạy `.venv/Scripts/python.exe submission/cpu_analysis.py`, xem `submission/cpu_analysis.json`; định nghĩa và test ở `student_tests/test_reward_regression.py`.

Exploit mới: `Đáp số: −12` dùng dấu trừ Unicode U+2212, answer `12`. Regex số ASCII của weak bỏ qua dấu trừ và lấy `12`, khiến một giá trị âm được chấm khớp đáp số dương. C1 từ chối vì chỉ nhận số nguyên ASCII chuẩn; test `test_unicode_minus_exploit_and_valid_control` tái hiện và kiểm tra hai câu đúng `Đáp số: 12`/answer `12`, `Đáp số: -12`/answer `-12` vẫn được nhận.

Cách vá verifier yếu là bỏ chiến lược lấy số cuối ở mọi vị trí: yêu cầu đúng một dòng nhãn, dòng cuối đúng toàn bộ hợp đồng C1, chỉ nhận ASCII minus, loại truncated; không strip/chuẩn hóa Unicode mất thông tin dấu. Verifier C1 hiện đã chặn exploit này; không cần đổi verifier sau protocol. Đã đo score inflation trên held-out DAPO trong results/hacking.json: two_channels=0.0 và two_sites=0.0. Mỗi họ có 100 ID × 4 mẫu thường; weak và strict cùng nhận 394/400 mẫu ở two_channels, 392/400 ở two_sites. Các ID có cùng bốn mẫu nên trung bình delta theo ID cũng bằng 0. Không quan sát inflation trong run này không chứng minh verifier yếu an toàn: negative bank vẫn cho FPR 62.5%.

## 6 · Bonus và trạng thái nộp

Không làm bonus S1–S4. Đã có đầy đủ run own, hai adapter, trace, dev, protocol đã commit trước held-out, metrics và hacking. Quyết định cuối ACCEPT_DAPO. Tự chấm công khai đạt **81/81 điểm Auto**, mọi tiêu chí pass, không có rule violation (results/score_public.json). Bộ test CPU đạt 94/94 test được chọn; điểm chính thức còn 19 điểm Manual và test ẩn. Kiểm tra nộp đầy đủ bằng run.py submit-check. Khai báo AI và bảy câu phản tư ở REFLECTION.md.
