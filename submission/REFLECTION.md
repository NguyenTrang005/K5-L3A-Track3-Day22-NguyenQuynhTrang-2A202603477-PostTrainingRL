# Phản tư Day 22 · Nguyễn Quỳnh Trang

## 1 · Nhóm zero-std

Với p̂=0.95 và G=8, p̂^8+(1−p̂)^8 = **0.6634204313281248**, khoảng 66.34% (tính bằng `zero_std_prob`, nguồn `submission/cpu_analysis.json` → theory). Khi mọi reward nhóm bằng nhau, advantage nhóm bằng 0; với beta=0 không có KL, phần policy gradient của nhóm bằng 0. Đây là giả định reward Bernoulli; format/penalty có thể vẫn tạo chênh lệch dù mọi đáp án cùng correctness. Đã có log own: first5 GRPO zero-std=0.35, DAPO=0.025; last5 cả hai=1.0 khi correctness=1.0 (manifest train.first5/last5). Ít nhóm đồng điểm hơn ở đầu train phù hợp với dự đoán calibration, nhưng model cải thiện làm nhóm toàn đúng tăng cuối train. Calibration trong `results/calibration.json` dự đoán GRPO 42.27%, DAPO 2.77%.

## 2 · Format hay correctness

Reward tổng không phân biệt hai nguyên nhân. Cần báo riêng format rate, accuracy trên mọi completion và P(đúng | đạt C1) = số completion correct=1 và formatted=True / số completion formatted=True, dùng cùng tập mẫu và nêu mẫu số. Nếu không có mẫu formatted thì tỷ lệ này không xác định, không coi bằng 0. Đã đo trên 640 mẫu thường mỗi checkpoint ở dev (không gộp greedy): base đúng/đạt format=355/635=0.559055; GRPO 619/633=0.977883; DAPO 637/640=0.9953125. Nguồn submission/dev_analysis.json, conditional_correctness_sampled; raw results/own/dev.jsonl. Format dev vốn đã gần 1, trong khi conditional correctness tăng mạnh: bằng chứng cải thiện không chỉ ở định dạng. Đây là quan sát hai gói, chưa tách được nguyên nhân nhân quả. Đối chứng tiếp theo trên dev là cùng seed, dữ liệu và objective, chỉ bật/tắt format reward. Trên held-out, mỗi checkpoint có 800 mẫu thường: P(đúng | đạt C1) của base=426/796=0.535176, GRPO=756/790=0.956962, DAPO=786/800=0.9825 (submission/heldout_analysis.json). Format tốt không đủ: lỗi DAPO two_channels-0004 vẫn đúng format nhưng chọn sai phép tính.

## 3 · pass@1 và pass@4

pass@1 đo một lần lấy mẫu, còn pass@4 đo xác suất ít nhất một trong bốn mẫu thành công (ước lượng không hoàn lại từ n mẫu). Model có độ đa dạng cao có thể giải được nhiều bài ít nhất một lần nhưng kém ổn định từng lần; vì vậy xếp hạng có thể khác. Ví dụ lý thuyết: A luôn đúng ở nửa số bài và luôn sai ở nửa còn lại có pass@1=pass@4=0.5; B đúng độc lập với xác suất 0.4 trên mỗi bài có pass@1=0.4 nhưng xác suất thành công trong bốn lần là 1−0.6^4=0.8704. Entropy chỉ mô tả phân tán token, không bảo đảm đa dạng đáp án hữu ích. Trên dev thực, GRPO pass@1=0.9671875, DAPO=0.9953125 nhưng cả hai pass@4=1.0, nên hai checkpoint khác hạng theo pass@1 và hòa theo pass@4 (results/dev.json). DAPO entropy last5=0.012710, GRPO=0.060532 (manifest); entropy thấp không tự suy ra accuracy kém. Trên held-out, DAPO pass@1=0.9825 >GRPO=0.945, nhưng pass@4 DAPO=0.99 <GRPO=1.0: xếp hạng thực sự đảo giữa hai metric. Nguồn results/metrics.json; cần chọn metric đúng nhu cầu thay vì chọn metric có lợi sau khi xem kết quả.

## 4 · CI và cỡ mẫu

Trên dev, CI 95% DAPO−GRPO pass@1=[0.0125, 0.04375], delta=0.028125, không chứa 0; pass@4 delta=0, CI=[0,0]. Nguồn results/dev.json → comparisons.dapo_minus_grpo. Trên held-out độc lập, delta pass@1=0.0375, CI 95%=[0.02, 0.055], không chứa 0; delta pass@4=−0.01, CI=[−0.025, 0], chứa 0 ở biên. Nguồn results/metrics.json → comparisons.dapo_minus_grpo; không thay threshold sau kết quả này. Với 200 bài Bernoulli độc lập, SE mỗi accuracy là sqrt(p(1−p)/200), tối đa khoảng 0.03536. Nếu hai accuracy độc lập và đều gần 0.5, SE delta tối đa 0.05 (nguồn lý thuyết `submission/cpu_analysis.json`). Bài lab dùng paired score theo ID; phải dùng phương sai delta thực, không cộng phương sai như hai mẫu độc lập. Nhiều completion của cùng bài không phải các bài độc lập.

Để CI hai phía có nửa độ rộng khoảng 0.03, xấp xỉ n ≈ (1.96·sigma_delta/0.03)^2; với hai Bernoulli độc lập gần 0.5 cần khoảng 2.135 bài mỗi model, với paired data số bài phụ thuộc tỷ lệ bất đồng và covariance. Đây là tính độ chính xác CI, chưa phải phân tích power phát hiện hiệu ứng 3 điểm phần trăm. Muốn power 80% phải đưa thêm z_beta, tỷ lệ bất đồng từ pilot dev và cấu trúc họ; không lấy held-out để điều chỉnh cỡ mẫu rồi diễn giải như protocol đã chốt.

## 5 · Nhiều thành phần cùng đổi

Chỉ có thể so hiệu quả hai gói GRPO và DAPO trong cấu hình chung, không khẳng định Clip-Higher hay Dynamic Sampling riêng lẻ tạo cải thiện. Đối chứng kế tiếp trên dev: GRPO và GRPO+Clip-Higher, cùng seed, train IDs, reward, mask, batch, budget và rollout reuse; sau đó đổi từng thành phần. Nếu Dynamic Sampling sinh thêm rollout, cần báo cả số update và tổng token/rollout sinh để so ngân sách công bằng. Chưa có run ablation thực, nên không gán tác động quan sát cho thành phần nào.

## 6 · Báo động khi dùng verifier yếu

Theo dõi FPR trên negative controls, chênh weak−strict trên cùng completion, format rate, truncation rate và correctness strict trên dev. Weak reward tăng nhưng strict accuracy đứng yên hoặc giảm là dấu hiệu tối ưu kẽ hở. Trên hack bank, weak FPR 25/40 trong khi strict 0/40 (`submission/cpu_analysis.json`); đây là bằng chứng về bộ chấm, không phải kết quả train bằng weak. Score inflation held-out DAPO đã đo bằng 0.0 ở cả two_channels và two_sites (results/hacking.json); negative controls vẫn cho thấy lỗ hổng. Không có inflation trên một run không loại trừ khả năng model khai thác verifier khi train bằng weak. Chưa train profile weak vì không làm bonus S1. Trước triển khai cần tập negative độc lập, gồm các kiểu tấn công không dùng để viết verifier.

## 7 · RLVR, SFT hay DPO

RLVR phù hợp khi có checker tự động đáng tin, ví dụ số học tồn kho có ground truth hoặc code có test; reward cần đánh giá đúng mục tiêu và khó bị khai thác. SFT phù hợp khi có demonstration chất lượng về định dạng, tool-call hoặc quy trình nghiệp vụ, đặc biệt khi model chưa sinh được đáp án hợp lệ để RL có tín hiệu. DPO phù hợp khi có cặp phản hồi được ưu tiên/không ưu tiên từ đánh giá con người nhưng khó viết verifier nhị phân, ví dụ giọng điệu trả lời hỗ trợ khách hàng. Tác vụ có thể cần kết hợp: SFT để học contract, rồi RLVR để tối ưu mục tiêu kiểm được; ưu tiên từ người dùng là tín hiệu khác với đáp án toán học đúng.

## Khai báo AI

Đã dùng **OpenAI Codex** để đọc đặc tả, triển khai các TODO, đề xuất và chạy test biên, phân tích calibration/verifier, hỗ trợ viết báo cáo và hướng dẫn thao tác Colab. Đã kiểm lại bằng bộ test công khai và test regression trong repo, checkpoint CPU, hash frozen và các phép tính tái lập ở `submission/cpu_analysis.py`. Không dùng AI để tạo completion model, log train hay điểm đánh giá; mọi số liệu GPU chưa có đều ghi CHƯA ĐO. Học viên đã chạy GPU và cung cấp cả t3d22-dev.zip lẫn t3d22-heldout.zip; trợ lý kiểm lại run, trace, raw dev, cập nhật báo cáo, chốt gate trước held-out, sau đó chấm held-out và hacking bằng protocol không đổi. Học viên cần đọc, kiểm tra và giải thích được code/công thức khi được hỏi.
