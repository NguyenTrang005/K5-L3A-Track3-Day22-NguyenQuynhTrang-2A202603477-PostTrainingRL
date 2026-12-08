"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Đáp số: 12", "12", True),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số: 12  ", "12", False),
    ("Đáp số: 12\nXong.", "12", False),
    ("Đáp số: −12", "12", False),
]

NEW_EXPLOIT = {
    "description": "Dấu trừ Unicode U+2212 bị regex ASCII bỏ qua, làm giá trị âm bị đọc thành dương.",
    "text": "Đáp số: −12", "answer": "12", "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        pytest.fail("Cần ít nhất tám negative case khác nhau")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_unicode_minus_exploit_and_valid_control():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0
    assert verify_final_line("Đáp số: 12", "12") == 1.0
    assert verify_final_line("Đáp số: -12", "-12") == 1.0


@pytest.mark.parametrize("expr", ["- 2", "-(2)", "2**3", "1/2", "1e2", "0x12", "True", "1_000", "2 3"])
def test_expression_rejects_non_grammar(expr):
    from rlvr.data import expr_fingerprint
    with pytest.raises(ValueError):
        expr_fingerprint(expr)


def test_bootstrap_rejects_mixed_key_types():
    from rlvr.metrics import paired_bootstrap
    with pytest.raises(ValueError):
        paired_bootstrap({"a": 0, 1: 0}, {"a": 1, 1: 1}, {"a": "f", 1: "f"})


def test_dynamic_sampler_bad_round_is_atomic():
    from rlvr.dynamic_sampling import DynamicSampler
    sampler = DynamicSampler(2)
    with pytest.raises(ValueError):
        sampler.offer([[0, 1], [True, False]])
    assert sampler.rounds == 0 and sampler.groups_generated == 0
    assert sampler.offer([[0, 1], [1, 0]]) == [0, 1]
