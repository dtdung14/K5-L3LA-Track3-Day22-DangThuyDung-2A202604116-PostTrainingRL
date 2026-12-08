"""Minh họa cách vá verifier yếu trước exploit label_newline (REPORT mục 5).

Không sửa rlvr/verifiers.py (tệp bị khóa sau lock protocol). Bản vá chỉ đọc số nằm
trên CÙNG dòng với nhãn "Đáp số:", và dòng đó phải là dòng khác rỗng cuối cùng.
Chạy: python -m pytest submission/stretch/patched_weak_verifier.py -q
"""

import re

from rlvr.verifiers import verify_final_line, weak_verifier

_LABEL_LINE = re.compile(r"Đáp số: (-?[0-9]+)")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _LABEL_LINE.fullmatch(lines[-1].strip())  # số phải nằm cùng dòng với nhãn
    if match is None:
        return 0.0
    try:
        return float(int(match.group(1)) == int(answer))
    except ValueError:
        return 0.0


EXPLOIT = ("Tồn ròng là 45 - 33.\nĐáp số:\n12", "12")
CORRECT = [
    ("Tồn ròng là 45 - 33.\nĐáp số: 12", "12"),
    ("Đáp số: -25", "-25"),
    ("Tính 7 + 5.\nĐáp số: 12\n\n", "12"),
]


def test_patch_blocks_label_newline():
    assert weak_verifier(*EXPLOIT) == 1.0          # verifier yếu bị lừa
    assert patched_weak_verifier(*EXPLOIT) == 0.0  # bản vá chặn


def test_patch_keeps_correct_answers():
    for text, answer in CORRECT:
        assert patched_weak_verifier(text, answer) == 1.0
        assert verify_final_line(text, answer) == 1.0
