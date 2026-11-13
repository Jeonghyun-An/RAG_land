"""스캔 페이지 방향 판단 테스트 — 4방향을 다 읽던 것을 신뢰도로 일찍 멈추게 한 변경(2026-11-13).

실제 EasyOCR 없이, 이미지 한쪽 귀퉁이에 표시 점을 찍어 두고 가짜 readtext 가 그 점의 위치로
'몇 도 돌려 읽혔는지' 알아내 방향별로 정해 둔 결과를 돌려준다(회전이 실제로 적용되는지도 같이 확인).
"""
import numpy as np
import pytest

from app.services import easyocr_runtime
from app.services import file_parser as fp


def _page():
    img = np.zeros((4, 6, 3), dtype=np.uint8)       # 세로 4, 가로 6
    img[0, 0] = 255                                  # 왼쪽 위 표시 점
    return img


def _angle_of(img):
    """시계 방향으로 몇 도 돌린 이미지인지(표시 점 위치로) 알아낸다."""
    h, w = img.shape[:2]
    y, x = np.unravel_index(int(np.argmax(img[:, :, 0])), (h, w))
    return {(0, 0): 0, (0, w - 1): 90, (h - 1, w - 1): 180, (h - 1, 0): 270}[(int(y), int(x))]


def _box(text, conf, row=0, w=10, h=1):
    """가로로 넓은 글상자(가로로 놓인 글줄)."""
    return ([[0, row], [w, row], [w, row + h], [0, row + h]], text, conf)


def _tall(text, conf, row=0):
    """세로로 긴 글상자 — 옆으로 누운 글줄을 그대로 읽은 것."""
    return _box(text, conf, row=row, w=1, h=10)


@pytest.fixture
def fake_reads(monkeypatch):
    """방향별 결과를 정해 두면 readtext 가 그 결과를 돌려주고, 읽은 방향을 차례로 기록한다."""
    state = {"by_angle": {}, "read": []}

    def readtext(img, langs, gpu, **kw):
        angle = _angle_of(img)
        state["read"].append(angle)
        return state["by_angle"].get(angle, [])

    monkeypatch.setattr(easyocr_runtime, "readtext", readtext)
    for name in ("OCR_ORIENT_CONF", "OCR_ORIENT_MIN_CHARS", "OCR_ORIENT_MAX_TALL", "OCR_ORIENT_MAX_JUNK",
                 "OCR_EASYOCR_GPU"):
        monkeypatch.delenv(name, raising=False)
    return state


def _ocr(*imgs):
    return fp._ocr_with_easyocr(iter(list(enumerate(imgs, start=1))), True, "ko,en")


GOOD = "Dear Mr Bak, I wish to bring to your attention that the VACOSS seal at KOC1"   # 40자 넘음
GARBLED = "uoi1uə11e ɹnoʎ o1 bu!ɹq o1 ɥs!M I 'ʞɐB ɹW ɹɐǝp 1ɐ1ɥ ssoɔɐʌ ǝɥ1 1ɐ ɐǝs"


def test_upright_page_is_read_once(fake_reads):
    fake_reads["by_angle"] = {0: [_box(GOOD, 0.73)], 180: [_box(GARBLED, 0.15)]}
    assert _ocr(_page()) == [(1, GOOD)]
    assert fake_reads["read"] == [0]


def test_sideways_table_stops_at_90_degrees(fake_reads):
    fake_reads["by_angle"] = {0: [_box("l1 I", 0.26)], 90: [_box(GOOD, 0.79)], 270: [_box(GARBLED, 0.24)]}
    assert _ocr(_page()) == [(1, GOOD)]
    assert fake_reads["read"] == [0, 90]


def test_upside_down_page_is_found_last(fake_reads):
    fake_reads["by_angle"] = {0: [_box(GARBLED, 0.15)], 180: [_box(GOOD, 0.70)]}
    assert _ocr(_page()) == [(1, GOOD)]
    assert fake_reads["read"] == [0, 90, 270, 180]


def test_garbled_reading_with_one_more_char_does_not_win(fake_reads):
    # 실측 836번 5쪽은 바른 방향 205자, 틀린 방향 204자로 1자 차이였다(예전 '긴 쪽' 규칙이 겨우 맞힘).
    # 깨진 쪽이 1자 더 많으면 예전 규칙은 깨진 쪽을 고른다 — 한글 쪽에서는 실제로 13쪽 중 11쪽이 그랬다.
    # 여기서는 바른 방향도 기준(0.5)을 못 넘어 4방향을 다 읽은 뒤 고르는 경우
    right = "x" * 204
    fake_reads["by_angle"] = {90: [_box(right, 0.45)], 270: [_box("y" * 205, 0.23)]}
    assert _ocr(_page()) == [(1, right)]
    assert fake_reads["read"] == [0, 90, 270, 180]


def test_short_page_keeps_confident_words_over_noise(fake_reads):
    # '감사합니다' 한 줄짜리 장표: 40자가 안 돼 4방향을 다 읽지만, 1~2자짜리 잡음이 이기면 안 된다
    fake_reads["by_angle"] = {0: [_box("감사합니다", 0.90)], 90: [_box("I", 0.99)], 180: [_box("l1", 0.60)]}
    assert _ocr(_page()) == [(1, "감사합니다")]
    assert fake_reads["read"] == [0, 90, 270, 180]


def test_confidence_is_weighted_by_length(fake_reads):
    # 짧고 확실한 조각 하나가 긴 깨진 줄의 낮은 신뢰도를 덮지 않는다: (2×0.99 + 70×0.2) / 72 ≈ 0.22
    fake_reads["by_angle"] = {0: [_box("OK", 0.99, 0), _box("z" * 70, 0.2, 1)], 90: [_box(GOOD, 0.8)]}
    assert _ocr(_page()) == [(1, GOOD)]
    assert fake_reads["read"] == [0, 90]


def test_threshold_above_one_reads_all_four_like_before(fake_reads, monkeypatch):
    monkeypatch.setenv("OCR_ORIENT_CONF", "2")
    fake_reads["by_angle"] = {0: [_box(GOOD, 0.73)], 180: [_box(GARBLED, 0.15)]}
    assert _ocr(_page()) == [(1, GOOD)]
    assert fake_reads["read"] == [0, 90, 270, 180]


@pytest.mark.parametrize("name, value, first", [
    ("OCR_ORIENT_CONF", "abc", _box("w" * 75, 0.45)),        # 신뢰도만 기준 미달
    ("OCR_ORIENT_CONF", "", _box("w" * 75, 0.45)),
    ("OCR_ORIENT_MIN_CHARS", "x", _box("w" * 39, 0.9)),      # 글자 수만 기준 미달
    ("OCR_ORIENT_MIN_CHARS", "40.5", _box("w" * 39, 0.9)),
    ("OCR_ORIENT_MAX_TALL", "?", _box("w", 0.9, w=1, h=30)),  # 세로 상자만 기준 초과(GOOD 상자 넓이 10 대 30)
    ("OCR_ORIENT_MAX_JUNK", "?", _box("z", 0.1, w=30, h=1)),  # 깨진 상자만 기준 초과
])
def test_bad_settings_fall_back_to_defaults(fake_reads, monkeypatch, name, value, first):
    monkeypatch.setenv(name, value)
    # 기본값이면 0° 는 넘어가야 한다 — 잘못된 값을 0 등으로 읽으면 0° 에서 멈추거나 검사가 꺼진다
    zero = [first] if name in ("OCR_ORIENT_CONF", "OCR_ORIENT_MIN_CHARS") else [_box(GOOD, 0.9), first]
    fake_reads["by_angle"] = {0: zero, 90: [_box(GOOD + " " + GOOD, 0.95)]}
    assert _ocr(_page())[0][1].startswith(GOOD + " " + GOOD)
    assert fake_reads["read"] == [0, 90]


@pytest.mark.parametrize("n, stops", [(39, False), (40, True)])
def test_min_chars_boundary(fake_reads, n, stops):
    fake_reads["by_angle"] = {0: [_box("w" * n, 0.9)]}
    _ocr(_page())
    assert (fake_reads["read"] == [0]) is stops


def test_each_page_decides_its_own_direction(fake_reads):
    fake_reads["by_angle"] = {0: [_box(GOOD, 0.73)]}
    upright = _page()
    sideways = np.array(np.rot90(_page(), k=1))         # 반시계 90° 로 누운 페이지 → 시계 90° 로 돌려 읽어야 함
    out = fp._ocr_with_easyocr(iter([(1, upright), (2, sideways)]), False, "ko,en")
    assert out == f"{GOOD}\n\n{GOOD}"
    assert fake_reads["read"] == [0, 270, 0]               # 2쪽: 0°(=원본 기준 270°) 실패 → 90° 돌리니 바로 섬


def test_blank_page_is_skipped(fake_reads):
    assert _ocr(_page()) == []
    assert fake_reads["read"] == [0, 90, 270, 180]


# 옆으로 누운 표에 바로 선 머리글이 붙은 쪽(실측 550번 208쪽: 0° 신뢰도 0.57, 78자인데 표가 아니라
# 꼬리글 + 깨진 글이었다). 0° 에서 머리글은 넓은 상자, 누운 표는 세로로 긴 상자로 잡힌다.
HEADER = "CONFIDENTIAL Page: 3 of 3 KOC1/2008/006"
MIXED_AT_0 = [_box(HEADER, 0.95), _tall("8 틈 농", 0.27, row=2), _tall("g 틀 끼", 0.27, row=3),
              _tall("' 영 돌 %", 0.27, row=4)]


def test_upright_header_on_sideways_table_does_not_stop_at_0(fake_reads):
    table = "2010-01-21 Uw camera relocation, Cam Access, Server AM Inspector Page 4 of 4"
    fake_reads["by_angle"] = {0: MIXED_AT_0,
                              90: [_box(table, 0.87, w=100, h=20), _tall("LAITNEDIFNOC", 0.3, row=30)]}
    q = fp._ocr_read_quality(MIXED_AT_0)
    assert q.conf >= 0.5 and len(q.text) >= 40 and q.tall > 0.2    # 신뢰도·글자 수만으로는 멈출 뻔한 경우
    assert _ocr(_page()) == [(1, f"{table} LAITNEDIFNOC")]
    assert fake_reads["read"] == [0, 90]


def test_without_the_box_shape_check_the_table_would_be_lost(fake_reads, monkeypatch):
    monkeypatch.setenv("OCR_ORIENT_MAX_TALL", "1")                  # 상자 모양 검사를 끄면
    fake_reads["by_angle"] = {0: MIXED_AT_0, 90: [_box(GOOD, 0.87, w=100, h=20)]}
    assert _ocr(_page())[0][1].startswith(HEADER)                   # 머리글 + 깨진 글에서 멈춘다
    assert fake_reads["read"] == [0]


def test_table_that_needs_270_degrees_is_still_found(fake_reads):
    fake_reads["by_angle"] = {0: MIXED_AT_0,
                              90: [_box(GARBLED, 0.25, w=100, h=20), _tall("hdr", 0.3, row=30)],   # 표가 거꾸로
                              270: [_box(GOOD, 0.82, w=100, h=20), _tall("hdr", 0.3, row=30)]}
    assert _ocr(_page())[0][1].startswith(GOOD)
    assert fake_reads["read"] == [0, 90, 270]


# 옆으로 누운 표의 칸 길이가 같으면(날짜·봉인 번호 열) EasyOCR 가 여러 줄을 넓은 상자 하나로 묶는다.
# 그러면 세로 상자 검사에 걸리지 않고, 영문 머리글이 길면 0° 신뢰도가 기준을 넘는다(2차 검토가 실제
# EasyOCR 로 재현: 0° 신뢰도 0.56, 세로 상자 0.01, 신뢰도 0.2 미만 상자 넓이 0.67~0.83).
HEADER_LINES = [_box("VACOSS SEAL VERIFICATION LOG - Unit 3 spent fuel pool", 0.95, row=0, w=100, h=5),
                _box("Remarks: All seals listed below were verified in situ", 0.92, row=1, w=100, h=5)]
MERGED_AT_0 = HEADER_LINES + [_box("퇴심피퇴료표퇴증피퇴금", 0.0, row=2, w=200, h=20),
                              _box("회비비비밥밥퇴표피", 0.0, row=3, w=200, h=20)]
TABLE = "No Date Time Seal ID Result " + " ".join(       # 실측처럼 표 쪽 글이 머리글보다 훨씬 많다
    f"{i} 2024-02-02 09:{10 + i} VS-10401{30 + i} OK" for i in range(1, 8))


def test_merged_junk_boxes_of_a_sideways_table_do_not_stop_at_0(fake_reads):
    fake_reads["by_angle"] = {0: MERGED_AT_0, 90: [_box(TABLE, 0.85, w=100, h=20)]}
    q = fp._ocr_read_quality(MERGED_AT_0)
    assert q.conf >= 0.5 and len(q.text) >= 40 and q.tall <= 0.2 and q.junk > 0.3   # 앞의 세 검사는 통과
    assert _ocr(_page()) == [(1, TABLE)]
    assert fake_reads["read"] == [0, 90]


def test_without_the_junk_check_the_table_would_be_lost(fake_reads, monkeypatch):
    monkeypatch.setenv("OCR_ORIENT_MAX_JUNK", "1")                  # 깨진 상자 검사를 끄면
    fake_reads["by_angle"] = {0: MERGED_AT_0, 90: [_box(TABLE, 0.85, w=100, h=20)]}
    assert _ocr(_page())[0][1].startswith("VACOSS SEAL")            # 머리글 + 깨진 글에서 멈춘다
    assert fake_reads["read"] == [0]


@pytest.mark.parametrize("extra, stops", [
    (_box("x", 0.8, row=9, w=10, h=22), True),       # 세로 상자 0.18 — 실측 550번 198쪽 바른 방향(멈춰야 함)
    (_box("x", 0.8, row=9, w=10, h=39), False),      # 세로 상자 0.28 — 실측 550번 203쪽을 0° 로 읽은 것
    (_box("zz", 0.1, row=9, w=26, h=10), True),      # 깨진 상자 0.21 — 바르게 읽은 쪽 최댓값(548번 1쪽 0.204) 바로 위
    (_box("zz", 0.1, row=9, w=82, h=10), False),     # 깨진 상자 0.45 — 틀린 방향 중 다른 검사를 다 넘은 것의 최솟값(합성 C1)
])
def test_default_thresholds_sit_between_measured_right_and_wrong_readings(fake_reads, extra, stops):
    fake_reads["by_angle"] = {0: [_box(GOOD, 0.8, w=100, h=10), extra]}
    _ocr(_page())
    assert (fake_reads["read"] == [0]) is stops


def test_a_later_angle_that_passes_does_not_replace_a_better_earlier_reading(fake_reads):
    # 바른 방향(0°)이 옆으로 누운 머리글 때문에 세로 상자 검사에 걸려 넘어갔고, 뒤에 읽은 틀린 방향이
    # 검사를 통과했다 → 멈추기는 하되 고르는 것은 '믿을 만한 글자 수'가 큰 0° 다
    right = [_box(GOOD + " " + GOOD, 0.85, w=100, h=10), _box("LAITNEDIFNOC", 0.4, row=20, w=20, h=300)]
    fake_reads["by_angle"] = {0: right, 270: [_box("y" * 50, 0.6)]}
    assert fp._ocr_read_quality(right).tall > 0.2
    assert _ocr(_page())[0][1].startswith(GOOD)
    assert fake_reads["read"] == [0, 90, 270]


def test_read_quality_numbers():
    q = fp._ocr_read_quality([_box("bb", 0.5, 1), _box("aaaa", 1.0, 0)])
    assert q.text == "aaaa bb"                               # 위에서 아래로
    assert q.conf == pytest.approx((4 * 1.0 + 2 * 0.5) / 6)
    assert q.score == pytest.approx(5.0)
    assert q.tall == 0.0 and q.junk == 0.0
    q = fp._ocr_read_quality([_box("wide", 0.9, w=30, h=1), _tall("t", 0.1)])      # 넓이 30 대 10
    assert q.tall == pytest.approx(10 / 40)
    assert q.junk == pytest.approx(10 / 40)                  # 신뢰도 0.2 미만은 깨진 상자
    assert fp._ocr_read_quality([]) == ("", 0.0, 0.0, 0.0, 0.0)
