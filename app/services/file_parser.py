# app/services/file_parser.py
"""
HWP 파일 처리 개선
- parse_any_bytes: HWP → PDF 변환 시 convert_bytes_to_pdf_bytes 우선 사용
- parse_any: HWP 로컬 파일 처리 로직 추가
"""
from __future__ import annotations
from typing import Dict, List, NamedTuple, Tuple, Union, Optional
import os, re
from io import BytesIO
from app.services.ocr_service import _norm_easyocr_langs

from PIL import Image
if not hasattr(Image, "ANTIALIAS"):
    try:
        Image.ANTIALIAS = Image.LANCZOS
    except Exception:
        from PIL import Image as _I
        Image.ANTIALIAS = getattr(_I, "BICUBIC", None)

def _pdf_page_count(path: str) -> int:
    """PDF 페이지 수 안전 획득"""
    try:
        import fitz
        with fitz.open(path) as d:
            return d.page_count
    except Exception:
        return 1

def _make_image_placeholder_chunk(page_no: int) -> tuple[str, dict]:
    text = f"[page {page_no}: image or low-text content]"
    meta = {
        "type": "image_page",
        "section": "",
        "page": page_no,
        "pages": [page_no],
        "token_count": len(text.split()),
        "bboxes": {},
    }
    return (text, meta)

# ========== [핵심 수정] parse_any_bytes - HWP 처리 개선 ==========
def parse_any_bytes(name_hint: str, content: bytes) -> dict:
    """
    bytes에서 파일 형식 감지 후 파싱
    [핵심 수정] HWP 파일 처리 시 bytes 기반 변환 우선 시도
    
    반환 형식:
      {
        "kind": "pdf"|"docx"|"plain",
        "ext": ".pdf"|...,
        "pages": [...],     # PDF면 페이지별 텍스트
        "blocks": [...],    # PDF면 레이아웃 블록
        "items": [{"text":..}, ...],  # DOCX/PLAIN 등
      }
    """
    ext = sniff_ext_from_name(name_hint)

    # PDF는 그대로
    if ext == ".pdf":
        pages = parse_pdf_pages_from_bytes(content)
        blocks = parse_pdf_blocks_from_bytes(content)
        return {"kind": "pdf", "ext": ext, "pages": pages, "blocks": blocks}

    # DOCX 직접 파싱
    if ext == ".docx":
        items = parse_docx_from_bytes(content)
        return {"kind": "docx", "ext": ext, "items": items}

    # ========== [핵심 수정] HWP 처리 개선 ==========
    if ext in (".hwpx", ".hwp"):
        # 1순위: bytes 기반 PDF 변환 (convert_bytes_to_pdf_bytes)
        from app.services.pdf_converter import convert_bytes_to_pdf_bytes
        try:
            print(f"[PARSE] Attempting HWP→PDF conversion via bytes: {name_hint}")
            pdf_bytes = convert_bytes_to_pdf_bytes(content, ext)
            
            if pdf_bytes:
                print(f"[PARSE] HWP→PDF bytes conversion successful: {len(pdf_bytes)} bytes")
                pages = parse_pdf_pages_from_bytes(pdf_bytes)
                blocks = parse_pdf_blocks_from_bytes(pdf_bytes)
                return {"kind": "pdf", "ext": ".pdf", "pages": pages, "blocks": blocks}
            else:
                print(f"[PARSE] ⚠️ HWP bytes conversion returned None, trying stream converter...")
        except Exception as e:
            print(f"[PARSE] ⚠️ HWP bytes conversion failed: {e}")
        
        # 2순위: 외부 컨버터 (convert_stream_to_pdf_bytes)
        from app.services.pdf_converter import convert_stream_to_pdf_bytes, ConvertStreamError
        try:
            print(f"[PARSE] Attempting HWP→PDF via DOC_CONVERTER_URL...")
            pdf_bytes = convert_stream_to_pdf_bytes(content, ext)
            
            if pdf_bytes:
                print(f"[PARSE] HWP→PDF stream conversion successful: {len(pdf_bytes)} bytes")
                pages = parse_pdf_pages_from_bytes(pdf_bytes)
                blocks = parse_pdf_blocks_from_bytes(pdf_bytes)
                return {"kind": "pdf", "ext": ".pdf", "pages": pages, "blocks": blocks}
        except ConvertStreamError as e:
            print(f"[PARSE] HWP stream conversion failed: {e}")
        except Exception as e:
            print(f"[PARSE] HWP conversion error: {e}")
        
        # 3순위: 실패 시 평문 반환 (fallback)
        print(f"[PARSE] All HWP conversion attempts failed, returning as plain text")
        return {"kind": "plain", "ext": ext, "items": parse_plaintext_bytes(content)}

    # 기타 파일 형식
    return {"kind": "plain", "ext": ext, "items": parse_plaintext_bytes(content)}

# ========== [핵심 수정] parse_any - HWP 로컬 파일 처리 ==========
def parse_any(path: str) -> List[Tuple[int, str]]:
    """
    파일 확장자에 따라 적절한 파서 선택
    [핵심 수정] HWP 파일 처리 로직 추가
    """
    ext = (os.path.splitext(path)[1] or "").lower()
    direct_docx = os.getenv("RAG_PARSE_DIRECT_DOCX", "1") == "1"
    direct_xlsx = os.getenv("RAG_PARSE_DIRECT_XLSX", "1") == "1"
    allow_convert = os.getenv("RAG_CONVERT_NONPDF_TO_PDF", "1") == "1"

    # PDF 직접 파싱
    if ext == ".pdf":
        return parse_pdf(path, by_page=True)

    # DOCX 직접 파싱
    if ext in (".docx",) and direct_docx:
        return parse_docx_sections(path)

    # XLSX/CSV 직접 파싱
    if ext in (".xlsx", ".xlsm", ".csv") and direct_xlsx:
        if ext == ".csv":
            import csv
            lines = []
            with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
                rdr = csv.reader(f)
                for row in rdr:
                    lines.append(" | ".join([c.strip() for c in row]))
            return [(1, "\n".join(lines))]
        return parse_xlsx_tables(path)

    # ========== [핵심 수정] HWP 파일 명시적 처리 ==========
    if ext in (".hwp", ".hwpx"):
        if allow_convert:
            print(f"[PARSE] HWP file detected, converting to PDF: {path}")
            from app.services.pdf_converter import convert_to_pdf, ConvertError
            try:
                pdf_path = convert_to_pdf(path)
                print(f"[PARSE] HWP→PDF conversion successful: {pdf_path}")
                return parse_pdf(pdf_path, by_page=True)
            except ConvertError as e:
                raise RuntimeError(f"HWP 변환 실패: {e}")
        else:
            raise RuntimeError(f"HWP 파일 변환이 비활성화되어 있습니다 (RAG_CONVERT_NONPDF_TO_PDF=0): {path}")

    # 기타 파일 형식 → PDF 변환
    if allow_convert:
        from app.services.pdf_converter import convert_to_pdf
        pdf_path = convert_to_pdf(path)
        return parse_pdf(pdf_path, by_page=True)

    raise RuntimeError(f"Unsupported file type: {ext}")

# ========== 나머지 함수들은 기존 코드 유지 ==========

def sniff_ext_from_name(name: str) -> str:
    return (os.path.splitext(name)[1] or "").lower()

def parse_pdf_pages_from_bytes(pdf_bytes: bytes) -> List[str]:
    """bytes에서 페이지별 텍스트 추출 (pdfminer.six 기반)"""
    import pdfminer.high_level
    from pdfminer.layout import LAParams, LTTextContainer
    from io import BytesIO
    
    laparams = LAParams()
    pages: List[str] = []
    for layout in pdfminer.high_level.extract_pages(BytesIO(pdf_bytes), laparams=laparams):
        parts = []
        for elem in layout:
            if isinstance(elem, LTTextContainer):
                parts.append(elem.get_text())
        text = "".join(parts).strip()
        pages.append(text)
    return pages

def parse_pdf_blocks_from_bytes(pdf_bytes: bytes) -> List[Tuple[int, List[Dict]]]:
    """bytes에서 레이아웃 블록 추출"""
    import fitz
    out = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for i, page in enumerate(doc, start=1):
            blocks = []
            for b in page.get_text("blocks"):
                if not b or len(b) < 5:
                    continue
                x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or "").strip()
                if txt:
                    blocks.append({"text": txt, "bbox": [float(x0), float(y0), float(x1), float(y1)]})
            out.append((i, blocks))
    finally:
        doc.close()
    return out

def parse_docx_from_bytes(content: bytes) -> List[Dict]:
    """DOCX bytes → 라인 단위"""
    from docx import Document
    from io import BytesIO
    
    doc = Document(BytesIO(content))
    items = []
    for p in doc.paragraphs:
        line = p.text.strip()
        if line:
            items.append({"text": line})
    return items

def parse_plaintext_bytes(content: bytes) -> List[Dict]:
    """평문 bytes → 라인 단위"""
    try:
        text = content.decode("utf-8", errors="ignore")
    except:
        text = ""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return [{"text": ln} for ln in lines]

# ========== 기존 파싱 함수들 (변경 없음) ==========

def _extract_text_pdfminer(path: str, by_page: bool) -> Union[str, List[Tuple[int, str]]]:
    import pdfminer.high_level
    from pdfminer.layout import LAParams, LTTextContainer

    laparams = LAParams()
    if not by_page:
        return (pdfminer.high_level.extract_text(path, laparams=laparams) or "").strip()

    pages: List[Tuple[int, str]] = []
    for i, layout in enumerate(pdfminer.high_level.extract_pages(path, laparams=laparams), start=1):
        parts = []
        for elem in layout:
            if isinstance(elem, LTTextContainer):
                parts.append(elem.get_text())
        text = "".join(parts).strip()
        if text:
            pages.append((i, text))
    return pages

def _extract_text_pypdf2(path: str, by_page: bool) -> Union[str, List[Tuple[int, str]]]:
    from PyPDF2 import PdfReader
    reader = PdfReader(path)
    if not by_page:
        txt = "\n\n".join([(p.extract_text() or "") for p in reader.pages]).strip()
        return txt
    pages: List[Tuple[int, str]] = []
    for i, p in enumerate(reader.pages, start=1):
        t = (p.extract_text() or "").strip()
        if t:
            pages.append((i, t))
    return pages

def _render_pdf_pages_fitz(path: str, dpi: int):
    import fitz
    import numpy as np

    zoom = max(1.0, dpi / 72.0)
    mat = fitz.Matrix(zoom, zoom)
    doc = fitz.open(path)
    try:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            yield i, img
    finally:
        doc.close()

def _ocr_with_paddle(images_iter, by_page: bool, lang: str) -> Union[str, List[Tuple[int, str]]]:
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang=("korean" if lang in ("kor", "korean", "ko") else lang), show_log=False)
    pages: List[Tuple[int, str]] = []
    for pno, img in images_iter:
        result = ocr.ocr(img, cls=True)
        text = " ".join([line[1][0] for line in (result[0] or []) if line[1] and line[1][0]]).strip()
        if text:
            pages.append((pno, text))
    if by_page:
        return pages
    return "\n\n".join([t for _, t in pages]).strip()

def _ocr_with_tesseract(images_iter, by_page: bool, lang: str) -> Union[str, List[Tuple[int, str]]]:
    import pytesseract
    from PIL import Image
    
    tcmd = os.getenv("OCR_TESSERACT_CMD")
    if tcmd:
        pytesseract.pytesseract.tesseract_cmd = tcmd

    pages: List[Tuple[int, str]] = []
    for pno, img in images_iter:
        pil = Image.fromarray(img)
        text = pytesseract.image_to_string(pil, lang=(lang or "kor+eng")).strip()
        if text:
            pages.append((pno, text))
    if by_page:
        return pages
    return "\n\n".join([t for _, t in pages]).strip()

def _ocr_with_easyocr(images_iter, by_page: bool, lang: str) -> Union[str, List[Tuple[int, str]]]:
    import numpy as np
    from PIL import Image
    from app.services import easyocr_runtime

    langs = _norm_easyocr_langs(lang)
    gpu = os.getenv("OCR_EASYOCR_GPU", "1").strip() == "1"

    width_ths = float(os.getenv("OCR_WIDTH_THS", "0.5"))
    height_ths = float(os.getenv("OCR_HEIGHT_THS", "0.5"))

    # Reader 는 재사용하고, GPU 메모리가 모자라면 CPU 로 다시 읽는다(easyocr_runtime)
    accept_conf = _env_float("OCR_ORIENT_CONF", 0.5)
    accept_chars = _env_int("OCR_ORIENT_MIN_CHARS", 40)
    accept_tall = _env_float("OCR_ORIENT_MAX_TALL", 0.2)
    accept_junk = _env_float("OCR_ORIENT_MAX_JUNK", 0.3)
    pages: List[Tuple[int, str]] = []

    for pno, img in images_iter:
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        best, best_angle, reads = None, 0, 0

        for angle in _ORIENT_ORDER:
            if angle != 0:
                rotated_img = np.array(Image.fromarray(img).rotate(-angle, expand=True))
            else:
                rotated_img = img

            res = easyocr_runtime.readtext(
                rotated_img, langs, gpu,
                detail=1,
                paragraph=False,
                width_ths=width_ths,
                height_ths=height_ths,
            )
            reads += 1
            q = _ocr_read_quality(res)
            if q.text and (best is None or q.score > best.score):
                best, best_angle = q, angle
            if (q.conf >= accept_conf and len(q.text) >= accept_chars
                    and q.tall <= accept_tall and q.junk <= accept_junk):
                break           # 이 방향이 바르게 읽혔다 — 나머지 방향은 읽지 않는다(고르는 것은 위의 best)

        if best is not None:
            pages.append((pno, best.text))
        b = best or _OcrRead("", 0.0, 0.0, 0.0, 0.0)
        print(f"[OCR] p{pno}: {best_angle}° 신뢰도 {b.conf:.2f}, {len(b.text)}자, {reads}번 읽음")

    if by_page:
        return pages
    return "\n\n".join([t for _, t in pages]).strip()


# ---- 페이지 방향 판단 -------------------------------------------------------------------------
# 스캔 페이지는 옆으로 눕힌 표(90°)가 흔해 4방향을 읽어 본다. 예전에는 4방향을 모두 읽고 글자가
# 가장 많은 쪽을 골랐는데, 거꾸로 읽어도 깨진 글자가 비슷한 양으로 나와 위험했다
#   - 영문 836번 5쪽: 바른 방향 205자, 틀린 방향 204자 — 1자 차이로 겨우 맞음
#   - 한글은 거꾸로 읽은 쪽이 더 길어(601번 4쪽 1,628자 대 1,929자) 13쪽 중 11쪽을 뒤집힌 채로 골랐다
# 그리고 CPU 로는 페이지마다 4번 읽어 느렸다.
# 판단 근거(실측 2026-11-13, 운영 이미지 CPU, 영문 스캔 16쪽·한글 13쪽·방향 섞인 쪽 10쪽)
#   1) 신뢰도(글자 수로 가중 평균): 바르게 읽으면 0.43~0.91, 옆·거꾸로 읽으면 대개 0.35 이하
#   2) 글상자 모양: 글줄이 가로로 놓이면 상자가 넓고, 옆으로 누운 글줄은 상자가 세로로 길다.
#      바르게 읽은 쪽은 세로로 긴 상자의 넓이 비율이 0.23 이하인데, 옆으로 누운 표에 바로 선
#      머리글·꼬리글만 붙은 쪽(550번 208쪽 등)을 0° 로 읽으면 신뢰도가 0.48~0.58 로 기준(0.5) 근처이거나
#      넘어도 세로 상자 비율이 0.57~0.90 이다(방향 섞인 쪽 전체로는 0.28~0.90) — 신뢰도만 보면 머리글만
#      남기고 표를 잃는다.
#   3) 깨진 상자 넓이: 옆으로 누운 표의 칸 글자 길이가 같으면(날짜·봉인 번호 열) EasyOCR 가 여러 줄을
#      넓은 상자 하나로 묶어 2) 에 걸리지 않는다. 영문 머리글이 길면 0° 신뢰도가 0.50~0.62 로 기준을
#      넘어 표를 잃었다(2차 검토가 만든 점검 기록표 쪽, 실제 코드로 재현). 그 넓은 상자들은 신뢰도가
#      0 에 가까워 신뢰도 0.2 미만 상자의 넓이 비율이 0.67~0.83 이고, 바르게 읽혀 1)·2) 를 넘는
#      쪽(71쪽)은 0.21 이하(최댓값 548번 1쪽 0.204)였다. 큰 도장·서명이 있는 쪽은 바르게 읽혀도 이 비율이
#      0.3 을 넘어 4방향을 다 읽을 수 있다(고르는 결과는 같고 시간만 더 든다).
# → 0°, 90°, 270°, 180° 순서로 읽다가 신뢰도 OCR_ORIENT_CONF(0.5) 이상, OCR_ORIENT_MIN_CHARS(40)자
#   이상, 세로 상자 넓이 비율 OCR_ORIENT_MAX_TALL(0.2) 이하, 깨진 상자 넓이 비율 OCR_ORIENT_MAX_JUNK(0.3)
#   이하인 방향이 나오면 멈춘다. 고르는 것은 멈추든 아니든 읽은 방향 중 '믿을 만한 글자 수'(글자 수 ×
#   신뢰도)가 가장 큰 쪽이다 — 검사를 통과한 틀린 방향이 앞서 읽은 바른 방향을 덮지 않게(통과한 방향을
#   그대로 쓰면 3) 검사 전 시험에서 틀린 선택이 18 → 28 로 늘었다).
#   모의시험(실제 68쪽(그중 5쪽은 실제 쪽에 다른 쪽 머리글을 붙인 것) + 합성 21쪽을 각각 4방향으로 돌린
#   356 경우): 틀린 선택 8(예전 규칙 76). 남은 8건은 예전 규칙도 틀리는 합성 3쪽(숫자만 있는 표를
#   거꾸로·270° 로 둔 2쪽, 성긴 양식에 머리글을 붙인 1쪽). 실제 68쪽 읽은 횟수 272 → 103.
#   OCR_ORIENT_CONF 를 1 보다 크게 주면 예전처럼 항상 4방향을 모두 읽는다(고르는 방법은 위의 점수 기준).
_ORIENT_ORDER = (0, 90, 270, 180)      # 옆으로 누운 표가 90° 로 많아 그다음에 본다
_JUNK_CONF = 0.2                       # 이 신뢰도 미만인 글상자는 깨진 글로 본다


class _OcrRead(NamedTuple):
    text: str
    conf: float     # 글자 수로 가중한 평균 신뢰도
    score: float    # 글자 수 × 신뢰도 합('믿을 만한 글자 수')
    tall: float     # 세로로 긴 글상자(높이 > 너비)가 차지하는 넓이 비율
    junk: float     # 신뢰도 _JUNK_CONF 미만 글상자가 차지하는 넓이 비율


def _ocr_read_quality(res) -> _OcrRead:
    """EasyOCR detail=1 결과 [(상자 네 점, 글, 신뢰도), ...] 를 한 방향 읽기의 품질로 요약한다."""
    pieces = []
    for item in sorted(res or [], key=lambda x: (x[0][0][1], x[0][0][0])):
        if len(item) >= 2 and item[1]:
            try:
                conf = float(item[2]) if len(item) >= 3 else 0.0
            except (TypeError, ValueError):
                conf = 0.0
            try:
                xs = [float(p[0]) for p in item[0]]
                ys = [float(p[1]) for p in item[0]]
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            except (TypeError, ValueError, IndexError):
                w = h = 0.0
            pieces.append((item[1], conf, w, h))
    text = " ".join(p[0] for p in pieces).strip()
    chars = sum(len(t) for t, *_ in pieces)
    score = sum(len(t) * c for t, c, *_ in pieces)
    area = sum(w * h for *_, w, h in pieces)
    tall = sum(w * h for *_, w, h in pieces if h > w) / area if area > 0 else 0.0
    junk = sum(w * h for _, c, w, h in pieces if c < _JUNK_CONF) / area if area > 0 else 0.0
    return _OcrRead(text, score / chars if chars else 0.0, score, tall, junk)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default

def _has_cid_codes(text: str) -> bool:
    if not text:
        return False
    
    cid_pattern = r'\(cid:\d+\)'
    cid_matches = re.findall(cid_pattern, text)
    cid_count = len(cid_matches)
    
    if cid_count < 10:
        return False
    
    total_chars = len(text)
    cid_chars = sum(len(m) for m in cid_matches)
    cid_ratio = cid_chars / max(1, total_chars)
    
    is_cid = cid_ratio > 0.05
    
    if is_cid:
        print(f"⚠️ CID codes detected: {cid_count} codes, {cid_ratio*100:.1f}% of text")
    
    return is_cid

def _should_ocr(txt_or_pages: Union[str, List[Tuple[int, str]]]) -> bool:
    try:
        th = int(os.getenv("OCR_MIN_CHARS", "40"))
    except Exception:
        th = 40
    
    if isinstance(txt_or_pages, str):
        if len(txt_or_pages.strip()) < th:
            return True
        if _has_cid_codes(txt_or_pages):
            return True
        return False
    
    total = sum(len(t or "") for _, t in (txt_or_pages or []))
    if total < th:
        return True
    
    for _, text in (txt_or_pages or []):
        if _has_cid_codes(text):
            return True
    
    return False

def parse_docx_sections(path: str) -> List[Tuple[int, str]]:
    from docx import Document
    doc = Document(path)
    sections: List[Tuple[int, str]] = []
    cur = []
    sec_no = 0

    def flush():
        nonlocal cur, sec_no
        if cur:
            sec_no += 1
            sections.append((sec_no, "\n".join(cur).strip()))
            cur.clear()

    for p in doc.paragraphs:
        style = (p.style.name or "").lower() if p.style else ""
        line = p.text.strip()
        if not line:
            continue
        if "heading" in style:
            flush()
            cur.append(line)
        else:
            cur.append(line)

    for t in doc.tables:
        lines = []
        for r in t.rows:
            cells = [c.text.strip().replace("\n", " ") for c in r.cells]
            lines.append(" | ".join(cells))
        if lines:
            cur.append("[표]\n" + "\n".join(lines))

    flush()
    return sections

def parse_xlsx_tables(path: str) -> List[Tuple[int, str]]:
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    out: List[Tuple[int, str]] = []
    for si, ws in enumerate(wb.worksheets, start=1):
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        headers = [str(h or "").strip() for h in rows[0]]
        lines = [f"[시트] {ws.title}"]
        for r in rows[1:]:
            pairs = []
            for h, v in zip(headers, r):
                if h:
                    pairs.append(f"{h}: {'' if v is None else str(v)}")
            if pairs:
                lines.append(", ".join(pairs))
        txt = "\n".join(lines).strip()
        if txt:
            out.append((si, txt))
    return out

def parse_pdf(path: str, by_page: bool = False) -> Union[str, List[Tuple[int, str]]]:
    """
    PDF 파싱 with OCR 지원
    HWP 변환 PDF는 OCR 스킵
    """
    import fitz
    
    skip_ocr = False
    try:
        doc = fitz.open(path)
        metadata = doc.metadata
        if metadata.get('subject') == 'NO_OCR_NEEDED' or metadata.get('title') == 'HWP_CONVERTED':
            skip_ocr = True
            print(f"[PARSE] Detected HWP-converted PDF, skipping OCR")
        doc.close()
    except Exception:
        pass
    
    ocr_mode = os.getenv("OCR_MODE", "auto").lower()
    # HWP 변환 PDF는 강제로 OCR 스킵
    if skip_ocr:
        ocr_mode = "never"
    ocr_engine = os.getenv("OCR_ENGINE", "easyocr").lower()
    ocr_dpi = int(os.getenv("OCR_DPI", "300"))

    page_count = _pdf_page_count(path)

    if ocr_engine == "tesseract":
        ocr_langs = os.getenv("OCR_LANGS", "kor+eng")
    elif ocr_engine == "easyocr":
        ocr_lang = os.getenv("OCR_LANG", "ko,en")
    else:
        ocr_lang = os.getenv("OCR_LANG", "korean")

    text_result: Optional[Union[str, List[Tuple[int, str]]]] = None
    if ocr_mode in ("auto", "never"):
        try:
            text_result = _extract_text_pdfminer(path, by_page)
        except Exception:
            try:
                text_result = _extract_text_pypdf2(path, by_page)
            except Exception:
                text_result = "" if not by_page else []
        if ocr_mode == "never":
            return text_result if text_result is not None else ("" if not by_page else [])
        if text_result and not _should_ocr(text_result):
            return text_result

    def _empty(x):
        return x is None or (isinstance(x, str) and not x.strip()) or (isinstance(x, list) and len(x) == 0)

    def _placeholders(reason: str):
        # 글자를 하나도 못 얻은 경우 — 운영 로그에서 보이도록 남긴다(예전에는 아무 기록 없이 자리표시만 저장)
        print(f"[OCR] parse_pdf: 텍스트 없음 → placeholder 저장 ({os.path.basename(path)}, {page_count}쪽): {reason}")
        if by_page:
            return [(p, _make_image_placeholder_chunk(p)[0]) for p in range(1, page_count + 1)]
        return "\n".join(_make_image_placeholder_chunk(p)[0] for p in range(1, page_count + 1))

    def _has_text_layer():
        if isinstance(text_result, str):
            return bool(text_result.strip())
        return any((t or "").strip() for _, t in (text_result or []))

    stage = ocr_engine          # 로그에 실제로 실패한 엔진을 남기기 위함
    tesseract_tried = False
    try:
        images_iter = _render_pdf_pages_fitz(path, ocr_dpi)

        if ocr_engine == "tesseract":
            ocr_out = _ocr_with_tesseract(images_iter, by_page, ocr_langs)
        elif ocr_engine == "easyocr":
            ocr_out = _ocr_with_easyocr(images_iter, by_page, ocr_lang)
        else:
            ocr_out = _ocr_with_paddle(images_iter, by_page, ocr_lang)

        if _empty(ocr_out):
            images_iter = _render_pdf_pages_fitz(path, ocr_dpi)
            if ocr_engine == "easyocr":
                stage, tesseract_tried = "tesseract(대체)", True
                ocr_out = _ocr_with_tesseract(images_iter, by_page, os.getenv("OCR_LANGS", "kor+eng"))
            else:
                stage = "easyocr(대체)"
                ocr_out = _ocr_with_easyocr(images_iter, by_page, os.getenv("OCR_LANG", "ko,en"))

        if _empty(ocr_out):
            if _has_text_layer():
                return text_result
            return _placeholders("OCR 결과가 비어 있음")

        return ocr_out

    except Exception as e:
        print(f"[OCR] parse_pdf: {stage} OCR 실패 ({os.path.basename(path)}): {type(e).__name__}: {e}")
        # 글자층이 있으면 예전처럼 그것을 쓴다
        if _has_text_layer():
            return text_result
        # 글자층도 없으면 Tesseract 로 한 번 더 읽는다(EasyOCR 가 비었을 때만 하던 대체를 오류일 때도, 단 한 번만)
        if ocr_engine == "easyocr" and not tesseract_tried:
            try:
                ocr_out = _ocr_with_tesseract(_render_pdf_pages_fitz(path, ocr_dpi), by_page,
                                              os.getenv("OCR_LANGS", "kor+eng"))
                if not _empty(ocr_out):
                    print(f"[OCR] parse_pdf: Tesseract 로 대체 성공 ({os.path.basename(path)})")
                    return ocr_out
            except Exception as e2:
                print(f"[OCR] parse_pdf: Tesseract 대체도 실패: {type(e2).__name__}: {e2}")
        return _placeholders(f"{type(e).__name__}: {e}")

def parse_pdf_blocks(path: str) -> list[tuple[int, list[dict]]]:
    import fitz
    out = []
    doc = fitz.open(path)
    try:
        for i, page in enumerate(doc, start=1):
            blocks = []
            for b in page.get_text("blocks"):
                if not b or len(b) < 5:
                    continue
                x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or "").strip()
                if txt:
                    blocks.append({
                        "text": txt,
                        "bbox": {"x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1)}
                    })
            out.append((i, blocks))
    finally:
        doc.close()
    return out