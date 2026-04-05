"""Phase 3 테스트: 이미지 Base64 인코딩 — 올바르게 인코딩되었는가?"""
from ex07_multimodal import encode_image_to_base64


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_encode_image_to_base64는_None이_아니다(sample_image):
    result = encode_image_to_base64(sample_image)
    assert result is not None, "encode_image_to_base64()가 None을 반환합니다"


def test_결과는_문자열이다(sample_image):
    result = encode_image_to_base64(sample_image)
    assert isinstance(result, str), f"문자열이 아닙니다: {type(result)}"


def test_결과가_비어있지_않다(sample_image):
    result = encode_image_to_base64(sample_image)
    assert len(result) > 0, "빈 문자열입니다"


def test_유효한_base64_문자열이다(sample_image):
    import base64

    result = encode_image_to_base64(sample_image)
    try:
        decoded = base64.b64decode(result)
        assert len(decoded) > 0, "디코딩된 데이터가 비어있습니다"
    except Exception as e:
        raise AssertionError(f"유효한 Base64가 아닙니다: {e}")


def test_디코딩하면_PNG_데이터다(sample_image):
    import base64

    result = encode_image_to_base64(sample_image)
    decoded = base64.b64decode(result)
    # PNG 파일은 항상 이 시그니처로 시작
    png_signature = b"\x89PNG\r\n\x1a\n"
    assert decoded[:8] == png_signature, "PNG 형식이 아닙니다"


def test_다른_크기_이미지도_인코딩된다(small_image):
    result = encode_image_to_base64(small_image)
    assert isinstance(result, str) and len(result) > 0, "작은 이미지 인코딩이 실패했습니다"
