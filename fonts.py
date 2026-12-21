"""한글 글꼴 선택 (Windows / macOS / Linux / 라즈베리파이 공통).

matplotlib은 font.family에 없는 글꼴을 지정하면 한글이 네모(□)로 깨진다.
아래 순서로 설치된 글꼴을 찾아 쓰고, 이름으로 못 찾으면 한글 글자가 실제로 들어 있는
아무 글꼴이나 고른다. 그래도 없으면 경고 후 기본 글꼴(DejaVu Sans)을 쓴다.
"""
import warnings

import matplotlib.pyplot as plt
from matplotlib import font_manager

PREFERRED = (
    "Malgun Gothic",        # Windows
    "Apple SD Gothic Neo",  # macOS
    "AppleGothic",          # macOS (구버전)
    "NanumGothic",          # Linux / 라즈베리파이 (fonts-nanum)
    "NanumBarunGothic",
    "Noto Sans CJK KR",     # Linux (fonts-noto-cjk)
    "Noto Sans KR",
)
FALLBACK = "DejaVu Sans"
_HANGUL = (0xAC00, 0xD55C, 0xD7A3)   # 가, 한, 힣


def _has_hangul(path):
    try:
        cmap = font_manager.get_font(path).get_charmap()
    except Exception:
        return False
    return all(c in cmap for c in _HANGUL)


def find_korean_font():
    """설치된 한글 글꼴 이름. 없으면 None."""
    fonts = font_manager.fontManager.ttflist
    names = {f.name for f in fonts}
    for name in PREFERRED:
        if name in names:
            return name
    # 모든 글자를 네모로 그리는 대체용 글꼴(Last Resort)과 견본 글꼴은 제외하고,
    # 픽셀 글꼴(Unifont)·고정폭 글꼴은 마지막에 고른다
    skip = ("Last Resort", "Sample")
    rank = lambda f: (("Unifont" in f.name) + ("Mono" in f.name), f.name)
    for f in sorted(fonts, key=rank):
        if not any(s in f.name for s in skip) and _has_hangul(f.fname):
            return f.name
    return None


def setup_korean_font(**extra_rc):
    """한글 글꼴과 마이너스 기호 설정을 rcParams에 적용하고 고른 글꼴 이름을 돌려준다."""
    name = find_korean_font()
    if name is None:
        warnings.warn("한글 글꼴을 찾지 못해 한글이 네모로 보일 수 있습니다. "
                      "Linux/라즈베리파이: sudo apt install fonts-nanum", stacklevel=2)
        name = FALLBACK
    # 한글 글꼴 일부는 유니코드 마이너스(−)가 없으므로 ASCII '-'를 쓴다
    plt.rcParams.update({"font.family": name, "axes.unicode_minus": False, **extra_rc})
    return name
