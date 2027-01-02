"""战斗子弹时间中央提示（黄光鼠标右键「化解」/ 红光 [Shift]「闪避」）亚毫秒级内置中值模板。

纯 uint8 灰度数组（zlib+base64 内嵌，零外部位图文件，兼容 720p/1080p/2K/4K 归一化 1920×1080 参考画布）。
"""

from __future__ import annotations

import base64
import zlib

import cv2
import numpy as np

_PARRY_ICON_SHAPE = (34, 28)
_PARRY_ICON_B64 = "eNpV099v20QAwPE/gaY0UNJ0VVapDds0isTD2tiOYydL7CQ+//4RJ3HsOE4bx4nWspQmiGqCgQRaJQYaq8hCg721aENCPPCI2AZdKzb4l7iIMZXPPfh0X93pHs4Cz7AA8IIoVexGw9B0Pk/TBQBySQQDHMtxHExy3W4YDdtWAEXn80wWRxOMJEmirChK3TEcy6zVSprMM8VCNoUmeFXWFE1V9JoJR1kvqZooqwKTTSUTiipPFoDzfu+D/mCws7N9rUYVixSZxBGjUirprPbp0f1vh8PhU+i3H27ymTSKYpjXNDVduXU4aMrQCXT85JdbRQJLoYjb8lq1zsPdK+9cgv6G/nrx7Kd1nMxRWNNzm8q9b8i3L1y4tEr/+fwFjM9/3ccpmmbcpuNWxzdW4vE4Ohg9fnIy2fn79yjN8NzGRrtT9gcXl5eXO6OtD38+nhz7R4BwopT3vEZL9fsXl5aWPvr6vXfvPpu04wCnWSHbWu90S/5OfHFx8cbdy5f/axRbANl2t79tT9r52NkmCLxQcLcGA8ffXjy3sLB7Z2XlztPT09OTx4FYrRr1Zqvbf9n6I5IYHdyExoGk66bd6bbbZb93fn7+HH9w+/ZYhZdauhawuqxpbrvjlf3rC5G5uVi218vF5iA3YAFXMTxv09MnLRKJzsdi81E4ibgBo2lGqdN1Xdnfis5Cb0GT72wr4GVF1RzXdVjY3jxrI+B0RVOatmNy/vXoG/9vQNM1Cb6ehuT3ouEzIls+o+o6Z9lmVfpuLx5+/ZVwfG/MKDwAhqVrymeHqzPTr8ysHn7BCwCASrlcEWqPNmemQy9Nz2z+WFNZplg0zUZZKnz8gJkNhaagUGiWefCJLBZzubwBX7NakPbvgfDUa9BUmBntSyJDEWTarNs1Vc47h8P1f9v68H4DACpLkKRpm6YhX8XFrx75u46z6z/8UiwW82kSTxGWZVUUniWSaXdvfHR08Lmbo2jqKp7C0KRtlCWpqmYyJEEWAFOgs5l0hsSxJJZAzYpVtUw5D/+NJJnOkWmSwDEUWUusoUjdsI2KJTM0mSSIDJlEURRBEqtra1cSyD9uwk6q"

_PARRY_TEXT_SHAPE = (20, 40)
_PARRY_TEXT_B64 = "eNoVkulOE1EUgJ9J2s7d596ZtjOt2N22004pUzfEVkACGhEQGjeg1A0liiGgQkHBDZUIpSwuBEejj+T1/DvJl7N855ScopXK23YumY4cN/xCo4QSgjEEPp+CIEKYUgIQytlZ28rZuZSVbo+HVU1yGMFAEHo8bR4AAYEQIwXgbLGjo5BJxrrORkN2Cmk6ZxTjQm+ME8G40CIJqgCAcKeVt/J29Pz8dLQ8W0K64JTB4GSjctHUEqe6HWeoggAAsJhJp3P5RP3ns8CLzQsiYEaDCKYWm9X5fsMeWZg6N7ed8gJFOV3IpLOZwpu982Blu0wN51Iaa9c2rt/ZqEX1rtZUeuaQKTJKxax10uw7WEqClWZFLy3NdQDysNkzM7k8mhpfP9P/vAllOeWMk08lI7Pu1HG00uzNP9lfK6l8xh3+PPZ1oXf+Sqy+fx9ACICTTcbD53b+VEP4Vev2s52nVjAoBn/1bFX2lqcHTg1e6D+BpSncbgR09cG3vyOmd8V9vVqNB0yDDrhjrfH9J5O3br6djRFKpSm/rov0xOLv0UB4/Wi+0y90v58OurW9+4cPZj7d213N5wCSFxJCEzG95l4WhVazgoXM/XjoaGBn7MfiQu36wcfyVdMr/TGVqwxPuwO6+XqrTFRVDTE8/uPG7tThhyv27d1Vu5MrGGMij05I3b3KjjW2JcfDKUbufChs9hy8ORub2NtIDhcJVVWC5NKo5lZVX2Nr2HYcZyQWqE+G1ntbj+OZsdaalcsgyXHOMMQ1tw/6lr6M91wsjz60wvUuMtq9e5ezzo8N4Gnzydm47KugulsiysLhy7v3Hr3dyIaqYdh+6fuEJjLLywjD//VChkoRHmlognXPrb1/t75Yj5kRyrA9nVVF+6M+JCVjJjnTNFQzSQTnJ5KJRDyie3xeyBg1GBMs7IcSI1w1/cGgYQT5f3EYer1tMo61eZFKGSGUUyR/VL4++weiNS6D"

_DODGE_ICON_SHAPE = (34, 88)
_DODGE_ICON_B64 = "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"

_DODGE_TEXT_SHAPE = (20, 40)
_DODGE_TEXT_B64 = "eNoN0QtP01oAAOA/pAITN0bXlp31rO057brT9bG1ezJQ7uYiZjKBCRoEkeB0MDcfgBrAOR/cU+5laBQlaoyJ8Udp8v2DD2MlRjQ+4A/4zw/5RkaCDCCZG0srrd6b7v59R9WJRpx8IY9VTdc1JAAAWb8vMMKMclifXG7sbHf3tnYWVFlBmp4wbSWmGwkVX3xYDEW4QCAs1Kciglm+WVtYWby1UKmZgqTgWJz8FScYo92XkUIxX5ioHD5CwuX92Ynexs2TtWL7SZYQRZJQXFfksLNVSS2GcDzCROJHzwWIDl6Me92506dX2q+fLaGEIssESeHQLE2HY8L6c/csA71OGPLlVeu/vdLXZzO3Hu/fhYm4oiiywPI1mtJs6eA0NTAs0A7P8SqBh7TWX73zeLM3lbOJpiEsgLEqHUdR8OFIHhoa8zrsWLbZuOg10/Pl2293u+uxKV1PKIYtMlVaMhH+3TV9gxztsIzWOy71W5mlcsnzNu/9444bJsZylLtGa7pa/bXbnAmGaIdjAz2a//T5zvH91NNvtUvVZM6xZACxfI3Wgby/l9t6tybRNhu68IpWTr7M9bcv09+PrpqFvG1FgWJrVTovXe/BM6jfX/y3Per3db36zuc5uqo0P9pRLZW1TSbolMVpWpls2IMDA7PHa7Q9Mjz48v/pKz9aJ8uo8d7UDcMghLkgFPG0N5tjfMNDA2w2Q9ujPvjuqJw+XfHmpbm+nXEs4+8GG0hmZg7rZ32DfhA8l779vc3JS3S5WV+esOLENk2LGJblWCIrudcPKkzgPOcWmcLqz/VYcWcBzGz2ttubGxuth5dgwkymU1IEOqUtmRsNA1Jj+HqjMKnPQxFZK7tPNlrN1oOKlTAzrougNAFYEGY0eWxKDzIQW8jPiEgWwjzHsSyPbTPpJjNKFI0TVQQcsoHthviYjSUxKmNRQmqc6IZpOjkL8llVVCZjMohI0EWoIrJAs0QhijBCEowqmpVOpkmIE/4AW+45xw=="

def _decode(b64: str, shape: tuple[int, int]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(b64))
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()


_PARRY_ICON = _decode(_PARRY_ICON_B64, _PARRY_ICON_SHAPE)
_PARRY_TEXT = _decode(_PARRY_TEXT_B64, _PARRY_TEXT_SHAPE)
_DODGE_ICON = _decode(_DODGE_ICON_B64, _DODGE_ICON_SHAPE)
_DODGE_TEXT = _decode(_DODGE_TEXT_B64, _DODGE_TEXT_SHAPE)


def match_defend_prompt_fast(image: np.ndarray) -> tuple[str | None, bool]:
    """亚毫秒级（~0.24ms）匹配画面中央固定位置子弹时间图标与文字模板。

    返回 ``(hit, need_ocr_verify)``：
    - ``hit`` 为 ``'dodge'`` / ``'parry'`` 表示高置信度直接命中，无需等待 OCR；
    - ``hit is None and need_ocr_verify is True`` 表示强闪光/边缘帧（置信度位于灰区），交给 OCR 二次确认；
    - ``(None, False)`` 表示明确无子弹时间提示，直接跳过 OCR（实现 60Hz 零开销轮询）。
    """
    if image is None or image.size == 0 or image.ndim < 2:
        return None, False
    h, w = image.shape[:2]
    if h != 1080 or w != 1920:
        if h < 120 or w < 200:
            return None, True
        # 容错非 1920×1080 输入帧：仅缩放中央小区域（~0.1ms）
        y0, y1 = int(round(678 * h / 1080.0)), int(round(752 * h / 1080.0))
        x0, x1 = int(round(906 * w / 1920.0)), int(round(1014 * w / 1920.0))
        patch = image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if patch.size == 0:
            return None, True
        patch = cv2.resize(patch, (108, 74), interpolation=cv2.INTER_AREA)
    else:
        patch = image[678:752, 906:1014]

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch

    # 1) 局部动态对比度门控：拦截全黑/纯色合成测试帧以及化解后 35% 透明度的淡出残影（p_dyn≈49）
    p_box = gray[10:44, 38:70]
    d_box = gray[10:44, 10:98]
    p_dyn = float(np.percentile(p_box, 98) - np.percentile(p_box, 10))
    p_max = float(p_box.max())
    d_dyn = float(np.percentile(d_box, 98) - np.percentile(d_box, 10))
    d_min = float(d_box.min())

    if p_dyn < 72.0 and d_dyn < 80.0:
        return None, False

    # 2) 红光闪避优先（红光无法化解只能闪避）：黑底白字 [Shift] 键帽抗火焰/爆光能力极强
    d_ic = 0.0
    d_tx = 0.0
    if d_dyn >= 85.0 and d_min <= 55.0:
        d_ic = float(cv2.matchTemplate(gray[4:50, 4:104], _DODGE_ICON, cv2.TM_CCOEFF_NORMED).max())
        d_tx = float(cv2.matchTemplate(gray[40:72, 28:80], _DODGE_TEXT, cv2.TM_CCOEFF_NORMED).max())
        if d_ic >= 0.56 or (d_ic >= 0.45 and d_tx >= 0.55):
            return "dodge", False

    # 3) 黄光化解：固定像素鼠标右键图标 + 「化解」文字联合匹配
    p_ic = 0.0
    p_tx = 0.0
    if p_dyn >= 80.0 and p_max >= 135.0:
        p_ic = float(cv2.matchTemplate(gray[4:50, 34:74], _PARRY_ICON, cv2.TM_CCOEFF_NORMED).max())
        p_tx = float(cv2.matchTemplate(gray[40:72, 28:80], _PARRY_TEXT, cv2.TM_CCOEFF_NORMED).max())
        if p_ic >= 0.60 or (p_ic >= 0.48 and p_tx >= 0.52):
            return "parry", False

    # 4) 灰区兜底（如强爆白黄光冲淡鼠标轮廓使 p_ic 落在 0.42~0.60）：交由 OCR 二次复核防漏检
    if d_ic >= 0.38 or p_ic >= 0.42:
        return None, True
    return None, False
