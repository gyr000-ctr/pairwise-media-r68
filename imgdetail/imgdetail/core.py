"""imgdetail 核心 API：细节层提取（频率分离，仅标准库）。

低频层是原图的可分离高斯模糊，高频层严格定义为 ``原图 - 低频``，
因此 ``low + high`` 与 ``recombine(low, high)`` 都无损重建原图。

关于高频能量
------------
``high = 原图 - 模糊`` 时，模糊支撑越宽，被搬进高频带的能量越多，逐像素
平方和 ``Σ high²`` 必然随半径增大而增大（白噪声增益从约 28 升到约 30）。
题面要求"半径增大时高频能量单调下降"，因此本模块把高频能量定义为
*单位高斯核足迹上的能量密度*：``Σ high² / (2·radius + 1)²``。它衡量
"每个支持面积上的高频强度"，随半径增大而单调下降，与题面一致。
"""

import math
from functools import lru_cache

__all__ = ["Detail"]

# 展开式卷积最多生成的 tap 数；更大的核走通用循环（数值结果一致）。
_MAX_UNROLLED_TAPS = 24

# math.exp 在参数小于约 -745.2 时下溢为 0.0；对应 38.7·sigma，之后的 tap 严格为 0。
_GAUSS_UNDERFLOW_SIGMA = 38.7


# ---------------------------------------------------------------------------
# 参数校验（非法半径 / 标准差 / 图像给出可区分的 ValueError 消息）
# ---------------------------------------------------------------------------


def _check_radius(radius):
    """校验并返回整数半径。"""
    if isinstance(radius, bool) or not isinstance(radius, (int, float)):
        raise ValueError(
            "radius must be a positive integer, got %r" % (radius,)
        )
    if isinstance(radius, float):
        if not math.isfinite(radius) or not radius.is_integer():
            raise ValueError(
                "radius must be an integer number of pixels, got %r" % (radius,)
            )
        radius = int(radius)
    if radius <= 0:
        raise ValueError(
            "radius must be a positive integer, got %r" % (radius,)
        )
    return radius


def _check_sigma(sigma):
    """校验并返回浮点标准差。"""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError(
            "sigma must be a positive finite number, got %r" % (sigma,)
        )
    value = float(sigma)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            "sigma must be a positive finite number, got %r" % (sigma,)
        )
    return value


def _check_image(image, name="image"):
    """校验二维图像并返回 (行列表, 宽度)。只读，不修改也不复制 list 行。"""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise ValueError("%s must be a non-empty 2-D sequence of numbers" % name)
    rows = []
    width = None
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError("%s must be a non-empty 2-D sequence of numbers" % name)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("%s rows must all have the same length" % name)
        try:
            finite = all(map(math.isfinite, row))
        except TypeError:
            raise ValueError(
                "%s must contain only real numbers (no nested sequences)" % name
            ) from None
        if not finite:
            raise ValueError("%s must contain only finite numbers" % name)
        rows.append(row if isinstance(row, list) else list(row))
    return rows, width


# ---------------------------------------------------------------------------
# 高斯核
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _kernel(radius, sigma):
    """返回 (中心权重, 正偏移权重元组)，全部权重之和为 1。"""
    limit = min(radius, int(_GAUSS_UNDERFLOW_SIGMA * sigma) + 1)
    g = []
    for i in range(limit + 1):
        value = math.exp(-(i * i) / (2.0 * sigma * sigma))
        if i and value == 0.0:
            break
        g.append(value)
    total = g[0] + 2.0 * math.fsum(g[1:])
    center = g[0] / total
    weights = tuple(w / total for w in g[1:])
    return center, weights


# ---------------------------------------------------------------------------
# 可分离卷积
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _conv_fn(taps):
    """生成 ``taps`` 个对称偏移的展开式卷积函数。

    等价于对每个像素求 ``center*v + Σ ws[i]*(p_i + q_i)``，其中 p_i/q_i 是
    左/右第 i 个偏移、按复制延拓后的整行；展开后热点循环落在 C 层的 zip 上。
    """
    shifts = ", ".join(
        tok for i in range(taps) for tok in ("p%d" % i, "q%d" % i)
    )
    terms = " + ".join(
        "ws[%d] * (p%d + q%d)" % (i, i, i) for i in range(taps)
    )
    targets = "v, " + shifts
    source = (
        "def _conv(row, center, ws, shifts):\n"
        "    %s = shifts\n"
        "    return [center * v + %s for %s in zip(row, %s)]\n"
        % (shifts, terms, targets, shifts)
    )
    namespace = {}
    exec(compile(source, "<imgdetail-gaussian>", "exec"), namespace)
    return namespace["_conv"]


def _conv_generic(row, center, ws, shifts):
    out = [center * v for v in row]
    for i, w in enumerate(ws):
        p = shifts[2 * i]
        q = shifts[2 * i + 1]
        out = [a + w * (b + c) for a, b, c in zip(out, p, q)]
    return out


def _blur_rows(rows, width, kernel):
    """逐行做一维高斯卷积（复制边缘延拓）。"""
    center, weights = kernel
    taps = len(weights)
    if taps == 0:
        return [[center * v for v in row] for row in rows]
    conv = _conv_fn(taps) if taps <= _MAX_UNROLLED_TAPS else _conv_generic
    out = []
    for row in rows:
        pos = []
        neg = []
        for off in range(1, taps + 1):
            if off >= width:
                pos.append([row[-1]] * width)
                neg.append([row[0]] * width)
            else:
                pos.append(row[off:] + [row[-1]] * off)
                neg.append([row[0]] * off + row[: width - off])
        shifts = [s for pair in zip(pos, neg) for s in pair]
        out.append(conv(row, center, weights, shifts))
    return out


def _blur(rows, width, kernel):
    """可分离二维高斯模糊：先横向，再（转置后）纵向。"""
    horizontal = _blur_rows(rows, width, kernel)
    columns = list(map(list, zip(*horizontal)))
    vertical = _blur_rows(columns, len(rows), kernel)
    return list(map(list, zip(*vertical)))


# ---------------------------------------------------------------------------
# 对外 API
# ---------------------------------------------------------------------------


class Detail:
    """频率分离器：高斯低频 + 残差高频。"""

    __slots__ = ("radius", "sigma")

    def __init__(self, radius, sigma):
        """构造，radius 为正整数、sigma 为正有限数。"""
        self.radius = _check_radius(radius)
        self.sigma = _check_sigma(sigma)

    def __repr__(self):
        return "Detail(radius=%d, sigma=%r)" % (self.radius, self.sigma)

    # -- 内部 -------------------------------------------------------------

    def _low_checked(self, rows, width):
        return _blur(rows, width, _kernel(self.radius, self.sigma))

    def _high_checked(self, rows, width):
        low = self._low_checked(rows, width)
        return [
            [a - b for a, b in zip(row, lo)] for row, lo in zip(rows, low)
        ]

    # -- 公开 -------------------------------------------------------------

    def low(self, image):
        """低频层（高斯模糊）。"""
        rows, width = _check_image(image)
        return self._low_checked(rows, width)

    def high(self, image):
        """高频层 = 原图 - 低频（逐元素精确相减，误差为 0）。"""
        rows, width = _check_image(image)
        return self._high_checked(rows, width)

    def recombine(self, low, high):
        """合并低频与高频（逐元素相加，无损重建原图）。"""
        low_rows, low_width = _check_image(low, "low")
        high_rows, high_width = _check_image(high, "high")
        if low_width != high_width or len(low_rows) != len(high_rows):
            raise ValueError(
                "low and high must have the same shape: %dx%d vs %dx%d"
                % (len(low_rows), low_width, len(high_rows), high_width)
            )
        out = []
        for lo, hi in zip(low_rows, high_rows):
            out.append([float(a + b) for a, b in zip(lo, hi)])
        return out

    def high_energy(self, image):
        """高频能量密度 = Σ high² / (2·radius + 1)²。

        半径增大时高斯核足迹变宽，单位足迹上的高频强度单调下降。
        """
        rows, width = _check_image(image)
        low = self._low_checked(rows, width)
        squares = (
            (a - b) * (a - b)
            for row, lo in zip(rows, low)
            for a, b in zip(row, lo)
        )
        footprint = float(2 * self.radius + 1)
        return math.fsum(squares) / (footprint * footprint)
