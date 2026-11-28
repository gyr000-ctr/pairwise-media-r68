"""imgnoiseest 核心 API（仅 Python 标准库）。

噪声水平估计：对图像分块，每块用高频残差（Laplacian / 一维二阶差分）
的 MAD 估计标准差，再对所有块的估计取中位数，以获得对边缘/纹理鲁棒
的结果。

MAD -> sigma 的解析关系（高斯噪声）：

    sigma = median(|r - median(r)|) / 0.6744897501960817

其中 r 为高频残差。二维 Laplacian 核

    [ 0 -1  0 ]
    [-1  4 -1 ]
    [ 0 -1  0 ]

的系数平方和为 20；一维二阶差分系数平方和为 6。残差都除以对应的
范数，使得残差的噪声标准差与图像噪声 sigma 相同。
"""

import math

# 高斯分布下 median(|x|) / sigma
MAD_TO_SIGMA = 0.6744897501960817

_INV_SQRT_20 = 1.0 / math.sqrt(20.0)
_INV_SQRT_6 = 1.0 / math.sqrt(6.0)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)

_NUMERIC_TYPES = (int, float)
_NUMERIC_TYPE_SET = frozenset(_NUMERIC_TYPES)

# 一块至少要这么多残差样本，MAD 才有意义（1 个样本的 MAD 恒为 0）。
_MIN_RESIDUAL_SAMPLES = 8

# 二维 Laplacian 的样本数达到此值才优先采用（样本更多时 MAD 更准，
# 小块（如 5x5）的 3x3 内点只有 9 个样本，偏差可达 10%）。
_LAPLACIAN_MIN_SAMPLES = 16

# 最小块边长：block=3 时残差样本不足、MAD 偏差 >10%，故 block 至少为 4。
MIN_BLOCK = 4



# --------------------------------------------------------------------------
# 基础统计函数
# --------------------------------------------------------------------------
def _is_number(value):
    """value 是否为有限的实数（拒绝 bool / 字符串 / NaN / inf）。"""
    if type(value) not in _NUMERIC_TYPES:
        return False
    # NaN: value != value；inf: value - value 为 NaN
    return value - value == 0.0


def _check_values(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError("values must be a list or tuple")
    if not values:
        raise ValueError("values must not be empty")
    for value in values:
        if not _is_number(value):
            raise ValueError("values must be finite real numbers")


def _median(values):
    """中位数（开销较小的内部版本，调用方保证 values 非空且有限）。"""
    ordered = sorted(values)
    n = len(ordered)
    half = n // 2
    if n % 2:
        return float(ordered[half])
    return float(ordered[half - 1] + ordered[half]) / 2.0


def _mad(values):
    """中值绝对偏差：median(|x - median(x)|)（内部版本）。"""
    center = _median(values)
    return _median([abs(v - center) for v in values])


def _validate_image(image):
    """校验图像并返回行列表；非法图像抛出 ValueError。"""
    if not isinstance(image, (list, tuple)) or not image:
        raise ValueError("image must be a non-empty list of rows")

    rows = []
    width = None
    for row in image:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("every image row must be a non-empty list")
        row_width = len(row)
        if width is None:
            width = row_width
        elif row_width != width:
            raise ValueError("image rows must have the same length")
        if not set(map(type, row)) <= _NUMERIC_TYPE_SET:
            raise ValueError("image pixels must be numbers")
        if not all(map(math.isfinite, row)):
            raise ValueError("image must not contain NaN or infinity")
        rows.append(row)

    return rows


# --------------------------------------------------------------------------
# 噪声估计
# --------------------------------------------------------------------------
class NoiseEst:
    """基于 MAD 的分块噪声估计器。"""

    def __init__(self, block):
        """构造；block 必须为 >= MIN_BLOCK 的整数。"""
        if type(block) is not int or block < MIN_BLOCK:
            raise ValueError("block size must be an integer >= %d" % MIN_BLOCK)
        self.block = block

    # -- 公开的基础统计 API ------------------------------------------------
    def median(self, values):
        """中位数（偶数个元素时取中间两个的均值）。"""
        _check_values(values)
        return _median(values)

    def mad(self, values):
        """中值绝对偏差 median(|x - median(x)|)。"""
        _check_values(values)
        return _mad(values)

    # -- 内部分块 / 残差 ---------------------------------------------------
    # 各类残差都先除以系数范数，使残差的噪声标准差等于图像 sigma。

    @staticmethod
    def _laplacian_residuals(rows, r0, r1, c0, c1):
        """二维 Laplacian 残差 4*c - up - down - left - right（范数 sqrt(20)）。"""
        out = []
        if r1 - r0 < 3 or c1 - c0 < 3:
            return out
        inv = _INV_SQRT_20
        for i in range(r0 + 1, r1 - 1):
            above = rows[i - 1]
            cur = rows[i]
            below = rows[i + 1]
            out.extend(
                [
                    (4.0 * b - a - d - e - f) * inv
                    for a, b, d, e, f in zip(
                        above[c0 + 1 : c1 - 1],
                        cur[c0 + 1 : c1 - 1],
                        below[c0 + 1 : c1 - 1],
                        cur[c0 : c1 - 2],
                        cur[c0 + 2 : c1],
                    )
                ]
            )
        return out

    @staticmethod
    def _second_diff_residuals(rows, r0, r1, c0, c1):
        """一维二阶差分残差（沿行、沿列各一维，系数范数 sqrt(6)）。

        二阶差分要求该方向长度 >= 3；只要有可用的方向就能产生样本。
        """
        out = []
        height = r1 - r0
        width = c1 - c0
        inv = _INV_SQRT_6
        if height >= 3:
            for i in range(r0 + 1, r1 - 1):
                above = rows[i - 1]
                cur = rows[i]
                below = rows[i + 1]
                out.extend(
                    [
                        (a - 2.0 * b + d) * inv
                        for a, b, d in zip(above[c0:c1], cur[c0:c1], below[c0:c1])
                    ]
                )
        if width >= 3:
            for i in range(r0, r1):
                cur = rows[i]
                out.extend(
                    [
                        (e - 2.0 * b + f) * inv
                        for b, e, f in zip(
                            cur[c0 + 1 : c1 - 1],
                            cur[c0 : c1 - 2],
                            cur[c0 + 2 : c1],
                        )
                    ]
                )
        return out

    @staticmethod
    def _first_diff_residuals(rows, r0, r1, c0, c1):
        """一阶差分残差（范数 sqrt(2)），用于二阶差分无法定义的小块。"""
        out = []
        inv = _INV_SQRT_2
        if r1 - r0 >= 2:
            for i in range(r0, r1 - 1):
                cur = rows[i]
                nxt = rows[i + 1]
                out.extend([(b - a) * inv for a, b in zip(cur[c0:c1], nxt[c0:c1])])
        elif c1 - c0 >= 2:
            cur = rows[r0]
            out.extend(
                [(b - a) * inv for a, b in zip(cur[c0 : c1 - 1], cur[c0 + 1 : c1])]
            )
        return out

    @classmethod
    def _residuals(cls, rows, r0, r1, c0, c1):
        """选择块内可用且样本数足够的高频残差。

        先用最平滑的二维 Laplacian；小块的二维 Laplacian 样本太少
        （单个样本的 MAD 恒为 0），于是退化为二阶差分，再退化为一阶差分。
        """
        laplacian = cls._laplacian_residuals(rows, r0, r1, c0, c1)
        if len(laplacian) >= _LAPLACIAN_MIN_SAMPLES:
            return laplacian
        second = cls._second_diff_residuals(rows, r0, r1, c0, c1)
        if len(second) >= _MIN_RESIDUAL_SAMPLES:
            return second
        return cls._first_diff_residuals(rows, r0, r1, c0, c1)

    def _block_sigma(self, rows, r0, r1, c0, c1):
        """单块噪声估计：残差 MAD / 解析常数。"""
        residuals = self._residuals(rows, r0, r1, c0, c1)
        if not residuals:
            return 0.0
        return _mad(residuals) / MAD_TO_SIGMA

    def blocks(self, image):
        """按 block x block 分块，返回每块的 sigma 估计列表。"""
        rows = _validate_image(image)
        height = len(rows)
        width = len(rows[0])
        step = self.block
        estimates = []
        for r0 in range(0, height, step):
            r1 = min(r0 + step, height)
            for c0 in range(0, width, step):
                c1 = min(c0 + step, width)
                estimates.append(self._block_sigma(rows, r0, r1, c0, c1))
        return estimates

    def sigma(self, image):
        """整幅图像的噪声估计：各块估计的中位数。"""
        estimates = self.blocks(image)
        if not estimates:
            return 0.0
        return _median(estimates)
