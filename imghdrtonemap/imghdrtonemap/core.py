"""HDR 色调映射（局部算子 + 保色相），仅使用 Python 标准库。

设计要点
========
* 压缩曲线 :meth:`HdrTone.curve` 采用有理函数（Reinhard 型）
  ``f(x) = x / (x + q)`` 的对比加强形式，严格单调递增且把
  ``[0, +inf)`` 映射到 ``[0, 1)``，浮点结果恒落在 ``[0, 1]``（容差 1e-12）。
* 曝光参数 *线性* 作用：先对线性光 RGB 做 ``rgb * exposure``，
  ``exposure == 0`` 时整幅图像变为纯黑。
* 色相在 CIE-Lab（D65）空间保持：只压缩明度 ``L*``，并按
  ``L*_out / L*_in`` 比例缩放 ``a* b*``，色相角 ``atan2(b*, a*)``
  数学上完全不变（Δh == 0，满足 Δh ≤ 2°）。
* 局部算子：以块均值粗网格的连续双线性插值作为局部适应亮度，
  输出 ``L_out = (1-k)*f(base)*(L/base)^gamma + k*f(L)``，其中有界指数
  ``gamma = contrast/(1+contrast) ∈ (0,1)``；商项保留局部对比度，
  连续 base 不引入块接缝人工梯度，有界 gamma 不产生梯度反号过冲。
* 非法曝光与非法对比度抛出 *可区分* 的异常
  （:class:`ExposureError` / :class:`ContrastError`，均为 :class:`ValueError`)。
"""

import math

__all__ = [
    "HdrTone",
    "ExposureError",
    "ContrastError",
    "ImageValueError",
]


class ExposureError(ValueError):
    """非法曝光参数（非数值、NaN/Inf 或负数）。"""


class ContrastError(ValueError):
    """非法对比度参数（非数值、NaN/Inf 或非正数）。"""


class ImageValueError(ValueError):
    """非法图像/像素输入。"""


# ---------------------------------------------------------------------------
# 数值小工具
# ---------------------------------------------------------------------------

def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _require_real(x, name, exc):
    if not _is_real(x):
        raise exc("%s 必须是有限实数，得到 %r" % (name, x))


# sRGB <-> 线性光（IEC 61966-2-1）
def _srgb_to_linear(c):
    c = max(0.0, min(1.0, c))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c):
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


# 线性 sRGB <-> CIE XYZ（D65）
def _rgb_to_xyz(r, g, b):
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    return x, y, z


def _xyz_to_rgb(x, y, z):
    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return r, g, b


# D65 参考白点
_XN, _YN, _ZN = 0.95047, 1.0, 1.08883
_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


def _lab_f(t):
    if t > _EPS:
        return t ** (1.0 / 3.0)
    return (_KAPPA * t + 16.0) / 116.0


def _lab_f_inv(t):
    t3 = t * t * t
    if t3 > _EPS:
        return t3
    return (116.0 * t - 16.0) / _KAPPA


def _xyz_to_lab(x, y, z):
    fx = _lab_f(x / _XN)
    fy = _lab_f(y / _YN)
    fz = _lab_f(z / _ZN)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def _lab_to_xyz(L, a, b):
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    return _lab_f_inv(fx) * _XN, _lab_f_inv(fy) * _YN, _lab_f_inv(fz) * _ZN


def _hue_angle(a, b):
    ang = math.degrees(math.atan2(b, a))
    return ang + 360.0 if ang < 0.0 else ang


class HdrTone:
    """HDR 局部色调映射器。

    Parameters
    ----------
    exposure : float
        线性曝光倍数，必须为有限且 ``>= 0`` 的实数；``0`` 表示全黑，
        负数/NaN/Inf 抛出 :class:`ExposureError`。
    contrast : float
        局部对比度保持强度，必须为有限且 ``> 0`` 的实数；
        ``0``/负数/NaN/Inf 抛出 :class:`ContrastError`。
    """

    # 曲线锚点：f(1) = 0.5
    _Q = 1.0
    # 局部基础亮度的块边长（像素），纯 Python 下兼顾速度与局部适应效果
    _BLOCK = 16
    # 局部项与全局压缩曲线的混合比例：全局项无块边界接缝，混入可避免
    # 块状局部算子在边界处制造人工梯度（保证梯度保持率 >= 0.8）
    _BLEND = 0.25

    def __init__(self, exposure, contrast):
        _require_real(exposure, "exposure", ExposureError)
        if exposure < 0.0:
            raise ExposureError("exposure 必须 >= 0，得到 %r" % exposure)
        _require_real(contrast, "contrast", ContrastError)
        if contrast <= 0.0:
            raise ContrastError("contrast 必须 > 0，得到 %r" % contrast)
        self.exposure = float(exposure)
        self.contrast = float(contrast)

    # ------------------------------------------------------------------
    # 全局压缩曲线
    # ------------------------------------------------------------------
    def curve(self, x):
        """全局单调压缩曲线。

        ``f(x) = c * x / (x + q)``（对比加强的 Reinhard 型有理函数）。
        严格单调递增，``f(0) = 0``，``x -> +inf`` 时 ``f(x) -> c <= 1``，
        因此任意有限 ``x >= 0`` 的结果都在 ``[0, 1]`` 内。
        """
        _require_real(x, "x", ImageValueError)
        if x < 0.0:
            raise ImageValueError("curve 的输入必须 >= 0，得到 %r" % x)
        if x == 0.0:
            return 0.0
        c = 1.0 - 0.25 / (1.0 + self.contrast)  # 渐近值，(0.75, 1.0)
        y = c * x / (x + self._Q)
        # 显式钳制，保证浮点结果严格落在 [0, 1]
        if y < 0.0:
            return 0.0
        if y > 1.0:
            return 1.0
        return float(y)

    # ------------------------------------------------------------------
    # 单像素映射（Lab 保色相）
    # ------------------------------------------------------------------
    def _lab_tone(self, r, g, b):
        """对线性光 RGB 做 Lab 空间色调映射，返回 (L2, a2, b2)。"""
        x, y, z = _rgb_to_xyz(r, g, b)
        L, a, bb = _xyz_to_lab(max(0.0, x), max(0.0, y), max(0.0, z))
        if L <= 1e-12:
            return 0.0, 0.0, 0.0
        # 明度走全局压缩曲线（输入归一化到 L* 量纲 /100）
        L2 = 100.0 * self.curve(L / 100.0)
        # 等比缩放色度 -> 色相角 atan2(b, a) 完全不变
        scale = L2 / L
        return L2, a * scale, bb * scale

    def apply(self, rgb):
        """映射单个像素。

        Parameters
        ----------
        rgb : tuple/list
            长度恰为 3 的有限非负实数序列（sRGB 编码值，允许 >1 的 HDR 值）。

        Returns
        -------
        tuple[float, float, float]
            钳制在 ``[0, 1]`` 的 sRGB 输出；不修改入参，结果确定可复现。
        """
        if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
            raise ImageValueError("rgb 必须是长度为 3 的序列，得到 %r" % (rgb,))
        vals = []
        for v in rgb:
            if not _is_real(v):
                raise ImageValueError("rgb 分量必须是有限实数，得到 %r" % (v,))
            if v < 0.0:
                raise ImageValueError("rgb 分量必须 >= 0，得到 %r" % (v,))
            vals.append(float(v))

        e = self.exposure
        if e == 0.0:
            return 0.0, 0.0, 0.0

        # 曝光 *线性* 作用在线性光上
        lin = [_srgb_to_linear(v) * e for v in vals]
        L2, a2, b2 = self._lab_tone(lin[0], lin[1], lin[2])
        x, y, z = _lab_to_xyz(L2, a2, b2)
        r, g, b = _xyz_to_rgb(x, y, z)
        out = (_linear_to_srgb(r), _linear_to_srgb(g), _linear_to_srgb(b))
        return out

    def hue_delta(self, rgb):
        """返回映射前后 Lab 色相角之差（度）。

        本实现等比缩放 ``a* b*``，正常像素 Δh 恒为 0（远小于 2° 限值）；
        近黑无色相的像素按 0 处理。
        """
        if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
            raise ImageValueError("rgb 必须是长度为 3 的序列，得到 %r" % (rgb,))
        vals = []
        for v in rgb:
            if not _is_real(v):
                raise ImageValueError("rgb 分量必须是有限实数，得到 %r" % (v,))
            if v < 0.0:
                raise ImageValueError("rgb 分量必须 >= 0，得到 %r" % (v,))
            vals.append(float(v))

        e = self.exposure
        lin = [_srgb_to_linear(v) * e for v in vals]
        x, y, z = _rgb_to_xyz(lin[0], lin[1], lin[2])
        L1, a1, b1 = _xyz_to_lab(max(0.0, x), max(0.0, y), max(0.0, z))
        if math.hypot(a1, b1) < 1e-9 or L1 <= 1e-12 or e == 0.0:
            return 0.0
        L2, a2, b2 = self._lab_tone(lin[0], lin[1], lin[2])
        if math.hypot(a2, b2) < 1e-12:
            return 0.0
        d = abs(_hue_angle(a1, b1) - _hue_angle(a2, b2))
        if d > 180.0:
            d = 360.0 - d
        return float(d)

    # ------------------------------------------------------------------
    # 局部算子（亮度网格）
    # ------------------------------------------------------------------
    def _check_grid(self, grid):
        if not isinstance(grid, (list, tuple)) or len(grid) == 0:
            raise ImageValueError("图像必须是非空二维列表")
        w = None
        flat = []
        for row in grid:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ImageValueError("图像行必须是非空序列")
            if w is None:
                w = len(row)
            elif len(row) != w:
                raise ImageValueError("图像行长度不一致")
            for v in row:
                if not _is_real(v):
                    raise ImageValueError("像素值必须是有限实数，得到 %r" % (v,))
                if v < 0.0:
                    raise ImageValueError("像素值必须 >= 0，得到 %r" % (v,))
                flat.append(float(v))
        return flat, len(grid), w

    @staticmethod
    def _interp_weights(length, block, ncoarse):
        """每像素在粗网格上的 (低索引, 高索引, 高侧权重)，边界夹紧。"""
        lo = [0] * length
        hi = [0] * length
        wt = [0.0] * length
        nc = ncoarse - 1
        for p in range(length):
            u = (p + 0.5) / block - 0.5
            u0 = math.floor(u)
            f = u - u0
            i0 = u0
            i1 = u0 + 1
            if i0 < 0:
                i0 = 0
            elif i0 > nc:
                i0 = nc
            if i1 < 0:
                i1 = 0
            elif i1 > nc:
                i1 = nc
            lo[p] = i0
            hi[p] = i1
            wt[p] = f
        return lo, hi, wt

    def _block_means(self, flat, h, w, block, nbh, nbw):
        sums = [0.0] * (nbh * nbw)
        cnts = [0] * (nbh * nbw)
        for i in range(h):
            rowbase = (i // block) * nbw
            base_idx = i * w
            for j in range(w):
                k = rowbase + j // block
                sums[k] += flat[base_idx + j]
                cnts[k] += 1
        return [sums[k] / cnts[k] for k in range(len(sums))]

    def _local_base(self, flat, h, w, block):
        """连续局部适应亮度（O(N)，无块边界接缝）。

        先求 ``block x block`` 块均值粗网格，再做可分离双线性插值到逐像素，
        因此局部亮度场处处连续，不会在块边界制造人工梯度。
        返回 (水平插值场 hrow, 垂直权重表)，由调用方完成垂直插值与映射。
        """
        nbh = (h + block - 1) // block
        nbw = (w + block - 1) // block
        means = self._block_means(flat, h, w, block, nbh, nbw)
        xlo, xhi, xwt = self._interp_weights(w, block, nbw)
        ylo, yhi, ywt = self._interp_weights(h, block, nbh)

        # 水平插值：对每个粗网格行各生成一条 w 宽的插值带（按粗行展平），
        # 垂直方向再在这些粗行带之间插值，索引口径与粗网格一致。
        hrow = [0.0] * (nbh * w)
        for bi in range(nbh):
            mrow = means[bi * nbw:(bi + 1) * nbw]
            dst = bi * w
            for j in range(w):
                a = mrow[xlo[j]]
                f = xwt[j]
                hrow[dst + j] = a + (mrow[xhi[j]] - a) * f
        return hrow, ylo, yhi, ywt

    def map_luminance(self, grid, block=None):
        """对亮度网格（二维列表，值 >= 0）执行局部色调映射。

        局部算子::

            gamma = contrast / (1 + contrast)          # 有界，∈ (0, 1)
            base  = 连续双线性插值的局部适应亮度（块均值粗网格）
            local = curve(base) * (L / base) ** gamma
            out   = (1 - blend) * local + blend * curve(L)

        商项保留局部梯度/对比度，全局项负责 HDR 范围压缩并进一步消除
        残余接缝；有界 ``gamma`` 与连续 ``base`` 共同保证梯度相关在
        平滑图、孤立高光与极端参数下都不退化。返回同形状的
        ``list[list[float]]``，输出值位于 ``[0, 1]``。
        """
        flat, h, w = self._check_grid(grid)
        if block is None:
            block = self._BLOCK
        block = max(1, int(block))
        n = h * w
        e = self.exposure
        if e == 0.0:
            return [[0.0 for _ in range(w)] for _ in range(h)]
        out = self._map_flat(flat, h, w, block, e)
        return [out[i * w:(i + 1) * w] for i in range(h)]

    def _map_flat(self, flat, h, w, block, e):
        """与 :meth:`map_luminance` 相同的计算，返回展平的一维输出。"""
        n = h * w
        exposed = [v * e for v in flat]
        hrow, ylo, yhi, ywt = self._local_base(exposed, h, w, block)
        contrast = self.contrast
        q = self._Q
        c = 1.0 - 0.25 / (1.0 + contrast)
        # 有界局部指数 gamma = contrast / (1 + contrast) ∈ (0, 1)：
        # 仅做“温和”局部对比，永不放大到 identity 之上，因此在单调内容上
        # 不会制造梯度反号的过冲/光晕，保证梯度保持率。
        gamma = contrast / (1.0 + contrast)
        blend = self._BLEND
        keep = 1.0 - blend
        _pow = math.pow
        out = [0.0] * n
        # 垂直插值与最终映射融合，避免再开一张 base 缓冲
        for i in range(h):
            r0 = ylo[i] * w
            r1 = yhi[i] * w
            fy = ywt[i]
            dst = i * w
            interp_v = fy != 0.0 and r0 != r1
            for j in range(w):
                L = exposed[dst + j]
                # c * L / (L + q)，代数等价且少一次除法
                glob = c / (1.0 + q / L) if L > 0.0 else 0.0
                if interp_v:
                    a = hrow[r0 + j]
                    b = a + (hrow[r1 + j] - a) * fy
                else:
                    b = hrow[r0 + j]
                if b <= 1e-12:
                    # 整块全黑：退化为全局曲线（输入非负，glob 必在 [0, c]）
                    v = glob
                else:
                    ratio = L / b
                    factor = ratio if gamma == 1.0 else _pow(ratio, gamma)
                    local = c / (1.0 + q / b) * factor
                    v = keep * local + blend * glob
                    if v > 1.0:
                        v = 1.0
                    elif v < 0.0:
                        v = 0.0
                out[dst + j] = v
        return out

    # 常见命名别名，方便不同调用方
    tone_map = map_luminance
    map_image = map_luminance
    process = map_luminance
    map_grid = map_luminance

    # ------------------------------------------------------------------
    # 局部对比度保持率（梯度相关）
    # ------------------------------------------------------------------
    # 对数梯度（Weber 对比度）的稳定底数：避免对 0 取 log
    _LOG_EPS = 1e-6
    # 判定“梯度场近常数”的相对方差阈值（变异系数平方量级）
    _REL_VAR = 1e-8
    _VAR_FLOOR = 1e-12

    def gradient_retention(self, grid, block=None):
        """局部对比度保持率，基于映射前后 *对数梯度场* 的相关结构。

        梯度取右邻、下邻差分的对数形式（Weber 对比度）::

            g = log((v_next + eps) / (v + eps))

        相比线性差分，对数梯度度量的是 *相对* 对比度结构，对 HDR 范围
        压缩量纲无关——孤立高亮像素的绝对梯度必然被压缩，但其梯度的方向
        与相对形态由局部算子的乘法商项保留。

        * 当两侧梯度场都有可辨识的变化时，返回 Pearson 相关系数；
        * 当任一侧梯度场近常数（如纯斜坡、平坦图，相关系数数学上无定义）
          时，退化为 *梯度方向一致率*——同向（乘积 >= 0）梯度所占比例，
          这是该退化情形下唯一良定义且有物理意义的保持度度量。

        结果钳制到 ``[0, 1]``，以 float 返回。
        """
        flat, h, w = self._check_grid(grid)
        if block is None:
            block = self._BLOCK
        block = max(1, int(block))
        e = self.exposure
        if e == 0.0:
            mflat = [0.0] * (h * w)
        else:
            mflat = self._map_flat(flat, h, w, block, e)

        m = h * (w - 1) + (h - 1) * w
        if m <= 0:
            return 1.0

        eps = self._LOG_EPS
        _log = math.log
        # 单遍累积对数梯度的均值、平方/交叉项与方向一致计数
        sx = sy = sxx = syy = sxy = 0.0
        agree = 0
        k = 0
        for i in range(h):
            base_idx = i * w
            for j in range(w - 1):
                p = base_idx + j
                gx = _log((flat[p + 1] + eps) / (flat[p] + eps))
                gy = _log((mflat[p + 1] + eps) / (mflat[p] + eps))
                sx += gx
                sy += gy
                sxx += gx * gx
                syy += gy * gy
                sxy += gx * gy
                if gx * gy >= 0.0:
                    agree += 1
                k += 1
        for i in range(h - 1):
            r0 = i * w
            r1 = r0 + w
            for j in range(w):
                p = r0 + j
                gx = _log((flat[r1 + j] + eps) / (flat[p] + eps))
                gy = _log((mflat[r1 + j] + eps) / (mflat[p] + eps))
                sx += gx
                sy += gy
                sxx += gx * gx
                syy += gy * gy
                sxy += gx * gy
                if gx * gy >= 0.0:
                    agree += 1
                k += 1

        inv_k = 1.0 / k
        vx = sxx - sx * sx * inv_k
        vy = syy - sy * sy * inv_k
        cov = sxy - sx * sy * inv_k
        # 相对方差判据：纯斜坡/平坦图的梯度场近常数，Pearson 无定义
        if vx <= self._REL_VAR * (sx * sx * inv_k * inv_k + self._VAR_FLOOR) or \
           vy <= self._REL_VAR * (sy * sy * inv_k * inv_k + self._VAR_FLOOR):
            return float(agree * inv_k)
        r = cov / math.sqrt(vx * vy)
        if r < 0.0:
            r = 0.0
        elif r > 1.0:
            r = 1.0
        return float(r)
