"""imglayermask 核心 API（仅标准库）。

图层遮罩：二值遮罩的欧氏收缩（腐蚀）与解析软边，以及反遮罩。

约定
----
* 遮罩为 ``list[list[float]]``，非空、矩形；按 0.5 阈值二值化。
* “边界像素”指 4 邻域内存在异类像素的像素（即边界层）。距离变换给出
  每个像素到最近边界像素的欧氏距离，因此边界层距离为 0，向遮罩内外
  两侧对称增长。图像之外不参与比较，图像边框本身不构成边界；完全
  均匀（全前景或全背景）的遮罩没有边界，其距离为 +inf。
* 采用精确的欧氏平方距离变换（非棋盘/倒角），距离以像素中心计算。
* 收缩（腐蚀）半径 ``r``：保留前景中距离 >= r 的像素；单位半径恰为
  一层边界，故整数 r 等价于 4 邻域迭代 r 次的二值腐蚀。
  ``r == 0`` 返回二值化结果。
* 膨胀为腐蚀的对偶：背景像素距离 < r 时并入前景（r 为整数时恰好扩张
  r 层）；等价于 ``complement(shrink(complement(mask), r))``。
* 软边：alpha = clamp(0.5 + s * d / feather)，s 为前景 +1 / 背景 -1，
  d 为到最近边界像素的距离（与 ``shrink`` 同一距离场，边界层 d=0）。
  过渡带关于边界对称、宽度为 feather，且 alpha 与 (1 - alpha) 严格互补。
* 反遮罩：逐元素 ``1 - v``，故遮罩与反遮罩之和严格为 1。
"""

import math

__all__ = [
    "LayerMask",
    "LayerMaskError",
    "RadiusError",
    "FeatherError",
    "MaskError",
]

_INF = float("inf")
# 无法抵达（某方向没有种子）时 1 维距离使用的有限哨兵：
# 足够大，使任何真实像素距离都严格更小，同时避免 inf 参与抛物线求交。
_FAR = 1e30
# 结果中超过该值即视为不可达（+inf）。
_FAR_CUT = 1e20
# 小于该值的“距离”视为 0（仅用于消除浮点噪声；我们的距离平方均为
# 精确整数，实际不会触发）。
_ZERO_EPS = 1e-12


class LayerMaskError(ValueError):
    """遮罩相关非法参数的基类（仍是 ValueError，便于捕获）。"""


class RadiusError(LayerMaskError):
    """非法收缩/膨胀半径。"""


class FeatherError(LayerMaskError):
    """非法软边宽度。"""


class MaskError(LayerMaskError):
    """非法遮罩数据。"""


def _check_radius(value):
    """校验半径：必须是有限实数且 > 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RadiusError("radius must be a real number, got %r" % (value,))
    try:
        r = float(value)
    except (TypeError, ValueError):  # pragma: no cover - 类型已校验
        raise RadiusError("radius must be a real number, got %r" % (value,))
    if not math.isfinite(r) or r <= 0.0:
        raise RadiusError(
            "radius must be finite and > 0, got %r" % (value,)
        )
    return r


def _check_feather(value):
    """校验软边宽度：必须是有限实数且 >= 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatherError("feather must be a real number, got %r" % (value,))
    try:
        f = float(value)
    except (TypeError, ValueError):  # pragma: no cover - 类型已校验
        raise FeatherError("feather must be a real number, got %r" % (value,))
    if not math.isfinite(f) or f < 0.0:
        raise FeatherError(
            "feather must be finite and >= 0, got %r" % (value,)
        )
    return f


def _check_shrink_radius(value):
    """校验 shrink 的半径：有限实数且 >= 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RadiusError("shrink radius must be a real number, got %r" % (value,))
    r = float(value)
    if not math.isfinite(r) or r < 0.0:
        raise RadiusError(
            "shrink radius must be finite and >= 0, got %r" % (value,)
        )
    return r


def _binarize(mask):
    """校验遮罩并二值化，返回 ``list[list[int]]``（0/1）。

    非法输入（非矩形、空、非数值、NaN/inf）抛出 :class:`MaskError`。
    不修改调用者数据。
    """
    if isinstance(mask, (str, bytes)) or not isinstance(mask, (list, tuple)):
        raise MaskError("mask must be a non-empty rectangular list of rows")
    if len(mask) == 0:
        raise MaskError("mask must be non-empty")
    bits = []
    width = -1
    inf = _INF
    for row in mask:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise MaskError("each mask row must be a list of numbers")
        n = len(row)
        if width < 0:
            if n == 0:
                raise MaskError("mask rows must be non-empty")
            width = n
        elif n != width:
            raise MaskError("mask must be rectangular")
        out = []
        append = out.append
        for v in row:
            tv = type(v)
            if tv is float:
                if v != v or v == inf or v == -inf:
                    raise MaskError("mask contains NaN or infinity")
                append(1 if v >= 0.5 else 0)
            elif tv is int:
                append(1 if v >= 1 else 0)
            else:
                # bool / 其他数值类型（Decimal 等）走通用路径。
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    raise MaskError(
                        "mask values must be numbers, got %r" % (v,)
                    ) from None
                if f != f or f == inf or f == -inf:
                    raise MaskError("mask contains NaN or infinity")
                append(1 if f >= 0.5 else 0)
        bits.append(out)
    return bits


def _edt1d(f):
    """一维平方欧氏距离变换（Felzenszwalb-Huttenlocher 下包络法）。

    ``f[q]`` 为第 q 列的初始代价（0 或 _FAR），返回
    ``d[q] = min_p (f[p] + (q-p)^2)``；不可达时为 +inf。
    """
    n = len(f)
    if n == 1:
        v0 = f[0]
        return [_INF if v0 > _FAR_CUT else v0]
    # 预加下标平方，减少循环内乘法。
    fq = [fi + i * i for i, fi in enumerate(f)]
    v = [0] * n
    z = [0.0] * (n + 1)
    z[0] = -_FAR
    z[1] = _FAR
    k = 0
    for q in range(1, n):
        q2 = fq[q]
        vk = v[k]
        s = (q2 - fq[vk]) / (2 * (q - vk))
        while s <= z[k]:
            k -= 1
            vk = v[k]
            s = (q2 - fq[vk]) / (2 * (q - vk))
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = _FAR
    out = [0.0] * n
    k = 0
    zk = z[1]
    for q in range(n):
        while zk <= q:
            k += 1
            zk = z[k + 1]
        vk = v[k]
        dq = q - vk
        val = dq * dq + f[vk]
        out[q] = _INF if val > _FAR_CUT else val
    return out


def _boundary_rows(bits):
    """把 0/1 遮罩转成“边界行”列表（每行一个 bytes，元素为 0/1）。

    边界像素：4 邻域内存在取值不同的像素。图像外不参与比较（图像
    边框本身不构成边界）。逐行用大整数按位异或一次算完整行的边界，
    比逐像素判断快一个数量级，且结果完全精确。
    """
    h = len(bits)
    w = len(bits[0])
    row_bits = [int.from_bytes(bytes(row), "big") for row in bits]
    full = (1 << (8 * w)) - 1
    # 行内水平差分：d 的元素 x 表示 b[x] != b[x+1]；再左移一位把
    # 差异同时记到左右两个像素上。
    keep = (1 << (8 * (w - 1))) - 1 if w > 1 else 0
    horiz = []
    for rb in row_bits:
        d = (rb ^ (rb >> 8)) & keep
        horiz.append((d | (d << 8)) & full)
    # 垂直差分：与上一行不同则两行对应像素都是边界。
    vert = [0] * h
    for y in range(1, h):
        vert[y] = row_bits[y] ^ row_bits[y - 1]
    bound = []
    for y in range(h):
        v = vert[y]
        if y + 1 < h:
            v |= vert[y + 1]
        bound.append((horiz[y] | v).to_bytes(w, "big"))
    return bound


def _boundary_sqdist(bits):
    """返回每个像素到最近边界像素的平方距离（float；无边界则 +inf）。

    边界像素：4 邻域内存在取值不同的像素（图像放大视为对象延续，
    因此图像边框不算边界）。
    """
    h = len(bits)
    w = len(bits[0])
    bound = _boundary_rows(bits)
    # 垂直方向：先求每列到最近边界像素的一维距离（上、下各扫描一次）。
    big = _FAR
    vcols = []
    for col in zip(*bound):
        vl = [big] * h
        last = -1
        for y in range(h):
            if col[y]:
                vl[y] = 0.0
                last = y
            elif last >= 0:
                dy = y - last
                vl[y] = float(dy * dy)
        last = -1
        for y in range(h - 1, -1, -1):
            if col[y]:
                last = y
            elif last >= 0:
                dy = last - y
                d2 = dy * dy
                if d2 < vl[y]:
                    vl[y] = float(d2)
        vcols.append(vl)
    # 水平方向：对每行（此处按转置后的列取得同一 y 的所有 x）做一次
    # 一维抛物线下包络，即精确的平方欧氏距离变换。
    return [_edt1d(row) for row in zip(*vcols)]


def _binary_out(bits):
    return [[1.0 if b else 0.0 for b in row] for row in bits]


class LayerMask:
    """图层遮罩：软边 + 收缩。"""

    __slots__ = ("radius", "feather")

    def __init__(self, radius, feather):
        """构造。

        ``radius``：默认收缩半径，有限实数且 > 0。
        ``feather``：软边宽度（像素），有限实数且 >= 0。
        """
        self.radius = _check_radius(radius)
        self.feather = _check_feather(feather)

    def shrink(self, mask, r):
        """按半径 ``r`` 腐蚀遮罩（欧氏距离变换阈值）。

        采用 4 邻域边界层的欧氏距离：保留到最近边界像素距离 >= ``r``
        的前景像素；``r == 0`` 时返回二值化后的遮罩。返回新的
        ``list[list[float]]``。
        """
        r = _check_shrink_radius(r)
        bits = _binarize(mask)
        if r == 0.0:
            return _binary_out(bits)
        d2 = _boundary_sqdist(bits)
        r2 = r * r
        out = []
        for y, row in enumerate(bits):
            d2row = d2[y]
            orow = [0.0] * len(row)
            for x, b in enumerate(row):
                if b:
                    v = d2row[x]
                    if v >= r2 - _ZERO_EPS:
                        orow[x] = 1.0
            out.append(orow)
        return out

    def soft(self, mask):
        """生成软边遮罩（线性解析过渡，关于边界对称）。

        alpha = clamp(0.5 + s * d / feather)，其中前景 s=+1、背景 s=-1，
        d 为到最近边界像素的距离（与 ``shrink`` 的约定一致，边界处
        d=0，故边界两侧 alpha 分别为 0.5±d/feather，严格互补）。
        ``feather == 0`` 时退化为二值遮罩。过渡带宽度为 ``feather``，
        且 alpha 与 (1 - alpha) 严格互补。
        """
        bits = _binarize(mask)
        f = self.feather
        if f == 0.0:
            return _binary_out(bits)
        d2mat = _boundary_sqdist(bits)
        half2 = (0.5 * f) * (0.5 * f)
        inv = 1.0 / f
        sqrt = math.sqrt
        out = []
        for y, row in enumerate(bits):
            d2row = d2mat[y]
            orow = [0.0] * len(row)
            for x, b in enumerate(row):
                d2 = d2row[x]
                if d2 >= half2:
                    # 达到/超过半宽：完全实心或完全透明，无需开方。
                    orow[x] = 1.0 if b else 0.0
                    continue
                d = sqrt(d2) if d2 > 0.0 else 0.0
                if b:
                    a = 0.5 + d * inv
                    if a > 1.0:
                        a = 1.0
                else:
                    a = 0.5 - d * inv
                    if a < 0.0:
                        a = 0.0
                orow[x] = a
            out.append(orow)
        return out

    def complement(self, mask):
        """反遮罩：逐元素 ``1 - v``（与遮罩之和严格为 1）。"""
        vals = _binarize_values(mask)
        return [[1.0 - v for v in row] for row in vals]

    def dilate(self, mask, r):
        """按半径 ``r`` 膨胀遮罩（腐蚀的对偶）。

        采用 4 邻域边界层的欧氏距离：背景像素到最近边界像素距离 < ``r``
        时并入前景（原始前景始终保留）。``r == 0`` 返回二值化结果。
        等价于 ``complement(shrink(complement(mask), r))``。
        """
        r = _check_shrink_radius(r)
        if r == 0.0:
            return _binary_out(_binarize(mask))
        bits = _binarize(mask)
        # 对背景做腐蚀再取反，即得膨胀（含原始前景）。
        inv = [[1 - b for b in row] for row in bits]
        return self.complement(self.shrink(inv, r))

    # 腐蚀与 shrink 同义，便于按形态学术语调用。
    erode = shrink

    def __repr__(self):  # pragma: no cover - 便于调试
        return "LayerMask(radius=%r, feather=%r)" % (self.radius, self.feather)


def _binarize_values(mask):
    """校验并返回遮罩的浮点副本（不二值化，保留原始数值）。"""
    if isinstance(mask, (str, bytes)) or not isinstance(mask, (list, tuple)):
        raise MaskError("mask must be a non-empty rectangular list of rows")
    if len(mask) == 0:
        raise MaskError("mask must be non-empty")
    rows = []
    width = -1
    inf = _INF
    for row in mask:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise MaskError("each mask row must be a list of numbers")
        n = len(row)
        if width < 0:
            if n == 0:
                raise MaskError("mask rows must be non-empty")
            width = n
        elif n != width:
            raise MaskError("mask must be rectangular")
        out = []
        append = out.append
        for v in row:
            tv = type(v)
            if tv is float:
                f = v
            elif tv is int:
                f = float(v)
            else:
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    raise MaskError(
                        "mask values must be numbers, got %r" % (v,)
                    ) from None
            if f != f or f == inf or f == -inf:
                raise MaskError("mask contains NaN or infinity")
            append(f)
        rows.append(out)
    return rows
