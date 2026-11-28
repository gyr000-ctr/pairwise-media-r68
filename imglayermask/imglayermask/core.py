"""imglayermask 核心 API（初始未实现，仅标准库）。"""


class LayerMask:
    def __init__(self, radius, feather):
        """构造"""
        raise NotImplementedError

    def shrink(self, mask, r):
        """收缩"""
        raise NotImplementedError

    def soft(self, mask):
        """软边"""
        raise NotImplementedError
