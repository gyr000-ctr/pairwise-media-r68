"""imgdetail 核心 API（初始未实现，仅标准库）。"""


class Detail:
    def __init__(self, radius, sigma):
        """构造"""
        raise NotImplementedError

    def low(self, image):
        """低频"""
        raise NotImplementedError

    def high(self, image):
        """高频"""
        raise NotImplementedError

    def recombine(self, low, high):
        """合并"""
        raise NotImplementedError
