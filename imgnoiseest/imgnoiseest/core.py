"""imgnoiseest 核心 API（初始未实现，仅标准库）。"""


class NoiseEst:
    def __init__(self, block):
        """构造"""
        raise NotImplementedError

    def sigma(self, image):
        """噪声估计"""
        raise NotImplementedError

    def blocks(self, image):
        """分块估计"""
        raise NotImplementedError
