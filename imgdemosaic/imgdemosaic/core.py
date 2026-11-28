"""imgdemosaic 核心 API（初始未实现，仅标准库）。"""


class Demosaic:
    def __init__(self, pattern):
        """构造"""
        raise NotImplementedError

    def mosaic(self, rgb):
        """转 Bayer"""
        raise NotImplementedError

    def demosaic(self, bayer):
        """重建"""
        raise NotImplementedError
