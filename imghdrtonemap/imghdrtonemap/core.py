"""imghdrtonemap 核心 API（初始未实现，仅标准库）。"""


class HdrTone:
    def __init__(self, exposure, contrast):
        """构造"""
        raise NotImplementedError

    def curve(self, x):
        """压缩曲线"""
        raise NotImplementedError

    def apply(self, rgb):
        """映射"""
        raise NotImplementedError
