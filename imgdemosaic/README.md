# imgdemosaic

## 题面（可直接粘贴）

Bayer 去马赛克（双线性 + 色差恒定）。约束：RGGB 通道分离与解析坐标一致（≤1e-12）；双线性重建与逐通道参考 ≤1e-12；色差恒定法重建后 R-G 与 B-G 的方差小于双线性（可测）；往返（mosaic→demosaic）对常量图无损（≤1e-12）；100 万像素不超过 800 ms；非法模式可区分报错。 工作目录为仓库内的 imgdemosaic/。 验收：cd imgdemosaic && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgdemosaic && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
