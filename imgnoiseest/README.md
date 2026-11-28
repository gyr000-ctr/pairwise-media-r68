# imgnoiseest

## 题面（可直接粘贴）

噪声水平估计（中值绝对偏差）。约束：用高频残差的 MAD 估计 sigma 且与解析式 ≤1e-9；估计值对纯信号（无边）接近 0（≤0.01）；对叠加高斯噪声的估计误差 ≤10%；必须按块估计并取中位数（鲁棒）；100 万像素不超过 700 ms；非法块尺寸可区分报错。 工作目录为仓库内的 imgnoiseest/。 验收：cd imgnoiseest && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgnoiseest && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
