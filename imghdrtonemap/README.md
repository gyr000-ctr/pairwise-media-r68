# imghdrtonemap

## 题面（可直接粘贴）

HDR 色调映射（局部算子 + 保色相）。约束：压缩曲线单调且映射到 [0,1]（≤1e-12）；色相在 Lab 空间保持（Δh ≤2 度）；局部对比度保持率 ≥80%（与原图梯度相关）；曝光参数线性作用；100 万像素不超过 800 ms；非法曝光可区分报错。 工作目录为仓库内的 imghdrtonemap/。 验收：cd imghdrtonemap && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghdrtonemap && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
