# imglayermask

## 题面（可直接粘贴）

图层遮罩（软边 + 收缩）。约束：遮罩腐蚀/膨胀半径与距离变换一致（≤1e-9）；软边宽度与解析过渡一致（≤1e-6）且权重和为 1（≤1e-12）；遮罩与反遮罩之和为 1（≤1e-12）；100 万像素不超过 700 ms；非法半径可区分报错。 工作目录为仓库内的 imglayermask/。 验收：cd imglayermask && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imglayermask && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
