# 小项目二 · 分类器可视化

深圳大学「Python 程序设计」课程小项目二：用 Matplotlib 把已经拟合好的分类器画到 Iris 数据集的特征平面上。数据划分、标准化、模型训练和探针预测都由课程提供的 `main.py` 完成，本仓库实现四个绘图任务和一个自选拓展（301 组保存参数的学习过程回放）。

实验报告：[report/项目二-实验报告.pdf](report/项目二-实验报告.pdf)，LaTeX 源文件在同目录。

## 目录结构

```text
Python-project2/
├── main.py                    # 课程提供：数据划分、标准化、模型拟合、探针预测，调用 tasks.py 并保存图片
├── tasks.py                   # 四个绘图任务 + 任务四的回放钩子
├── learning_replay.py         # 任务四拓展：回放 301 组保存参数，输出组图和 GIF
├── requirements.txt           # 依赖清单
├── data/
│   ├── learning_states.npz    # 301 组 (W, b)：W 形状 (301,2,3)，b 形状 (301,3)
│   └── learning_history.csv   # 301 行，每行一个 epoch 的训练/验证准确率
├── outputs/                   # 运行生成的 6 张任务图 + 拓展组图与动画
├── report/                    # 实验报告（PDF + LaTeX 源）
├── task-sources/              # 讲义 PDF（运行不需要）
└── README.md
```

## 环境与依赖

- Python 3.13（实测 3.13.14）
- numpy 2.5.0、matplotlib 3.11.0、scikit-learn 1.9.1、Pillow 12.2.0，版本约束见 `requirements.txt`
- Iris 数据由 scikit-learn 自带，无需另外下载；`data/` 下的两个文件随课程材料提供

安装依赖：

```bash
python -m pip install -r requirements.txt

# 网络慢时可走阿里云镜像
python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

## 运行

```bash
python main.py              # 生成六个任务图，控制台打印两个验证准确率
python main.py --completed  # 完成度检查：有绘图函数未实现时以退出码 1 失败
python learning_replay.py   # 任务四拓展：learning_replay.png + learning_replay.gif
```

`main.py` 使用 Agg 后端，无图形界面的环境也能运行。全部随机性只有两处（训练/验证划分、随机森林），都由 `random_state=42` 固定。

## 四个任务与实现

**任务一 · 二维决策区域与概率**（花瓣长 x3、花瓣宽 x4，105 行训练 / 45 行验证）

- `plot_regions(ax, xx, yy, region, X, y)`：`contourf` 填充离散预测区域，分箱边界 `[-0.5, 0.5, 1.5, 2.5]` 对应三个物种三种颜色，上面叠 150 朵实测花。逻辑回归、随机森林各调用一次。
- `plot_probabilities(axes, xx, yy, probabilities, class_names)`：每个物种一块概率面板，三块共用固定 0–1 色标（21 级），各配一个标注 P(物种) 的 colorbar。

**任务二 · 三维决策平面**（萼片宽 x2、花瓣长 x3、花瓣宽 x4，100 朵非 setosa）

- `plot_boundary_3d(ax, model, X, y)`：由决策方程 s = 0 解出 x₄ = −(w₂x₂ + w₃x₃ + b) / w₄，在 (x2, x3) 网格上求出平面，`plot_surface` 画半透明灰面，叠 100 朵观测花。注意二元模型在原始厘米上训练，不做标准化。

**任务三 · 三维概率视图**

- `plot_probability_3d(ax, model, X, y)`：在三个特征范围内取 11×15×11 = 1815 个探针，按 P(virginica) 以固定 0–1 色阶着色。二元模型的 `classes_` 是 [1,2]，P(virginica) 在第二列，取列序号不要写反。

**任务四 · 拓展：学习过程回放**

- `draw_frame(ax, state, grid, shape, X, y)`：用一组保存的 (W, b) 画单帧预测区域，供回放脚本调用。
- `learning_replay.py`：探针网格与任务一相同，先标准化再算 ZW + b，取 argmax 得区域；抽 0/5/20/60/150/300 六个 epoch 拼成组图并画准确率曲线，另导出 301 帧 GIF。用保存状态重算的准确率与历史 CSV 抽查点完全一致（epoch 0/15/300：训练 0.2667/0.7048/0.9714，验证 0.2667/0.6889/0.9111）。

## 输出清单

| 文件 | 内容 |
|---|---|
| `outputs/logistic_regions.png`、`outputs/forest_regions.png` | 任务一：两个分类器的决策区域 |
| `outputs/logistic_probabilities.png`、`outputs/forest_probabilities.png` | 任务一：两个分类器的物种概率面板 |
| `outputs/boundary_3d.png` | 任务二：0.5 决策平面与观测花 |
| `outputs/probability_3d.png` | 任务三：三维概率探针 |
| `outputs/learning_replay.png`、`outputs/learning_replay.gif` | 任务四：学习回放组图与 301 帧动画 |

## 数据文件说明

- `learning_states.npz`：`weights` 形状 (301, 2, 3)、`biases` 形状 (301, 3)，每个 epoch 一组线性 softmax 参数。输入是标准化后的花瓣长、花瓣宽（顺序 `[length, width]`），标准化器为 `main.py` 同一划分（random_state=42）在训练行上拟合的 StandardScaler。
- `learning_history.csv`：列 `epoch, train_accuracy, val_accuracy`，共 301 行（epoch 0–300）。
