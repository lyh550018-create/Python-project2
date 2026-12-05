# Python-project2 小项目二

用 Matplotlib 把已经拟合好的分类器画到 Iris 数据集上：二维的决策区域和物种概率，三维的决策平面和概率分布，外加一个用 301 组保存参数做的训练过程回放。不训练模型——数据划分、标准化、拟合都在课程提供的 main.py 里，本次作业的代码只负责画图。

## 代码结构

流程：main.py 准备数据、拟合两个三分类器和一个二元分类器，在探针网格上预测，再把结果交给 tasks.py 画图；学习回放另走 learning_replay.py。

目录树：

```text
Python-project2/
├── main.py                # 课程提供的流水线（划分、标准化、模型、探针预测），调用 tasks.py 并保存图片
├── tasks.py               # 本次作业的代码：四个绘图函数 + 一个回放钩子
├── learning_replay.py     # 任务四拓展：读保存的状态回放训练过程，输出组图和 GIF
├── requirements.txt       # 依赖清单
├── data/                  # learning_states.npz（301 组 W、b）、learning_history.csv（301 轮准确率）
├── outputs/               # 运行生成的图：六张任务图 + 回放组图和动画
├── report/                # 实验报告 PDF 和 LaTeX 源
└── task-sources/          # 讲义 PDF，运行不需要
```

tasks.py 里按函数分：

- plot_regions：任务一，contourf 画离散决策区域（分箱 [-0.5,0.5,1.5,2.5]），上面叠 150 朵实测花。逻辑回归、随机森林各出一张。
- plot_probabilities：任务一，每个物种一块概率面板，固定 0–1 色标，各配 colorbar。
- plot_boundary_3d：任务二，由 s=0 解出 x4 = −(w2x2+w3x3+b)/w4 画平面，叠 100 朵观测花。
- plot_probability_3d：任务三，1815 个三维探针按 P(virginica) 固定 0–1 色阶着色。
- draw_frame：任务四的钩子，用一组保存的 (W, b) 画单帧预测区域。

## 依赖清单

见 requirements.txt，只有 numpy、matplotlib、scikit-learn、Pillow 四个。

## 数据

Iris 由 scikit-learn 自带，不需要下载。data/ 里的两个文件随课程提供：learning_states.npz 的 weights 形状 (301,2,3)、biases 形状 (301,3)，输入是标准化后的花瓣长、花瓣宽（顺序 [length, width]）；learning_history.csv 有 301 行，epoch 0–300。

## 运行

在仓库根目录执行：

```bash
python main.py              # 生成六张任务图
python main.py --completed  # 完成度检查，有函数没实现时退出码为 1
python learning_replay.py   # 拓展：回放组图 + GIF
```

实验报告在 report/项目二-实验报告.pdf。
