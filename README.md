# 手写Transformer模型 - 使用指南

这是一个从零开始手写的Transformer语言模型实现，用于教学和学习目的。

## 📁 项目结构

```
手写一个transformer模型/
├── wm_model.py           # 主程序文件（包含模型定义和训练/测试代码）
├── saved_models/         # 保存训练好的模型（运行训练后自动创建）
│   ├── transformer_model.pth   # 模型权重文件
│   └── vocab.json              # 词汇表文件
└── README.md            # 本文件
```

## 🚀 快速开始

### 1. 训练模型

运行以下命令训练模型：

```bash
# 方式1：默认训练模式
python wm_model.py

# 方式2：显式指定训练模式
python wm_model.py train
```

**训练过程：**
- 模型会学习生成 "Hello World!" 文本
- 训练100个epoch，每20个epoch显示一次进度
- 训练完成后自动保存模型到 `saved_models/` 目录
- 训练结束时会进行一次测试生成

**预期输出：**
```
============================================================
模式：训练
============================================================

开始训练微型Transformer模型...
目标文本: Hello World!
--------------------------------------------------
Epoch  20 | Loss: 0.2315 | 生成: Hello World![EOS]
Epoch  40 | Loss: 0.0616 | 生成: Hello World![EOS]
Epoch  60 | Loss: 0.0267 | 生成: Hello World![EOS]
Epoch  80 | Loss: 0.0156 | 生成: Hello World![EOS]
Epoch 100 | Loss: 0.0116 | 生成: Hello World![EOS]
--------------------------------------------------
训练完成!

模型已保存到: saved_models/transformer_model.pth
词汇表已保存到: saved_models/vocab.json
```

### 2. 测试模型

训练完成后，可以单独运行测试：

```bash
python wm_model.py test
```

**测试过程：**
- 从 `saved_models/` 目录加载已保存的模型
- 使用自回归方式生成文本
- 逐步显示生成过程

**预期输出：**
```
============================================================
模式：测试
============================================================

✓ 词汇表已加载，包含 12 个token
✓ 模型配置已加载
✓ 模型权重已加载

开始生成文本...

生成过程（逐步显示）:
起始: [SOS] H e l l o   W o r l d ! [EOS]

------------------------------------------------------------
最终生成的文本: Hello World!
------------------------------------------------------------
```

## 🏗️ 模型架构

### 核心组件

1. **Attention（多头自注意力）**
   - 实现标准的缩放点积注意力
   - 支持多头机制
   - 支持因果mask

2. **FeedForward（前馈网络）**
   - 两层全连接网络
   - 使用ReLU激活函数
   - 先升维再降维

3. **TransformerBlock（编码器块）**
   - 多头注意力 + 残差连接 + 层归一化
   - 前馈网络 + 残差连接 + 层归一化

4. **TinyTransformer（完整模型）**
   - 词嵌入层
   - 正弦/余弦位置编码
   - 多层Transformer块堆叠
   - 输出投影层

### 模型配置

```python
vocab_size = 12      # 词汇表大小
d_model = 64         # 隐藏层维度
n_heads = 2          # 注意力头数
n_layers = 2         # Transformer层数
max_len = 100        # 最大序列长度
```

## 📝 代码特点

- ✅ **详细注释**：每个函数和关键步骤都有详细的中文注释
- ✅ **教学导向**：代码结构清晰，适合学习Transformer原理
- ✅ **完整实现**：包含训练、保存、加载、测试全流程
- ✅ **因果mask**：支持真正的自回归生成
- ✅ **设备兼容**：自动适配CPU/GPU

## 🔧 依赖环境

```bash
# Python 3.7+
# PyTorch 2.0+

# 安装依赖
pip install torch
```

## 📚 学习要点

### 1. 注意力机制
- 理解Q、K、V的作用
- 缩放点积注意力的计算过程
- 多头注意力的实现

### 2. 位置编码
- 正弦/余弦位置编码的数学原理
- 为什么需要位置编码

### 3. 因果mask
- 自回归生成中的作用
- 如何防止信息泄露

### 4. 残差连接和层归一化
- 为什么需要残差连接
- 层归一化的作用

### 5. 自回归生成
- Teacher Forcing训练
- 贪婪解码生成

## 🎯 扩展建议

1. **增加训练数据**
   - 扩展词汇表
   - 训练更复杂的文本

2. **改进生成策略**
   - 实现采样解码（temperature sampling）
   - 实现beam search
   - 实现top-k/top-p采样

3. **模型优化**
   - 添加Dropout防止过拟合
   - 使用学习率调度器
   - 实现梯度裁剪

4. **功能扩展**
   - 支持批量训练
   - 添加验证集评估
   - 实现checkpoint保存

## 📖 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer原始论文
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - 可视化教程
- [PyTorch官方文档](https://pytorch.org/docs/stable/index.html)

## 📄 许可

本项目仅用于教学和学习目的。

---

**作者**: Yun.zhang  
**日期**: 2025/12/24

