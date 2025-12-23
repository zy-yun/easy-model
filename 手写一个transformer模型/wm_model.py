import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import os

"""
@Time: 2025/12/24 08:05
@Author: Yun.zhang
@File: wm_model.py
@Description: 手写一个简单的Transformer模型
"""
# ============================================================================
# 1. 多头自注意力机制 (Multi-Head Self-Attention)
# ============================================================================
class Attention(nn.Module):
    """
    多头自注意力机制实现

    核心思想：
    - 将输入通过Q、K、V三个线性变换得到Query、Key、Value
    - 计算注意力分数：Attention(Q,K,V) = softmax(Q*K^T / sqrt(d_k)) * V
    - 使用多个注意力头可以让模型关注不同的特征子空间

    参数：
        d_model: 模型的隐藏层维度（例如512）
        n_heads: 注意力头的数量（例如8）
    """
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads  # 注意力头的数量
        self.d_k = d_model // n_heads  # 每个头的维度，例如512/8=64

        # 定义Q、K、V的线性变换层
        # 输入和输出都是d_model维度，内部会分成n_heads个头
        self.q_linear = nn.Linear(d_model, d_model)  # Query变换
        self.k_linear = nn.Linear(d_model, d_model)  # Key变换
        self.v_linear = nn.Linear(d_model, d_model)  # Value变换

        # 多头注意力合并后的输出变换
        self.out_linear = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        """
        前向传播

        参数：
            x: 输入张量，形状为 [batch_size, seq_len, d_model]
            mask: 可选的mask矩阵，用于屏蔽某些位置（例如padding或未来信息）
                 形状为 [batch_size, 1, seq_len, seq_len] 或 [1, 1, seq_len, seq_len]

        返回：
            注意力输出，形状为 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        # ========== 步骤1：线性变换并分头 ==========
        # 将输入通过线性层得到Q、K、V，然后重塑为多头形式
        # 原始形状: [batch_size, seq_len, d_model]
        # 目标形状: [batch_size, n_heads, seq_len, d_k]

        q = self.q_linear(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        # q: [batch_size, n_heads, seq_len, d_k]

        k = self.k_linear(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        # k: [batch_size, n_heads, seq_len, d_k]

        v = self.v_linear(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        # v: [batch_size, n_heads, seq_len, d_k]

        # ========== 步骤2：计算注意力分数 ==========
        # 计算Q和K的点积，得到注意力分数矩阵
        # scores = Q * K^T / sqrt(d_k)
        # 除以sqrt(d_k)是为了防止点积结果过大，导致softmax梯度消失
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # scores: [batch_size, n_heads, seq_len, seq_len]
        # scores[i,j,m,n] 表示第i个样本、第j个头、第m个位置对第n个位置的注意力分数

        # ========== 步骤3：应用mask（如果有） ==========
        if mask is not None:
            # 将mask为0的位置填充为一个很小的负数（-1e9）
            # 这样经过softmax后，这些位置的注意力权重接近0
            scores = scores.masked_fill(mask == 0, -1e9)

        # ========== 步骤4：Softmax归一化 ==========
        # 对最后一维（seq_len）进行softmax，得到注意力权重
        # 每一行的权重和为1
        attn_weights = F.softmax(scores, dim=-1)
        # attn_weights: [batch_size, n_heads, seq_len, seq_len]

        # ========== 步骤5：应用注意力权重到Value ==========
        # 用注意力权重对Value进行加权求和
        context = torch.matmul(attn_weights, v)
        # context: [batch_size, n_heads, seq_len, d_k]

        # ========== 步骤6：合并多头 ==========
        # 将多个头的结果拼接起来
        # [batch_size, n_heads, seq_len, d_k] -> [batch_size, seq_len, n_heads, d_k]
        context = context.transpose(1, 2).contiguous()
        # 然后展平为 [batch_size, seq_len, d_model]
        context = context.view(batch_size, seq_len, d_model)

        # ========== 步骤7：输出线性变换 ==========
        # 通过最后的线性层进行变换
        return self.out_linear(context)


# ============================================================================
# 2. 前馈神经网络 (Feed-Forward Network)
# ============================================================================
class FeedForward(nn.Module):
    """
    位置前馈神经网络（Position-wise Feed-Forward Network）

    核心思想：
    - 对每个位置独立地应用相同的两层全连接网络
    - 先升维（d_model -> d_ff），再降维（d_ff -> d_model）
    - 中间使用ReLU激活函数引入非线性

    公式：FFN(x) = ReLU(x*W1 + b1)*W2 + b2

    参数：
        d_model: 输入和输出的维度（例如512）
        d_ff: 中间层的维度，通常是d_model的4倍（例如2048）
    """
    def __init__(self, d_model, d_ff=2048):
        super().__init__()
        # 第一层：升维，将d_model维度扩展到d_ff维度
        self.linear1 = nn.Linear(d_model, d_ff)

        # 第二层：降维，将d_ff维度压缩回d_model维度
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        """
        前向传播

        参数：
            x: 输入张量，形状为 [batch_size, seq_len, d_model]

        返回：
            输出张量，形状为 [batch_size, seq_len, d_model]

        处理流程：
            1. 通过第一层线性变换升维: [batch_size, seq_len, d_model] -> [batch_size, seq_len, d_ff]
            2. 应用ReLU激活函数，引入非线性
            3. 通过第二层线性变换降维: [batch_size, seq_len, d_ff] -> [batch_size, seq_len, d_model]
        """
        return self.linear2(F.relu(self.linear1(x)))


# ============================================================================
# 3. Transformer编码器块 (Transformer Encoder Block)
# ============================================================================
class TransformerBlock(nn.Module):
    """
    Transformer编码器的基本构建块

    核心组件：
    1. 多头自注意力层（Multi-Head Self-Attention）
    2. 前馈神经网络（Feed-Forward Network）
    3. 两个层归一化（Layer Normalization）
    4. 两个残差连接（Residual Connection）

    结构：
        输入 x
          ↓
        [多头注意力] → 残差连接 → 层归一化
          ↓
        [前馈网络] → 残差连接 → 层归一化
          ↓
        输出

    参数：
        d_model: 模型的隐藏层维度
        n_heads: 注意力头的数量
    """
    def __init__(self, d_model, n_heads):
        super().__init__()
        # 多头自注意力层
        self.attention = Attention(d_model, n_heads)

        # 第一个层归一化（用于注意力层之后）
        self.norm1 = nn.LayerNorm(d_model)

        # 前馈神经网络
        self.feed_forward = FeedForward(d_model)

        # 第二个层归一化（用于前馈网络之后）
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        """
        前向传播

        参数：
            x: 输入张量，形状为 [batch_size, seq_len, d_model]
            mask: 可选的mask矩阵，用于注意力层

        返回：
            输出张量，形状为 [batch_size, seq_len, d_model]

        处理流程：
            1. 多头注意力 + 残差连接 + 层归一化
            2. 前馈网络 + 残差连接 + 层归一化
        """
        # ========== 子层1：多头自注意力 ==========
        # 计算注意力输出
        attn_output = self.attention(x, mask)

        # 残差连接：将输入x与注意力输出相加
        # 层归一化：对相加后的结果进行归一化
        # 这种"Add & Norm"操作有助于训练深层网络
        x = self.norm1(x + attn_output)

        # ========== 子层2：前馈神经网络 ==========
        # 计算前馈网络输出
        ff_output = self.feed_forward(x)

        # 再次进行残差连接和层归一化
        x = self.norm2(x + ff_output)

        return x


# ============================================================================
# 4. 完整的Transformer语言模型（因果自回归模型）
# ============================================================================
class TinyTransformer(nn.Module):
    """
    基于Transformer的因果语言模型（类似GPT架构）

    核心特点：
    1. 使用因果mask（causal mask）防止模型看到未来的token
    2. 支持自回归生成（autoregressive generation）
    3. 使用位置编码来捕捉序列中的位置信息

    模型结构：
        输入token序列
          ↓
        [词嵌入层] - 将token ID转换为向量
          ↓
        [位置编码] - 添加位置信息
          ↓
        [Transformer块 × N层] - 多层编码器堆叠
          ↓
        [输出层] - 映射到词汇表大小
          ↓
        输出logits（每个位置预测下一个token的概率分布）

    参数：
        vocab_size: 词汇表大小
        d_model: 模型的隐藏层维度（默认128）
        n_heads: 注意力头的数量（默认4）
        n_layers: Transformer块的层数（默认2）
        max_len: 支持的最大序列长度（默认100）
    """
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_len=100):
        super().__init__()
        self.d_model = d_model

        # ========== 词嵌入层 ==========
        # 将离散的token ID映射为连续的向量表示
        # 例如：token_id=5 -> [0.2, -0.1, 0.5, ..., 0.3] (d_model维向量)
        self.embedding = nn.Embedding(vocab_size, d_model)

        # ========== 位置编码 ==========
        # 使用正弦/余弦函数生成固定的位置编码
        # 注册为buffer而不是parameter，因为它不需要训练
        # 这样可以确保在模型移动到GPU/CPU时，位置编码也会自动移动
        pe = self.create_positional_encoding(max_len, d_model)
        self.register_buffer('positional_encoding', pe)

        # ========== Transformer编码器层 ==========
        # 堆叠多个Transformer块
        # 每一层都包含：多头注意力 + 前馈网络 + 残差连接 + 层归一化
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])

        # ========== 输出投影层 ==========
        # 将最后的隐藏状态映射回词汇表大小
        # 输出的logits可以通过softmax转换为概率分布
        self.fc_out = nn.Linear(d_model, vocab_size)

    def create_positional_encoding(self, max_len, d_model):
        """
        创建固定的正弦/余弦位置编码

        位置编码公式：
            PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
            PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

        其中：
            pos: 位置索引 (0, 1, 2, ...)
            i: 维度索引 (0, 1, 2, ..., d_model/2-1)

        这种设计的优点：
        1. 每个位置都有唯一的编码
        2. 相对位置关系可以通过三角函数的性质来表示
        3. 可以外推到训练时未见过的序列长度

        参数：
            max_len: 最大序列长度
            d_model: 模型维度

        返回：
            位置编码矩阵，形状为 [1, max_len, d_model]
        """
        # 初始化位置编码矩阵
        pe = torch.zeros(max_len, d_model)

        # 创建位置索引 [0, 1, 2, ..., max_len-1]
        # unsqueeze(1) 将形状从 [max_len] 变为 [max_len, 1]
        position = torch.arange(0, max_len).unsqueeze(1)

        # 创建维度缩放因子
        # 对于偶数维度使用sin，奇数维度使用cos
        # div_term = 1 / 10000^(2i/d_model) = exp(-log(10000) * 2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))

        # 偶数维度使用sin
        pe[:, 0::2] = torch.sin(position * div_term)

        # 奇数维度使用cos
        pe[:, 1::2] = torch.cos(position * div_term)

        # 添加batch维度: [max_len, d_model] -> [1, max_len, d_model]
        return pe.unsqueeze(0)

    def create_causal_mask(self, seq_len, device):
        """
        创建因果mask（下三角矩阵）

        因果mask的作用：
        - 在自回归生成中，每个位置只能看到它之前的位置，不能看到未来的位置
        - 这样可以防止信息泄露，确保模型学习正确的条件概率

        例如，对于序列长度为4的mask：
            [[1, 0, 0, 0],     位置0只能看到位置0
             [1, 1, 0, 0],     位置1可以看到位置0和1
             [1, 1, 1, 0],     位置2可以看到位置0、1和2
             [1, 1, 1, 1]]     位置3可以看到所有位置

        参数：
            seq_len: 序列长度
            device: 设备（CPU或GPU）

        返回：
            因果mask，形状为 [1, 1, seq_len, seq_len]
        """
        # torch.tril 创建下三角矩阵（lower triangular）
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))

        # 扩展维度以匹配多头注意力的形状
        # [seq_len, seq_len] -> [1, 1, seq_len, seq_len]
        # 第一个1对应batch维度，第二个1对应head维度
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, x, use_causal_mask=True):
        """
        前向传播

        参数：
            x: 输入token序列，形状为 [batch_size, seq_len]
               每个元素是一个token ID（整数）
            use_causal_mask: 是否使用因果mask（默认True）
                           训练时应该为True，某些特殊情况下可以设为False

        返回：
            输出logits，形状为 [batch_size, seq_len, vocab_size]
            对于每个位置，输出该位置预测下一个token的概率分布（未归一化）

        处理流程：
            1. 词嵌入：将token ID转换为向量
            2. 位置编码：添加位置信息
            3. Transformer层：多层编码
            4. 输出投影：映射到词汇表
        """
        batch_size, seq_len = x.shape

        # ========== 步骤1：词嵌入 + 位置编码 ==========
        # 词嵌入：[batch_size, seq_len] -> [batch_size, seq_len, d_model]
        embedded = self.embedding(x)

        # 缩放嵌入向量（原始Transformer论文中的做法）
        # 乘以sqrt(d_model)可以使嵌入向量和位置编码的量级相近
        embedded = embedded * math.sqrt(self.d_model)

        # 添加位置编码
        # positional_encoding: [1, max_len, d_model]
        # 只取前seq_len个位置的编码
        embedded = embedded + self.positional_encoding[:, :seq_len, :]

        # ========== 步骤2：创建因果mask ==========
        # 如果use_causal_mask=True，创建下三角mask
        # 否则mask=None，表示所有位置都可以互相看到
        mask = self.create_causal_mask(seq_len, x.device) if use_causal_mask else None

        # ========== 步骤3：通过多层Transformer ==========
        # 依次通过每一层Transformer块
        for layer in self.layers:
            embedded = layer(embedded, mask)

        # ========== 步骤4：输出投影 ==========
        # 将隐藏状态映射到词汇表大小
        # [batch_size, seq_len, d_model] -> [batch_size, seq_len, vocab_size]
        output = self.fc_out(embedded)

        return output


# ============================================================================
# 5. 训练示例：教模型生成"Hello World!"
# ============================================================================
def train_hello_world():
    """
    一个简单的训练示例，展示如何训练Transformer模型生成文本

    任务：
        让模型学习生成 "Hello World!" 这个字符串

    训练方式：
        使用Teacher Forcing - 在训练时给模型看完整的输入序列
        模型需要学习预测每个位置的下一个字符

    例如：
        输入: [SOS] H e l l o   W o r l d !
        目标:       H e l l o   W o r l d ! [EOS]

        模型在位置0看到[SOS]，需要预测H
        模型在位置1看到[SOS]H，需要预测e
        模型在位置2看到[SOS]He，需要预测l
        ... 以此类推
    """

    # ========== 步骤1：创建词汇表 ==========
    # 定义所有可能出现的字符及其对应的ID
    # [PAD]: 填充符（本例未使用，但通常用于批处理时对齐序列长度）
    # [SOS]: 序列开始符（Start of Sequence）
    # [EOS]: 序列结束符（End of Sequence）
    vocab = {
        '[PAD]': 0, '[SOS]': 1, '[EOS]': 2,
        'H': 3, 'e': 4, 'l': 5, 'o': 6, ' ': 7,
        'W': 8, 'r': 9, 'd': 10, '!': 11
    }
    vocab_size = len(vocab)  # 词汇表大小 = 12

    # ========== 步骤2：创建模型 ==========
    # 创建一个小型的Transformer模型
    # d_model=64: 隐藏层维度较小，适合这个简单任务
    # n_heads=2: 2个注意力头
    # n_layers=2: 2层Transformer块
    model = TinyTransformer(vocab_size, d_model=64, n_heads=2, n_layers=2)

    # ========== 步骤3：准备训练数据 ==========
    text = "Hello World!"

    # 将文本转换为token ID序列
    # 例如: "Hello" -> [3, 4, 5, 5, 6]
    tokens = [vocab[c] for c in text]

    # 创建输入和目标序列
    # 输入序列: [SOS] + "Hello World!"
    #          [1, 3, 4, 5, 5, 6, 7, 8, 6, 9, 5, 10, 11]
    # 目标序列: "Hello World!" + [EOS]
    #          [3, 4, 5, 5, 6, 7, 8, 6, 9, 5, 10, 11, 2]
    #
    # 这样，模型在每个位置i的输出应该预测目标序列的第i个token
    inputs = torch.tensor([[vocab['[SOS]']] + tokens])   # 形状: [1, 13]
    targets = torch.tensor([tokens + [vocab['[EOS]']]])  # 形状: [1, 13]

    # ========== 步骤4：设置优化器和损失函数 ==========
    # Adam优化器：自适应学习率，适合大多数深度学习任务
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 交叉熵损失：用于分类任务（这里是预测下一个token）
    # 会自动应用softmax并计算负对数似然
    criterion = nn.CrossEntropyLoss()

    print("开始训练微型Transformer模型...")
    print(f"目标文本: {text}")
    print("-" * 50)

    # ========== 步骤5：训练循环 ==========
    for epoch in range(100):
        # 清空梯度
        optimizer.zero_grad()

        # ===== 前向传播 =====
        # outputs形状: [1, 13, 12]
        # 对于每个位置，输出12个logits（对应12个可能的token）
        outputs = model(inputs)

        # ===== 计算损失 =====
        # 将outputs和targets展平以计算损失
        # outputs.view(-1, vocab_size): [1, 13, 12] -> [13, 12]
        # targets.view(-1): [1, 13] -> [13]
        #
        # 交叉熵损失会比较每个位置的预测分布和真实标签
        loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))

        # ===== 反向传播 =====
        # 计算梯度
        loss.backward()

        # 更新参数
        optimizer.step()

        # ===== 每20个epoch打印一次进度 =====
        if (epoch + 1) % 20 == 0:
            # 在验证模式下生成文本（不计算梯度）
            with torch.no_grad():
                # 获取每个位置概率最高的token
                pred = outputs.argmax(dim=-1)[0]  # 形状: [13]

                # 将token ID转换回字符
                idx_to_char = {v: k for k, v in vocab.items()}
                generated = ''.join([idx_to_char[idx.item()] for idx in pred])

            print(f"Epoch {epoch + 1:3d} | Loss: {loss.item():.4f} | 生成: {generated}")

    print("-" * 50)
    print("训练完成!")

    # ========== 步骤6：保存模型和词汇表 ==========
    # 创建保存目录
    save_dir = "saved_models"
    os.makedirs(save_dir, exist_ok=True)

    # 保存模型权重
    model_path = os.path.join(save_dir, "transformer_model.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'vocab_size': vocab_size,
            'd_model': 64,
            'n_heads': 2,
            'n_layers': 2,
            'max_len': 100
        }
    }, model_path)
    print(f"\n模型已保存到: {model_path}")

    # 保存词汇表
    vocab_path = os.path.join(save_dir, "vocab.json")
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"词汇表已保存到: {vocab_path}")

    # ========== 步骤7：测试自回归生成 ==========
    # 训练时使用Teacher Forcing（给模型看完整输入）
    # 测试时使用自回归生成（模型逐个生成token）
    print("\n测试生成:")
    with torch.no_grad():
        # 从[SOS] token开始
        input_tokens = [vocab['[SOS]']]
        generated_tokens = []

        # 自回归生成循环
        for _ in range(20):  # 最大生成20个token（防止无限循环）
            # ===== 将当前序列转换为tensor =====
            # 例如第一次迭代: [1]
            #     第二次迭代: [1, 3]
            #     第三次迭代: [1, 3, 4]
            #     ... 以此类推
            current_input = torch.tensor([input_tokens])

            # ===== 前向传播 =====
            # 模型会对整个序列进行处理
            # 但我们只关心最后一个位置的预测
            output = model(current_input)

            # ===== 获取最后一个位置的预测 =====
            # output形状: [1, seq_len, vocab_size]
            # output[0, -1, :] 是最后一个位置的logits
            # argmax找到概率最高的token ID
            next_token = output.argmax(dim=-1)[0, -1].item()

            # ===== 检查是否生成了结束符 =====
            if next_token == vocab['[EOS]']:
                break

            # ===== 将新token添加到序列中 =====
            # 添加到生成结果（用于最后显示）
            generated_tokens.append(next_token)

            # 添加到输入序列（用于下一次迭代）
            # 这样模型在下一次迭代时可以看到之前生成的所有token
            input_tokens.append(next_token)

        # ===== 转换为文本并显示 =====
        idx_to_char = {v: k for k, v in vocab.items()}
        generated_text = ''.join([idx_to_char[t] for t in generated_tokens])
        print(f"生成的文本: {generated_text}")


# ============================================================================
# 6. 独立的测试函数：加载已保存的模型进行生成
# ============================================================================
def test_model(model_dir="saved_models", prompt_text="", max_length=20):
    """
    加载已保存的模型并进行文本生成测试

    参数：
        model_dir: 模型保存的目录路径
        prompt_text: 可选的提示文本（当前示例中未使用，因为总是从[SOS]开始）
        max_length: 最大生成长度

    功能：
        1. 加载保存的模型权重和词汇表
        2. 使用自回归方式生成文本
        3. 可以多次生成不同的文本
    """

    print("=" * 60)
    print("加载已保存的模型进行测试")
    print("=" * 60)

    # ========== 步骤1：加载词汇表 ==========
    vocab_path = os.path.join(model_dir, "vocab.json")
    if not os.path.exists(vocab_path):
        print(f"错误：找不到词汇表文件 {vocab_path}")
        print("请先运行训练程序生成模型！")
        return

    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    print(f"✓ 词汇表已加载，包含 {len(vocab)} 个token")
    print(f"  词汇表: {list(vocab.keys())}")

    # ========== 步骤2：加载模型配置和权重 ==========
    model_path = os.path.join(model_dir, "transformer_model.pth")
    if not os.path.exists(model_path):
        print(f"错误：找不到模型文件 {model_path}")
        print("请先运行训练程序生成模型！")
        return

    # 加载checkpoint
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    model_config = checkpoint['model_config']

    print(f"✓ 模型配置已加载:")
    print(f"  - 词汇表大小: {model_config['vocab_size']}")
    print(f"  - 隐藏层维度: {model_config['d_model']}")
    print(f"  - 注意力头数: {model_config['n_heads']}")
    print(f"  - Transformer层数: {model_config['n_layers']}")

    # 创建模型实例
    model = TinyTransformer(
        vocab_size=model_config['vocab_size'],
        d_model=model_config['d_model'],
        n_heads=model_config['n_heads'],
        n_layers=model_config['n_layers'],
        max_len=model_config['max_len']
    )

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 设置为评估模式

    print(f"✓ 模型权重已加载")
    print("-" * 60)

    # ========== 步骤3：自回归生成文本 ==========
    print("\n开始生成文本...")

    with torch.no_grad():
        # 从[SOS] token开始
        input_tokens = [vocab['[SOS]']]
        generated_tokens = []

        print(f"\n生成过程（逐步显示）:")
        print(f"起始: [SOS]", end="")

        for step in range(max_length):
            # 将当前序列转换为tensor
            current_input = torch.tensor([input_tokens])

            # 前向传播
            output = model(current_input)

            # 获取最后一个位置的预测
            # 使用argmax进行贪婪解码（也可以使用采样等其他策略）
            next_token = output.argmax(dim=-1)[0, -1].item()

            # 检查是否生成了结束符
            if next_token == vocab['[EOS]']:
                print(" [EOS]")
                break

            # 将新token添加到序列中
            generated_tokens.append(next_token)
            input_tokens.append(next_token)

            # 显示生成的字符
            idx_to_char = {v: k for k, v in vocab.items()}
            print(f" {idx_to_char[next_token]}", end="", flush=True)

        # 转换为完整文本
        idx_to_char = {v: k for k, v in vocab.items()}
        generated_text = ''.join([idx_to_char[t] for t in generated_tokens])

        print(f"\n")
        print("-" * 60)
        print(f"最终生成的文本: {generated_text}")
        print("-" * 60)


# ============================================================================
# 主程序入口
# ============================================================================
if __name__ == "__main__":
    """
    主程序入口，支持训练和测试两种模式

    运行方式：
        1. 训练模式（默认）：
           python wm_model.py
           或
           python wm_model.py train

        2. 测试模式（加载已保存的模型）：
           python wm_model.py test

    功能说明：
        - 训练模式：训练模型并保存到 saved_models/ 目录
        - 测试模式：加载已保存的模型进行文本生成
    """
    import sys

    # 检查命令行参数
    mode = "test"  # 默认模式
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()

    if mode == "train":
        print("\n" + "=" * 60)
        print("模式：训练")
        print("=" * 60 + "\n")
        train_hello_world()

    elif mode == "test":
        print("\n" + "=" * 60)
        print("模式：测试")
        print("=" * 60 + "\n")
        test_model()

    else:
        print(f"错误：未知的模式 '{mode}'")
        print("\n使用方法：")
        print("  训练模式: python wm_model.py train")
        print("  测试模式: python wm_model.py test")
        print("  默认模式: python wm_model.py  (等同于train)")
        sys.exit(1)