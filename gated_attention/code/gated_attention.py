# -*- coding with Gemini 3 pro -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 1. 标准的 Q, K, V 投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # 2. 输出投影层 (Wo)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # ============================================================
        # 3. 【核心改动】门控投影层 (Gate Projection)
        # 论文对应：W_theta 参数
        # 这一层将输入 X 映射为门控分数
        # ============================================================
        self.gate_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, mask=None):
        """
        x: [batch_size, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = x.shape

        # --- 标准 Attention 计算流程 ---

        # 生成 Q, K, V 并拆分为多头 [batch, heads, seq, head_dim]
        q = (
            self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # 计算 Scaled Dot-Product Attention (SDPA)
        # 这里使用了 PyTorch 内置的优化版本，包含了 Softmax 和 Scale
        # output shape: [batch, heads, seq, head_dim]
        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        # 将多头合并回原始形状 [batch, seq, embed_dim]
        # 这就是论文公式中的 Y_SDPA
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.embed_dim)
        )

        # ============================================================
        # 4. 【核心改动】应用门控 (Gating)
        # 论文公式: Y' = Y * Sigmoid(X * W_theta)
        # 位置: 在 SDPA 之后，Wo 之前
        # ============================================================

        # 计算门控分数 (Gate Score)
        # gate_score shape: [batch, seq, embed_dim] (与 attn_output 形状一致，实现 Element-wise)
        gate_score = self.gate_proj(x)

        # 应用 Sigmoid 激活函数，将值压缩到 [0, 1]
        gate_score = torch.sigmoid(gate_score)

        # 执行门控操作 (按元素相乘)
        # 这一步引入了非线性和稀疏性，消除了 Attention Sink
        gated_output = attn_output * gate_score

        # ============================================================

        # 5. 最终的线性投影 (Wo)
        output = self.o_proj(gated_output)

        return output


# --- 测试代码 ---
if __name__ == "__main__":
    # 定义参数
    BATCH_SIZE = 2
    SEQ_LEN = 10
    EMBED_DIM = 64
    NUM_HEADS = 4

    # 初始化模型
    model = GatedAttention(embed_dim=EMBED_DIM, num_heads=NUM_HEADS)

    # 创建随机输入
    x = torch.randn(BATCH_SIZE, SEQ_LEN, EMBED_DIM)

    # 前向传播
    output = model(x)

    print("输入尺寸:", x.shape)
    print("输出尺寸:", output.shape)
    print("Gated Attention 运行成功！")
