"""
================================================================================
RoPE (Rotary Position Embedding) 旋转位置编码 - 完整教程
================================================================================

作者: AI 教程
目标: 通过代码理解 RoPE 的原理和实现

目录:
1. 什么是位置编码？为什么需要它？
2. RoPE 的核心思想
3. RoPE 的数学原理
4. 什么是"维度对"？（重要概念）
5. 从零实现 RoPE
6. 可视化理解
7. 与其他位置编码的对比
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from typing import Tuple

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 第一部分：为什么需要位置编码？
# ============================================================================
"""
Transformer 架构的核心是自注意力机制（Self-Attention），但它有一个问题：
注意力机制本身是 "位置无关" 的 —— 它只看 token 之间的相似度，不知道它们的顺序。

例如：
- "我 爱 你" 
- "你 爱 我"

如果没有位置信息，Transformer 会认为这两个句子是一样的！

所以我们需要某种方式告诉模型每个 token 的位置，这就是位置编码的作用。
"""


# ============================================================================
# 第二部分：RoPE 的核心思想
# ============================================================================
"""
RoPE 的核心思想非常优雅：

🌟 核心洞察：用 "旋转" 来表示位置！

想象一个二维向量 [x, y]，如果我们把它旋转 θ 角度，得到：
[x', y'] = [x·cos(θ) - y·sin(θ), x·sin(θ) + y·cos(θ)]

RoPE 的思路是：
- 把 token 的嵌入向量分成多对 (每对2个元素)
- 根据 token 的位置 m，对每一对进行不同频率的旋转
- 位置 m 的 token 旋转角度是 m * θ

这样，不同位置的 token 就被 "旋转" 到了不同的角度，从而编码了位置信息！
"""


# ============================================================================
# 第三部分：RoPE 的数学公式
# ============================================================================
"""
假设：
- d: 嵌入维度 (必须是偶数)
- m: token 的位置 (0, 1, 2, ...)
- x: 原始嵌入向量，维度为 d

步骤 1: 计算不同维度的 "基础频率"
θ_i = 1 / (10000^(2i/d))，其中 i = 0, 1, ..., d/2-1

步骤 2: 计算位置 m 的旋转角度
angle_i = m * θ_i

步骤 3: 对每一对维度进行旋转
对于第 i 对 (x_{2i}, x_{2i+1})：
x'_{2i}   = x_{2i}   * cos(angle_i) - x_{2i+1} * sin(angle_i)
x'_{2i+1} = x_{2i+1} * cos(angle_i) + x_{2i}   * sin(angle_i)
"""


# ============================================================================
# 第三点五部分：什么是"维度对"？（重要概念详解）
# ============================================================================
"""
🎯 维度对的概念

假设你有一个 1024 维的 embedding 向量：
x = [x₀, x₁, x₂, x₃, x₄, x₅, ..., x₁₀₂₂, x₁₀₂₃]

RoPE 把它们两两配对：
- 维度对 0:   (x₀,    x₁)      → 用 θ₀ 旋转
- 维度对 1:   (x₂,    x₃)      → 用 θ₁ 旋转
- 维度对 2:   (x₄,    x₅)      → 用 θ₂ 旋转
- ...
- 维度对 511: (x₁₀₂₂, x₁₀₂₃)   → 用 θ₅₁₁ 旋转

所以 1024 维 = 512 个维度对

为什么要这样做？
- 每个维度对被当作一个 2D 向量
- 2D 向量可以进行旋转操作
- 不同维度对使用不同的旋转频率：
  - 前面的维度对：旋转快（高频）→ 区分相邻位置
  - 后面的维度对：旋转慢（低频）→ 区分远距离位置
"""


def visualize_dimension_pairs():
    """
    可视化：什么是维度对
    展示高维向量如何被拆分成多个 2D 向量对进行独立旋转
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 左图：展示维度对的概念
    ax1 = axes[0]
    
    # 创建示意图
    dim = 16  # 用 16 维作为示例
    num_pairs = dim // 2
    
    # 绘制维度对的分组
    colors = plt.cm.tab10(np.linspace(0, 1, num_pairs))
    
    y_positions = np.arange(dim)[::-1]  # 从上到下
    
    for i in range(num_pairs):
        pair_indices = [2*i, 2*i + 1]
        color = colors[i]
        
        # 绘制维度方块
        for j, idx in enumerate(pair_indices):
            y = y_positions[idx]
            rect = plt.Rectangle((0.5, y - 0.4), 2, 0.8, 
                                  facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.7)
            ax1.add_patch(rect)
            ax1.text(1.5, y, f'x{idx}', ha='center', va='center', fontsize=10, fontweight='bold')
        
        # 绘制配对箭头和标签
        y_mid = (y_positions[2*i] + y_positions[2*i + 1]) / 2
        ax1.annotate('', xy=(3.5, y_mid), xytext=(2.6, y_mid),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2))
        ax1.text(4.5, y_mid, f'维度对 {i}\n(θ{i})', ha='left', va='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))
    
    ax1.set_xlim(0, 7)
    ax1.set_ylim(-1, dim)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.set_title(f'{dim} 维向量 → {num_pairs} 个维度对\n每对独立旋转，使用不同频率', fontsize=13)
    
    # 右图：展示不同维度对的频率差异（以 1024 维为例）
    ax2 = axes[1]
    
    dim_real = 1024
    pair_indices = [0, 64, 128, 256, 384, 511]  # 选择一些代表性的维度对
    positions = np.arange(50)
    
    for i in pair_indices:
        theta = 1.0 / (10000 ** (2 * i / dim_real))
        angles = positions * theta
        label = f'维度对 {i:3d} (θ={theta:.6f})'
        if i == 0:
            label += ' ← 高频，变化快'
        elif i == 511:
            label += ' ← 低频，变化慢'
        ax2.plot(positions, np.cos(angles), label=label, linewidth=2)
    
    ax2.set_xlabel('Token 位置', fontsize=11)
    ax2.set_ylabel('cos(位置 × θ)', fontsize=11)
    ax2.set_title('1024维向量：不同维度对的旋转频率\n前面的维度对变化快，后面的变化慢', fontsize=12)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dimension_pairs.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ 图片已保存为 dimension_pairs.png")


def explain_dimension_pairs_with_example():
    """
    用具体例子解释维度对的概念
    """
    print("\n" + "="*70)
    print("📐 维度对 (Dimension Pairs) 详解")
    print("="*70)
    
    # 以 8 维为例
    dim = 8
    print(f"\n以 {dim} 维向量为例：")
    print("-" * 50)
    
    # 创建一个示例向量
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    print(f"\n原始向量 x:")
    print(f"  x = [{', '.join([f'x{i}={x[i]:.1f}' for i in range(dim)])}]")
    
    print(f"\n将向量拆分为 {dim//2} 个维度对：")
    print("-" * 50)
    
    base = 10000
    for i in range(dim // 2):
        theta = 1.0 / (base ** (2 * i / dim))
        print(f"\n  维度对 {i}: (x{2*i}, x{2*i+1}) = ({x[2*i]:.1f}, {x[2*i+1]:.1f})")
        print(f"           ↓")
        print(f"           θ{i} = 1/10000^({2*i}/{dim}) = {theta:.4f}")
        print(f"           频率: {'高 (变化快)' if theta > 0.1 else '中' if theta > 0.01 else '低 (变化慢)'}")
    
    print("\n" + "="*70)
    print("🔄 在位置 m=5 的旋转效果：")
    print("="*70)
    
    m = 5
    print(f"\n对于位置 m = {m}:")
    
    for i in range(dim // 2):
        theta = 1.0 / (base ** (2 * i / dim))
        angle = m * theta
        cos_val = np.cos(angle)
        sin_val = np.sin(angle)
        
        x_even = x[2*i]
        x_odd = x[2*i + 1]
        
        x_new_even = x_even * cos_val - x_odd * sin_val
        x_new_odd = x_odd * cos_val + x_even * sin_val
        
        print(f"\n  维度对 {i}:")
        print(f"    旋转角度 = {m} × {theta:.4f} = {angle:.4f} 弧度 ({np.degrees(angle):.1f}°)")
        print(f"    原始: ({x_even:.1f}, {x_odd:.1f})")
        print(f"    旋转后: ({x_new_even:.4f}, {x_new_odd:.4f})")
    
    print("\n" + "="*70)
    print("💡 关键洞察：")
    print("="*70)
    print("""
  1. 高维向量被拆成多个 2D 向量（维度对）
  2. 每个 2D 向量独立进行旋转
  3. 不同维度对使用不同频率的旋转：
     - 维度对 0: 高频 → 快速变化 → 捕捉短距离关系
     - 维度对 N: 低频 → 缓慢变化 → 捕捉长距离关系
  4. 类比：就像钟表上的秒针、分针、时针
     - 秒针转得快（高频）→ 区分相近的时间
     - 时针转得慢（低频）→ 区分相隔很远的时间
    """)


def visualize_rotation_concept():
    """
    可视化：旋转的概念
    展示一个2D向量如何通过旋转来表示不同的位置
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 左图：展示单个向量的旋转
    ax1 = axes[0]
    original_vector = np.array([1.0, 0.5])
    
    angles = np.linspace(0, 2*np.pi, 9)[:-1]  # 8个位置
    colors = plt.cm.rainbow(np.linspace(0, 1, len(angles)))
    
    for i, (angle, color) in enumerate(zip(angles, colors)):
        # 旋转矩阵
        rotation_matrix = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])
        rotated = rotation_matrix @ original_vector
        
        ax1.arrow(0, 0, rotated[0], rotated[1], 
                  head_width=0.08, head_length=0.05, fc=color, ec=color,
                  linewidth=2, label=f'位置 {i}')
    
    ax1.set_xlim(-1.5, 1.5)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('维度 0')
    ax1.set_ylabel('维度 1')
    ax1.set_title('RoPE 核心思想：用旋转表示位置\n同一个向量在不同位置被旋转到不同角度')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)
    
    # 右图：展示不同维度对有不同的旋转频率
    ax2 = axes[1]
    positions = np.arange(20)
    d = 8  # 假设嵌入维度是 8
    
    for i in range(d // 2):
        theta = 1.0 / (10000 ** (2 * i / d))
        angles = positions * theta
        ax2.plot(positions, np.cos(angles), 
                label=f'维度对 {i} (θ={theta:.4f})', linewidth=2)
    
    ax2.set_xlabel('Token 位置')
    ax2.set_ylabel('cos(m × θ)')
    ax2.set_title('不同维度对的旋转频率\n低维度变化快，高维度变化慢')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rope_concept.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ 图片已保存为 rope_concept.png")


# ============================================================================
# 第四部分：从零实现 RoPE
# ============================================================================

class RoPE_Simple:
    """
    最简单的 RoPE 实现 - 用于理解原理
    """
    
    def __init__(self, dim: int, base: float = 10000.0):
        """
        Args:
            dim: 嵌入维度 (必须是偶数)
            base: 频率基数，通常是 10000
        """
        self.dim = dim
        self.base = base
        
        # 计算每个维度对的基础频率 θ_i
        # θ_i = 1 / (base^(2i/d))
        i = np.arange(0, dim, 2)  # [0, 2, 4, ..., dim-2]
        self.theta = 1.0 / (base ** (i / dim))
        
        print(f"📐 初始化 RoPE:")
        print(f"   维度: {dim}")
        print(f"   维度对数量: {dim // 2}")
        print(f"   基础频率 θ: {self.theta}")
    
    def get_rotation_matrix(self, position: int) -> np.ndarray:
        """
        获取位置 position 的旋转矩阵
        """
        # 计算每个维度对的旋转角度
        angles = position * self.theta  # [θ_0*m, θ_1*m, θ_2*m, ...]
        
        # 构建块对角旋转矩阵
        rotation_matrix = np.zeros((self.dim, self.dim))
        
        for i in range(self.dim // 2):
            cos_angle = np.cos(angles[i])
            sin_angle = np.sin(angles[i])
            
            # 每个 2x2 块是一个旋转矩阵
            rotation_matrix[2*i, 2*i] = cos_angle
            rotation_matrix[2*i, 2*i+1] = -sin_angle
            rotation_matrix[2*i+1, 2*i] = sin_angle
            rotation_matrix[2*i+1, 2*i+1] = cos_angle
        
        return rotation_matrix
    
    def apply(self, x: np.ndarray, position: int) -> np.ndarray:
        """
        对嵌入向量 x 应用位置 position 的旋转位置编码
        
        Args:
            x: 嵌入向量，形状 (dim,)
            position: token 位置
        
        Returns:
            旋转后的嵌入向量
        """
        rotation_matrix = self.get_rotation_matrix(position)
        return rotation_matrix @ x


class RoPE_Efficient:
    """
    高效的 RoPE 实现 - 用于实际应用
    避免显式构建旋转矩阵，直接使用三角函数公式
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        """
        预计算所有位置的 sin 和 cos 值，提高效率
        """
        self.dim = dim
        self.max_seq_len = max_seq_len
        
        # 计算基础频率
        i = np.arange(0, dim, 2)
        theta = 1.0 / (base ** (i / dim))
        
        # 预计算所有位置的角度
        positions = np.arange(max_seq_len)
        # angles[m, i] = m * theta_i
        angles = np.outer(positions, theta)  # (max_seq_len, dim/2)
        
        # 预计算 cos 和 sin
        self.cos_cache = np.cos(angles)  # (max_seq_len, dim/2)
        self.sin_cache = np.sin(angles)  # (max_seq_len, dim/2)
        
        print(f"📐 初始化高效 RoPE:")
        print(f"   维度: {dim}")
        print(f"   最大序列长度: {max_seq_len}")
        print(f"   预计算缓存形状: cos={self.cos_cache.shape}, sin={self.sin_cache.shape}")
    
    def apply(self, x: np.ndarray, position: int) -> np.ndarray:
        """
        高效地应用旋转位置编码
        
        对于每一对 (x_{2i}, x_{2i+1})：
        x'_{2i}   = x_{2i}   * cos - x_{2i+1} * sin
        x'_{2i+1} = x_{2i+1} * cos + x_{2i}   * sin
        """
        cos = self.cos_cache[position]  # (dim/2,)
        sin = self.sin_cache[position]  # (dim/2,)
        
        # 分离奇偶维度
        x_even = x[0::2]  # x_0, x_2, x_4, ...
        x_odd = x[1::2]   # x_1, x_3, x_5, ...
        
        # 应用旋转
        x_rotated = np.zeros_like(x)
        x_rotated[0::2] = x_even * cos - x_odd * sin
        x_rotated[1::2] = x_odd * cos + x_even * sin
        
        return x_rotated
    
    def apply_batch(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """
        批量应用旋转位置编码
        
        Args:
            x: 嵌入向量，形状 (seq_len, dim)
            positions: 位置数组，形状 (seq_len,)
        
        Returns:
            旋转后的嵌入向量，形状 (seq_len, dim)
        """
        cos = self.cos_cache[positions]  # (seq_len, dim/2)
        sin = self.sin_cache[positions]  # (seq_len, dim/2)
        
        x_even = x[:, 0::2]  # (seq_len, dim/2)
        x_odd = x[:, 1::2]   # (seq_len, dim/2)
        
        x_rotated = np.zeros_like(x)
        x_rotated[:, 0::2] = x_even * cos - x_odd * sin
        x_rotated[:, 1::2] = x_odd * cos + x_even * sin
        
        return x_rotated


# ============================================================================
# 第五部分：PyTorch 实现 (可用于实际模型)
# ============================================================================

class RotaryPositionEmbedding(nn.Module):
    """
    PyTorch 版本的 RoPE 实现
    可以直接用于 Transformer 模型
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # 计算基础频率
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # 预计算 sin/cos 缓存
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        """预计算 sin 和 cos 缓存"""
        positions = torch.arange(seq_len, dtype=torch.float32)
        # (seq_len, dim/2)
        angles = torch.outer(positions, self.inv_freq)
        
        # 使用 sin 和 cos
        # (seq_len, dim/2, 2) -> 用于复数旋转的另一种视角
        self.register_buffer('cos_cache', angles.cos())
        self.register_buffer('sin_cache', angles.sin())
    
    def forward(self, x: torch.Tensor, positions: torch.Tensor = None) -> torch.Tensor:
        """
        对输入应用旋转位置编码
        
        Args:
            x: 输入张量，形状 (batch_size, seq_len, dim)
            positions: 位置索引，形状 (seq_len,)，如果为 None 则自动生成
        
        Returns:
            应用 RoPE 后的张量
        """
        batch_size, seq_len, dim = x.shape
        
        if positions is None:
            positions = torch.arange(seq_len, device=x.device)
        
        # 获取对应位置的 cos 和 sin
        cos = self.cos_cache[positions]  # (seq_len, dim/2)
        sin = self.sin_cache[positions]  # (seq_len, dim/2)
        
        # 扩展到 batch 维度
        cos = cos.unsqueeze(0)  # (1, seq_len, dim/2)
        sin = sin.unsqueeze(0)  # (1, seq_len, dim/2)
        
        # 分离奇偶维度
        x_even = x[..., 0::2]  # (batch, seq_len, dim/2)
        x_odd = x[..., 1::2]   # (batch, seq_len, dim/2)
        
        # 应用旋转
        x_rotated = torch.zeros_like(x)
        x_rotated[..., 0::2] = x_even * cos - x_odd * sin
        x_rotated[..., 1::2] = x_odd * cos + x_even * sin
        
        return x_rotated


# ============================================================================
# 第六部分：理解 RoPE 的关键性质
# ============================================================================

def demonstrate_relative_position_property():
    """
    演示 RoPE 的核心性质：相对位置不变性
    
    RoPE 的一个关键性质是：
    q_m 和 k_n 的点积只取决于它们的相对位置 (m - n)，
    而不是它们的绝对位置！
    
    这是因为：<R_m · q, R_n · k> = <R_{m-n} · q, k>
    其中 R_m 是位置 m 的旋转矩阵
    """
    print("\n" + "="*70)
    print("🔑 RoPE 的核心性质：相对位置不变性")
    print("="*70)
    
    dim = 4
    rope = RoPE_Simple(dim)
    
    # 创建随机的 query 和 key 向量
    np.random.seed(42)
    q = np.random.randn(dim)
    k = np.random.randn(dim)
    
    print(f"\n原始 query: {q}")
    print(f"原始 key:   {k}")
    
    # 测试不同的绝对位置，但相同的相对位置
    print("\n测试：相对位置 = 2 (m - n = 2)")
    print("-" * 50)
    
    test_cases = [(0, 2), (3, 5), (10, 12), (100, 102)]
    
    for m, n in test_cases:
        q_rotated = rope.apply(q, m)
        k_rotated = rope.apply(k, n)
        dot_product = np.dot(q_rotated, k_rotated)
        print(f"  位置 ({m}, {n}): q·k = {dot_product:.6f}")
    
    print("\n✨ 观察：尽管绝对位置不同，但相对位置相同时点积几乎相同！")
    print("   (微小差异来自浮点精度)")
    
    # 对比不同相对位置
    print("\n\n测试：不同的相对位置")
    print("-" * 50)
    
    for diff in [0, 1, 2, 3, 5, 10]:
        m, n = 0, diff
        q_rotated = rope.apply(q, m)
        k_rotated = rope.apply(k, n)
        dot_product = np.dot(q_rotated, k_rotated)
        print(f"  相对位置 {diff}: q·k = {dot_product:.6f}")
    
    print("\n✨ 观察：不同的相对位置产生不同的点积值！")
    print("   这就是模型如何 '感知' 位置距离的方式")


def visualize_rope_effect():
    """
    可视化 RoPE 对嵌入向量的影响
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    dim = 64
    rope = RoPE_Efficient(dim, max_seq_len=100)
    
    # 1. 可视化不同位置的 cos/sin 值
    ax1 = axes[0, 0]
    positions = np.arange(50)
    for i in [0, 8, 16, 24, 31]:
        ax1.plot(positions, rope.cos_cache[positions, i], 
                label=f'cos (维度对 {i})', linewidth=1.5)
    ax1.set_xlabel('位置')
    ax1.set_ylabel('cos 值')
    ax1.set_title('不同维度对的 cos 值随位置变化')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # 2. 可视化 sin 值
    ax2 = axes[0, 1]
    for i in [0, 8, 16, 24, 31]:
        ax2.plot(positions, rope.sin_cache[positions, i], 
                label=f'sin (维度对 {i})', linewidth=1.5)
    ax2.set_xlabel('位置')
    ax2.set_ylabel('sin 值')
    ax2.set_title('不同维度对的 sin 值随位置变化')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # 3. 可视化同一向量在不同位置的变换
    ax3 = axes[1, 0]
    np.random.seed(42)
    x = np.random.randn(dim)
    
    # 对同一向量应用不同位置的 RoPE
    rotated_vectors = []
    for pos in positions:
        rotated = rope.apply(x, pos)
        rotated_vectors.append(rotated)
    rotated_vectors = np.array(rotated_vectors)
    
    # 使用热力图显示
    im = ax3.imshow(rotated_vectors.T, aspect='auto', cmap='RdBu_r', 
                    vmin=-2, vmax=2)
    ax3.set_xlabel('位置')
    ax3.set_ylabel('维度')
    ax3.set_title('同一向量在不同位置的 RoPE 变换结果')
    plt.colorbar(im, ax=ax3, label='值')
    
    # 4. 可视化相对位置对点积的影响
    ax4 = axes[1, 1]
    
    np.random.seed(123)
    q = np.random.randn(dim)
    k = np.random.randn(dim)
    
    relative_positions = np.arange(-20, 21)
    dot_products = []
    
    for rel_pos in relative_positions:
        q_rotated = rope.apply(q, 20)  # 固定 query 在位置 20
        k_rotated = rope.apply(k, 20 + rel_pos)  # key 在相对位置
        dot_products.append(np.dot(q_rotated, k_rotated))
    
    ax4.bar(relative_positions, dot_products, color='steelblue', alpha=0.7)
    ax4.axhline(y=0, color='k', linewidth=0.5)
    ax4.axvline(x=0, color='r', linewidth=1, linestyle='--', label='当前位置')
    ax4.set_xlabel('相对位置 (k 相对于 q)')
    ax4.set_ylabel('点积值')
    ax4.set_title('RoPE 如何编码相对位置\n(点积随相对位置变化)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rope_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ 图片已保存为 rope_visualization.png")


def compare_with_absolute_position():
    """
    对比 RoPE 与绝对位置编码
    """
    print("\n" + "="*70)
    print("📊 RoPE vs 绝对位置编码")
    print("="*70)
    
    comparison = """
    ┌──────────────────────┬────────────────────────┬─────────────────────────┐
    │        特性          │    绝对位置编码        │         RoPE            │
    ├──────────────────────┼────────────────────────┼─────────────────────────┤
    │ 编码方式             │ 加法 (x + pos_emb)     │ 乘法 (旋转)             │
    ├──────────────────────┼────────────────────────┼─────────────────────────┤
    │ 相对位置信息         │ 隐式 (需要模型学习)    │ 显式 (点积自然包含)     │
    ├──────────────────────┼────────────────────────┼─────────────────────────┤
    │ 外推能力             │ 较差 (超出训练长度)    │ 较好 (理论上可无限)     │
    ├──────────────────────┼────────────────────────┼─────────────────────────┤
    │ 计算效率             │ 需要额外的嵌入表       │ 只需要 sin/cos 计算     │
    ├──────────────────────┼────────────────────────┼─────────────────────────┤
    │ 是否需要训练         │ 需要 (可学习嵌入)      │ 不需要 (数学公式)       │
    │                      │ 或固定 (正弦编码)      │                         │
    ├──────────────────────┼────────────────────────┼─────────────────────────┤
    │ 应用于               │ Query 和 Key           │ Query 和 Key            │
    │                      │ (加到输入)             │ (旋转操作)              │
    └──────────────────────┴────────────────────────┴─────────────────────────┘
    """
    print(comparison)


# ============================================================================
# 第七部分：完整的演示
# ============================================================================

def run_complete_demo():
    """运行完整的 RoPE 演示"""
    
    print("="*70)
    print("🌀 RoPE (旋转位置编码) 完整教程")
    print("="*70)
    
    # 1. 基础概念可视化
    print("\n\n📌 第1步：理解旋转的概念")
    print("-" * 50)
    visualize_rotation_concept()
    
    # 1.5 维度对的概念
    print("\n\n📌 第1.5步：理解「维度对」的概念（重要！）")
    print("-" * 50)
    explain_dimension_pairs_with_example()
    visualize_dimension_pairs()
    
    # 2. 简单实现演示
    print("\n\n📌 第2步：简单实现演示")
    print("-" * 50)
    dim = 8
    rope = RoPE_Simple(dim)
    
    # 创建一个示例向量
    x = np.array([1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 0.3, 0.7])
    print(f"\n原始向量: {x}")
    
    # 在不同位置应用 RoPE
    for pos in [0, 1, 2, 5]:
        x_rotated = rope.apply(x, pos)
        print(f"位置 {pos} 旋转后: {x_rotated.round(4)}")
    
    # 3. 高效实现演示
    print("\n\n📌 第3步：高效实现演示")
    print("-" * 50)
    rope_efficient = RoPE_Efficient(dim=64, max_seq_len=1024)
    
    # 批量处理
    seq_len = 10
    batch_x = np.random.randn(seq_len, 64)
    positions = np.arange(seq_len)
    batch_rotated = rope_efficient.apply_batch(batch_x, positions)
    print(f"批量输入形状: {batch_x.shape}")
    print(f"批量输出形状: {batch_rotated.shape}")
    
    # 4. 相对位置性质
    print("\n\n📌 第4步：理解相对位置性质")
    demonstrate_relative_position_property()
    
    # 5. 可视化
    print("\n\n📌 第5步：详细可视化")
    print("-" * 50)
    visualize_rope_effect()
    
    # 6. 对比分析
    print("\n\n📌 第6步：与其他方法对比")
    compare_with_absolute_position()
    
    # 7. PyTorch 版本演示
    print("\n\n📌 第7步：PyTorch 版本演示")
    print("-" * 50)
    
    rope_torch = RotaryPositionEmbedding(dim=64, max_seq_len=512)
    
    # 创建示例输入
    batch_size = 2
    seq_len = 16
    dim = 64
    x = torch.randn(batch_size, seq_len, dim)
    
    # 应用 RoPE
    x_rotated = rope_torch(x)
    print(f"PyTorch 输入形状: {x.shape}")
    print(f"PyTorch 输出形状: {x_rotated.shape}")
    print(f"输入输出形状一致: {x.shape == x_rotated.shape}")
    
    print("\n" + "="*70)
    print("🎉 教程完成！")
    print("="*70)
    print("""
总结：
1. RoPE 通过 "旋转" 来编码位置信息
2. 不同维度对使用不同的旋转频率
3. 核心性质：q·k 的点积自然包含相对位置信息
4. 优势：无需训练、支持外推、计算高效
5. 广泛应用于 LLaMA、ChatGLM、Mistral 等主流大模型
    """)


if __name__ == "__main__":
    run_complete_demo()

