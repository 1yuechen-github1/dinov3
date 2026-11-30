import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple
import models_mae

class PixelEmbeddingUpsampler(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.upsampler = nn.Sequential(
            # 第一级上采样: 1/16 -> 1/8
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(embed_dim // 4, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            # 第二级上采样: 1/8 -> 1/4
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            # 第三级上采样: 1/4 -> 1/2
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            # 第四级上采样: 1/2 -> 1（最后一层关键改进）
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            
            # 改进1：添加最终精炼层（抑制残余伪影）
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),  # 1×1卷积调整通道
            nn.BatchNorm2d(hidden_dim),
        )
        
        # 通道注意力保持不变
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, hidden_dim // 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 16, hidden_dim, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.upsampler(x)
        attn = self.channel_attention(features)
        return features * attn

class BoundaryRefine(nn.Module):
    """边界细化模块"""
    def __init__(self, in_channels=1):
        super().__init__()
        self.boundary_refine = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, in_channels, kernel_size=1),
        )
    
    def forward(self, x):
        residual = x
        x = self.boundary_refine(x)
        return x + residual  # 残差连接

class DecoderBlock(nn.Module):
    """解码器Transformer块"""
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
        
    def forward(self, query, key_value):
        # 残差连接 + 交叉注意力
        q = self.norm1(query)
        query = query + self.cross_attn(q, key_value, key_value)[0]
        
        # 残差连接 + FFN
        query = query + self.ffn(self.norm2(query))
        return query

class QueryAttentionFusion(nn.Module):
    """查询注意力融合模块 - 学习查询的重要性权重"""
    def __init__(self, embed_dim, num_queries, hidden_dim=256):
        super().__init__()
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # 查询重要性评估网络
        self.query_scorer = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # 输出单个重要性分数
        )
        
        # 可选：空间感知的查询融合
        self.spatial_fusion = nn.Conv2d(num_queries, 1, kernel_size=3, padding=1)
        
    def forward(self, class_embeds, mask_logits_list):
        """
        Args:
            class_embeds: (B, num_queries, embed_dim) 查询嵌入
            mask_logits_list: List[(B, 1, H, W)] 每个查询生成的掩码
            
        Returns:
            fused_mask: (B, 1, H, W) 融合后的掩码
            attention_weights: (B, num_queries) 查询注意力权重
        """
        B, num_queries, embed_dim = class_embeds.shape
        
        # 计算每个查询的重要性分数
        query_scores = self.query_scorer(class_embeds)  # (B, num_queries, 1)
        query_scores = query_scores.squeeze(-1)  # (B, num_queries)
        
        # 使用softmax归一化为注意力权重
        attention_weights = F.softmax(query_scores, dim=1)  # (B, num_queries)
        
        # 方式1：加权平均融合
        mask_logits_stack = torch.stack(mask_logits_list, dim=1)  # (B, num_queries, 1, H, W)
        weighted_masks = mask_logits_stack * attention_weights.view(B, num_queries, 1, 1, 1)
        fused_mask = weighted_masks.sum(dim=1)  # (B, 1, H, W)
        
        # 方式2（可选）：空间感知融合
        # mask_logits_concat = torch.cat(mask_logits_list, dim=1)  # (B, num_queries, H, W)
        # fused_mask = self.spatial_fusion(mask_logits_concat)  # (B, 1, H, W)
        
        return fused_mask, attention_weights

class MultiScaleFeatureFusion(nn.Module):
    """多尺度特征融合模块"""
    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # 不同层特征的投影网络 - 更新层名
        self.feature_projections = nn.ModuleDict({
            'layer_6': nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2)
            ),
            'layer_12': nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2)
            ),
            'layer_18': nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2)
            ),
            'layer_24': nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2)
            )
        })
        
        # 自适应权重学习 - 给不同层不同的初始权重
        # 浅层(边缘) < 中层 < 中深层 < 深层(语义)
        initial_weights = torch.tensor([0.5, 0.8, 1.2, 1.5])  # 偏向深层特征
        self.attention_weights = nn.Parameter(initial_weights)
        
        # 特征融合网络
        self.fusion_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # 4层 * (hidden_dim//2) = hidden_dim*2
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, multi_layer_features):
        """
        Args:
            multi_layer_features: 字典，包含不同层的特征
            - 'layer_6': (B, N, embed_dim) 浅层特征
            - 'layer_12': (B, N, embed_dim) 中层特征  
            - 'layer_18': (B, N, embed_dim) 中深层特征
            - 'layer_24': (B, N, embed_dim) 深层特征
            
        Returns:
            fused_features: (B, N, hidden_dim) 融合后的特征
        """
        projected_features = []
        available_layers = []
        
        # 按层次顺序处理特征
        for layer_name in ['layer_6', 'layer_12', 'layer_18', 'layer_24']:
            if layer_name in multi_layer_features and layer_name in self.feature_projections:
                feat = multi_layer_features[layer_name]  # (B, N, embed_dim)
                proj_feat = self.feature_projections[layer_name](feat)  # (B, N, hidden_dim//2)
                projected_features.append(proj_feat)
                available_layers.append(layer_name)
        
        # 如果某些层缺失，用零填充
        while len(projected_features) < 4:
            if projected_features:
                B, N = projected_features[0].shape[:2]
                device = projected_features[0].device
            else:
                # 如果没有任何特征，返回零特征
                return torch.zeros(1, 196, self.hidden_dim, device='cuda')
            
            zero_feat = torch.zeros(B, N, self.hidden_dim // 2, device=device)
            projected_features.append(zero_feat)
        
        # 自适应加权融合
        weights = F.softmax(self.attention_weights, dim=0)
        weighted_features = []
        for i, feat in enumerate(projected_features):
            weighted_features.append(weights[i] * feat)
        
        # 拼接所有特征
        concatenated = torch.cat(weighted_features, dim=-1)  # (B, N, hidden_dim*2)
        
        # 通过融合网络
        fused_features = self.fusion_network(concatenated)  # (B, N, hidden_dim)
        
        return fused_features

class ClassExpertDecoder(nn.Module):
    """单类别专家解码器 - 负责从编码器特征中分割出特定类别"""
    def __init__(self, embed_dim=1024, class_name="", img_size=224, num_queries=8, hidden_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.class_name = class_name
        self.img_size = img_size
        self.patch_size = 16
        self.num_patches = (img_size // self.patch_size) ** 2
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        patch_h = patch_w = img_size // self.patch_size
        
        # 类别查询向量 - 每个专家有多个类别查询，用于捕捉不同局部结构
        self.class_token = nn.Parameter(torch.randn(num_queries, embed_dim))
        
        # 多头自注意力 - 查询间交互
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True)
        
        # 堆叠解码器块 - 渐进式特征提炼
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(embed_dim) for _ in range(4)  # 先用2层，可以视效果增加到4层
        ])
        
        # 类别特征投影层
        self.class_proj = nn.Linear(embed_dim, hidden_dim)
        
        # 像素特征投影层
        self.pixel_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        
        # 添加多尺度特征融合模块
        self.multi_scale_fusion = MultiScaleFeatureFusion(embed_dim, hidden_dim)
        
        # 修改特征融合网络以适应新的输入维度
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),  # 现在输入是融合后的hidden_dim
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, embed_dim // 4),
            nn.ReLU()
        )
        
        # 上采样生成像素嵌入
        self.pixel_embed_generator = PixelEmbeddingUpsampler(embed_dim=embed_dim, hidden_dim=hidden_dim)
        
        # 边界细化模块
        self.boundary_refine = BoundaryRefine()
        self.query_fusion = QueryAttentionFusion(embed_dim, num_queries, hidden_dim)
        # 可选：为黏膜专家添加分类头
        if class_name == "nianmo":
            self.cls_head = nn.Sequential(
                nn.Linear(embed_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 1)  # 输出单个logit
            )
            # 初始化分类头
            for m in self.cls_head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
            # 设置偏置为负值，使初始预测偏保守
            if isinstance(self.cls_head[-1], nn.Linear):
                nn.init.constant_(self.cls_head[-1].bias, -0.5)
        else:
            self.cls_head = None
            
    def forward(self, patch_tokens, multi_layer_features=None):
        """专家解码器前向传播
        
        Args:
            patch_tokens: (B, N, D) 编码器输出的patch特征
        
        Returns:
            mask_logits: (B, 1, H, W) 专家生成的单类别掩码logits
            cls_prob: (B,) 类别存在概率 (仅黏膜专家返回有意义的值)
        """
        B, N, D = patch_tokens.shape
        patch_h = patch_w = int(N ** 0.5)  # 通常是14x14
        
        # 如果有多层特征，使用融合特征；否则使用原始方式
        if multi_layer_features is not None:
            # 使用多尺度特征融合
            fused_patch_features = self.multi_scale_fusion(multi_layer_features)  # (B, N, hidden_dim)
        else:
            # 回退到原始方式
            fused_patch_features = patch_tokens

        # 扩展类别查询
        class_query = self.class_token.unsqueeze(0).expand(B, -1, -1)  # (B, num_queries, D)
        
        # 自注意力 - 查询间交互
        class_query = self.self_attn(
            query=class_query,
            key=class_query,
            value=class_query
        )[0]
        
        # 通过堆叠的解码器块
        for block in self.decoder_blocks:
            class_query = block(class_query, patch_tokens)
        
        # 提取注意力权重并重塑为特征图 (用于可视化)
        attn_weights = torch.zeros((B, self.num_queries, N), device=patch_tokens.device)
        for i, block in enumerate(self.decoder_blocks):
            # 提取最后一层的注意力图
            if i == len(self.decoder_blocks) - 1:
                with torch.no_grad():
                    q = block.norm1(class_query)
                    _, attn_weights = block.cross_attn(q, patch_tokens, patch_tokens)
        # 应用特征融合 - 现在使用融合后的特征
        if multi_layer_features is not None:
            patch_features = fused_patch_features.view(B, patch_h, patch_w, -1)
        else:
            patch_features = patch_tokens.view(B, patch_h, patch_w, D)
            
        fused_features = self.feature_fusion(patch_features)
        # 调整维度用于上采样
        fused_features = fused_features.permute(0, 3, 1, 2)  # (B, D//4, 14, 14)
        
        # 生成像素嵌入图
        pixel_embeds = self.pixel_embed_generator(fused_features)  # (B, hidden_dim, 224, 224)
        
        # 投影类别特征和像素特征
        class_embeds = self.class_proj(class_query)  # (B, num_queries, hidden_dim)
        pixel_embeds = self.pixel_proj(pixel_embeds)  # (B, hidden_dim, 224, 224)
        
        # 计算点积生成掩码 - 核心改进点
        # 首先需要将像素嵌入转换为兼容的形状
        B, C, H, W = pixel_embeds.shape
        pixel_embeds_flat = pixel_embeds.flatten(2)  # (B, hidden_dim, H*W)
        pixel_embeds_flat = pixel_embeds_flat.permute(0, 2, 1)  # (B, H*W, hidden_dim)
        
        # 对每个查询生成掩码
        mask_logits_list = []
        for i in range(class_embeds.shape[1]):
            query_embed = class_embeds[:, i:i+1, :]  # (B, 1, hidden_dim)
            # 矩阵乘法：像素嵌入 × 类别查询嵌入的转置
            mask_logit = torch.bmm(pixel_embeds_flat, query_embed.transpose(1, 2))  # (B, H*W, 1)
            mask_logit = mask_logit.permute(0, 2, 1).view(B, 1, H, W)  # (B, 1, H, W)
            mask_logits_list.append(mask_logit)
        
        # 融合多个查询生成的掩码（取平均）
        # mask_logits = torch.mean(torch.stack(mask_logits_list, dim=0), dim=0)  # (B, 1, H, W)
         # 使用学习的注意力权重融合掩码
        mask_logits, query_weights = self.query_fusion(class_query, mask_logits_list)
        


        # 边界细化
        mask_logits = self.boundary_refine(mask_logits)  # (B, 1, H, W)
        
        # 类别存在概率预测 (仅对黏膜)
        if self.cls_head is not None:
            # 使用所有查询的平均特征进行分类
            avg_class_feature = class_query.mean(dim=1)  # (B, D)
            cls_logit = self.cls_head(avg_class_feature)  # (B, 1)
            cls_prob = torch.sigmoid(cls_logit).squeeze(-1)  # (B,)
        else:
            cls_prob = torch.ones(B, device=patch_tokens.device)  # 非黏膜类别默认存在
        
        return mask_logits, cls_prob

class GatingNetwork(nn.Module):
    """门控网络 - 生成像素级别的专家权重图"""
    def __init__(self, embed_dim=1024, num_classes=4, img_size=224, hidden_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.img_size = img_size
        self.hidden_dim = hidden_dim
        
        # 特征映射
        self.feature_mapping = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.ReLU()
        )
        
        # 上采样网络 - 与专家解码器使用相同架构，保持一致性
        self.pixel_embed_generator = PixelEmbeddingUpsampler(embed_dim=embed_dim, hidden_dim=hidden_dim)
        
        # 最终投影到类别数
        self.final_proj = nn.Conv2d(hidden_dim, num_classes, kernel_size=3, padding=1)
    
    def forward(self, patch_tokens):
        """生成专家权重图
        
        Args:
            patch_tokens: (B, N, D) 编码器输出的patch特征
            
        Returns:
            gate_weights: (B, num_classes, H, W) 专家权重图
        """
        B, N, D = patch_tokens.shape
        patch_h = patch_w = int(N ** 0.5)  # 通常是14x14
        
        # 特征映射
        patch_features = patch_tokens.view(B, patch_h, patch_w, D)  # (B, 14, 14, D)
        mapped_features = self.feature_mapping(patch_features)  # (B, 14, 14, D//4)
        
        # 重新排列维度
        mapped_features = mapped_features.permute(0, 3, 1, 2)  # (B, D//4, 14, 14)
        
        # 生成像素嵌入
        pixel_embeds = self.pixel_embed_generator(mapped_features)  # (B, hidden_dim, 224, 224)
        
        # 投影到类别数
        gate_logits = self.final_proj(pixel_embeds)  # (B, num_classes, 224, 224)
        
        # 使用softmax确保每个像素位置的权重和为1
        gate_weights = F.softmax(gate_logits, dim=1)  # (B, num_classes, 224, 224)
        
        return gate_weights

class PatchSelector(nn.Module):
    """LaSt-ViT 风格的 Patch Selector
       在频域中施加高斯滤波，抑制冗余低频背景
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        # sigma 按照论文固定为 sqrt(hidden_dim)
        self.sigma = hidden_dim ** 0.5
        # 预先构造高斯核（1D）
        self.register_buffer("gauss_kernel", self._make_gauss_kernel(hidden_dim, self.sigma))

    def _make_gauss_kernel(self, kernel_size, sigma):
        """
        根据 kernel_size 和 sigma 构造 1D 高斯核
        """
        x = torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel = kernel / kernel.max()  # 归一化
        return kernel

    def forward(self, x):
        """
        Args:
            x: (B, N, D) patch tokens, N=patch数, D=hidden_dim
        Returns:
            x_filtered: (B, N, D) 经过高斯滤波后的tokens
        """
        B, N, D = x.shape
        assert D == self.hidden_dim, f"输入维度 {D} 和 hidden_dim {self.hidden_dim} 不匹配"

        # 对每个 token 的 embedding 维度做 FFT
        x_fft = torch.fft.fft(x, dim=-1)  # (B, N, D)

        # 扩展高斯核形状 (1, 1, D)，便于逐 token 相乘
        gauss_kernel = self.gauss_kernel.view(1, 1, -1).to(x.device)

        # 滤波
        x_fft = x_fft * gauss_kernel

        # IFFT 回到时域
        x_filtered = torch.fft.ifft(x_fft, dim=-1).real

        return x_filtered

class MoMESegViT(nn.Module):
    """MoME-SegViT: 类别专家混合模型分割网络"""
    def __init__(self, mae_model_path, num_classes=4, inference_mode=False, hidden_dim=256):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        # 类别名称
        self.class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
        
        # 加载预训练的MAE模型作为共享编码器
        self.encoder = models_mae.mae_vit_large_patch16()
         # 指定要提取特征的层索引 (depth=24的情况下)
        self.feature_layers = [5, 11, 17, 23]  # 对应第6, 12, 18, 24层 (0-indexed)
        self.patch_selector = PatchSelector(hidden_dim=1024)
        
        # 根据不同模式处理模型权重
        if inference_mode:
            print("推理模式：使用完整模型权重")
            # 在推理模式下，冻结编码器参数
            for param in self.encoder.parameters():
                param.requires_grad = False
        elif mae_model_path:
            print(f"训练模式：加载预训练权重: {mae_model_path}")
            try:
                checkpoint = torch.load(mae_model_path, map_location='cpu', weights_only=False)
                
                # 检查点是否是字典并包含 'model' 键（MAE预训练权重格式）
                if isinstance(checkpoint, dict) and 'model' in checkpoint:
                    print("MAE模型权重加载成功")
                    self.encoder.load_state_dict(checkpoint['model'], strict=False)
                # 检查点是否是字典并包含 'state_dict' 键（官方SegViT权重格式）
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    print("官方SegViT权重加载成功")
                    # 需要过滤出编码器相关的权重
                    encoder_state_dict = {}
                    for key, value in checkpoint['state_dict'].items():
                        if key.startswith('encoder.'):
                            # 移除 'encoder.' 前缀
                            new_key = key[8:]
                            encoder_state_dict[new_key] = value
                    self.encoder.load_state_dict(encoder_state_dict, strict=False)
                # 假设检查点直接就是 state_dict（.bin格式）
                else:
                    print("直接加载.bin格式的state_dict")
                    self.encoder.load_state_dict(checkpoint, strict=False)
                    
                # 冻结编码器参数（训练模式下的预训练权重）
                for param in self.encoder.parameters():
                    param.requires_grad = False
                    
            except Exception as e:
                print(f"权重加载失败: {e}")
        else:
            print("训练模式：使用随机初始化的MAE编码器")
            # 从头训练时，可以解冻编码器
            for param in self.encoder.parameters():
                param.requires_grad = True
        
        # 创建类别专家解码器 - 使用多查询机制
        self.experts = nn.ModuleDict({
            class_name: ClassExpertDecoder(
                embed_dim=1024, 
                class_name=class_name, 
                num_queries=8,  # 使用8个查询
                hidden_dim=hidden_dim
            )
            for class_name in self.class_names
        })
        
        # 创建门控网络
        self.gating_network = GatingNetwork(
            embed_dim=1024, 
            num_classes=num_classes, 
            hidden_dim=hidden_dim
        )
        
        # 课程学习的alpha参数 (初始化为1.0，专注于专家训练)
        self.register_buffer('curriculum_alpha', torch.tensor(1.0))
        
    def set_curriculum_alpha(self, alpha):
        """设置课程学习的alpha值
        
        Args:
            alpha: 介于0和1之间的值，控制专家训练和协作训练的权重
                  alpha=1.0: 只训练专家
                  alpha=0.0: 只训练协作
        """
        self.curriculum_alpha.fill_(alpha)
    
    def extract_multi_layer_features(self, x):
        """提取多层特征的编码器前向传播
        
        Args:
            x: (B, 3, H, W) 输入图像
            
        Returns:
            multi_layer_features: 字典，包含指定层的特征
            final_features: (B, N, D) 最终层特征
        """
        B, _, H, W = x.shape
        
        # 获取patch embeddings
        patch_features = self.encoder.patch_embed(x)
        
        # 添加位置编码
        patch_features = patch_features + self.encoder.pos_embed[:, 1:, :]
        
        # 存储多层特征的字典
        multi_layer_features = {}
        
        # 通过Transformer块，并在指定层收集特征
        for i, blk in enumerate(self.encoder.blocks):
            patch_features = blk(patch_features)
            
            # 如果当前层是我们要提取特征的层
            if i in self.feature_layers:
                # 应用层归一化并保存特征
                normalized_features = self.encoder.norm(patch_features)
                layer_name = f'layer_{i+1}'  # 转换为1-indexed的层名
                multi_layer_features[layer_name] = normalized_features.clone()
        
        # 最终层归一化
        final_features = self.encoder.norm(patch_features)
        final_features = self.patch_selector(final_features)  # 应用Patch Selector
        # 确保最终层特征也在字典中
        multi_layer_features['layer_24'] = final_features
        
        return multi_layer_features, final_features

    def forward(self, x, apply_gating=True, cls_threshold=0.5, return_intermediates=False):
        """前向传播
        
        Args:
            x: (B, 3, H, W) 输入图像
            apply_gating: 是否应用分类阈值门控 (推理时使用)
            cls_threshold: 黏膜分类阈值
            return_intermediates: 是否返回中间结果 (用于可视化)
            
        Returns:
            final_masks: (B, num_classes, H, W) 最终分割掩码
            cls_probs: (B, num_classes) 类别存在概率
            intermediates: (可选) 包含中间结果的字典
        """
        B, _, H, W = x.shape
        
        # 编码器前向传播
        with torch.set_grad_enabled(self.training):
            multi_layer_features, patch_features = self.extract_multi_layer_features(x)
        
        # 各专家生成掩码
        expert_masks = []
        cls_probs = torch.ones(B, self.num_classes, device=x.device)
        
        for i, class_name in enumerate(self.class_names):
            # 获取专家
            expert = self.experts[class_name]
            
            # 专家生成掩码和类别概率
            mask_logits, cls_prob = expert(patch_features, multi_layer_features)
            expert_masks.append(mask_logits)
            cls_probs[:, i] = cls_prob
        
        # 堆叠专家掩码
        expert_masks = torch.cat(expert_masks, dim=1)  # (B, num_classes, H, W)
        
        # 门控网络生成权重图
        gate_weights = self.gating_network(patch_features)  # (B, num_classes, H, W)
        
        # 融合专家掩码 (加权求和)
        # 每个类别的最终掩码 = 该类别的专家掩码 * 该专家的权重图
        final_masks = expert_masks * gate_weights

        # 推理阶段：对黏膜做额外分类门控（可控阈值）
        if not self.training and apply_gating:
            nianmo_gate = torch.sigmoid(3.0 * (cls_probs[:, 0:1] - cls_threshold))
            final_masks[:, 0:1] = final_masks[:, 0:1] * nianmo_gate.unsqueeze(-1).unsqueeze(-1)

        if return_intermediates:
            intermediates = {
                'expert_masks': expert_masks,
                'gate_weights': gate_weights,
                'patch_features': patch_features,
                'multi_layer_features': multi_layer_features
            }
            return final_masks, cls_probs, intermediates 
        return final_masks, cls_probs
    
    
    def freeze_encoder(self):
        """冻结编码器参数"""
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self):
        """解冻编码器参数"""
        self.encoder.train()
        for param in self.encoder.parameters():
            param.requires_grad = True
        print(f"编码器参数已解冻，可训练参数数量: {sum(p.numel() for p in self.encoder.parameters())}")

    def freeze_experts(self, except_names=None):
        """冻结专家解码器
        
        Args:
            except_names: 不冻结的专家名称列表
        """
        except_names = except_names or []
        for name, expert in self.experts.items():
            if name not in except_names:
                for param in expert.parameters():
                    param.requires_grad = False
    
    def unfreeze_experts(self):
        """解冻所有专家解码器"""
        for expert in self.experts.values():
            for param in expert.parameters():
                param.requires_grad = True

def create_mome_model(base_model_path=None, device='cuda', inference_mode=False):
    """创建MoME-SegViT模型"""
    model = MoMESegViT(mae_model_path=base_model_path, inference_mode=inference_mode)
    model.to(device)
    return model