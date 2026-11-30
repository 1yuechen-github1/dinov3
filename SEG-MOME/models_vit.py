# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn

import timm.models.vision_transformer


class MultiScaleRegressionHead(nn.Module):
    """多尺度特征融合回归头 - 专为医学图像数值回归设计"""
    def __init__(self, embed_dim, num_outputs):
        super().__init__()
        
        # 1. CLS token 分支 - 捕获全局语义
        self.cls_branch = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.15)
        )
        
        # 2. 全局平均池化分支 - 捕获整体统计信息
        self.gap_branch = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.15)
        )
        
        # 3. 注意力加权池化分支 - 关注重要区域
        self.attention_weights = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 1),
            nn.Softmax(dim=1)
        )
        
        self.attention_branch = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.15)
        )
        
        # 4. 特征融合层 - 深度融合三个分支
        fusion_dim = embed_dim // 2 * 3
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.15),
            
            nn.Linear(embed_dim // 2, num_outputs)
        )
        
    def forward(self, x):
        """
        Args:
            x: (B, 1+num_patches, embed_dim) - 包含 CLS token 和所有 patch tokens
        Returns:
            output: (B, num_outputs) - 回归预测值
        """
        # 分离 CLS token 和 patch tokens
        cls_token = x[:, 0]  # (B, embed_dim)
        patch_tokens = x[:, 1:]  # (B, num_patches, embed_dim)
        
        # 分支1: CLS token 特征
        cls_features = self.cls_branch(cls_token)
        
        # 分支2: 全局平均池化特征
        gap_features = patch_tokens.mean(dim=1)
        gap_features = self.gap_branch(gap_features)
        
        # 分支3: 注意力加权池化特征
        attn_weights = self.attention_weights(patch_tokens)  # (B, num_patches, 1)
        attended_features = (patch_tokens * attn_weights).sum(dim=1)  # (B, embed_dim)
        attn_features = self.attention_branch(attended_features)
        
        # 融合三个分支
        fused = torch.cat([cls_features, gap_features, attn_features], dim=1)
        output = self.fusion(fused)
        
        return output


class ResidualRegressionHead(nn.Module):
    """带残差连接的深度回归头 - 适合复杂回归任务"""
    def __init__(self, embed_dim, num_outputs):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            self._make_residual_block(embed_dim, embed_dim),
            self._make_residual_block(embed_dim, embed_dim // 2),
            self._make_residual_block(embed_dim // 2, embed_dim // 4),
        ])
        
        self.final_layer = nn.Linear(embed_dim // 4, num_outputs)
        
    def _make_residual_block(self, in_dim, out_dim):
        return nn.ModuleDict({
            'norm1': nn.LayerNorm(in_dim),
            'linear1': nn.Linear(in_dim, out_dim),
            'activation1': nn.GELU(),
            'dropout1': nn.Dropout(0.15),
            'norm2': nn.LayerNorm(out_dim),
            'linear2': nn.Linear(out_dim, out_dim),
            'activation2': nn.GELU(),
            'dropout2': nn.Dropout(0.15),
            'shortcut': nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        })
    
    def forward(self, x):
        for block in self.blocks:
            residual = block['shortcut'](x)
            
            out = block['norm1'](x)
            out = block['linear1'](out)
            out = block['activation1'](out)
            out = block['dropout1'](out)
            
            out = block['norm2'](out)
            out = block['linear2'](out)
            out = block['activation2'](out)
            out = block['dropout2'](out)
            
            x = out + residual
        
        return self.final_layer(x)


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """Vision Transformer 用于回归任务"""
    def __init__(self, global_pool=False, num_regression_outputs=11, normalize_outputs=False, 
                 regression_head_type='multi_scale', **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)
        
        self.global_pool = global_pool
        embed_dim = kwargs.get('embed_dim', 768)
        
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            self.fc_norm = norm_layer(embed_dim)
            del self.norm
        
        self.num_regression_outputs = num_regression_outputs
        self.normalize_outputs = normalize_outputs
        self.regression_head_type = regression_head_type
        
        # 根据回归头类型决定是否需要返回所有tokens
        self.return_all_tokens = (regression_head_type == 'multi_scale')
        
        # 创建回归头
        if num_regression_outputs > 0:
            if regression_head_type == 'multi_scale':
                self.regression_head = MultiScaleRegressionHead(embed_dim, num_regression_outputs)
            elif regression_head_type == 'residual':
                self.regression_head = ResidualRegressionHead(embed_dim, num_regression_outputs)
            else:
                raise ValueError(f"不支持的回归头类型: {regression_head_type}")
        
        # 归一化参数
        self.register_buffer('output_mean', torch.zeros(num_regression_outputs))
        self.register_buffer('output_std', torch.ones(num_regression_outputs))
        
    def set_normalization_params(self, mean, std):
        """设置输出归一化参数"""
        if isinstance(mean, torch.Tensor):
            self.output_mean.copy_(mean)
        else:
            self.output_mean.copy_(torch.tensor(mean))
            
        if isinstance(std, torch.Tensor):
            self.output_std.copy_(std)
        else:
            self.output_std.copy_(torch.tensor(std))
            
    def forward_features(self, x):
        """提取特征"""
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        if self.global_pool:
            # 如果需要所有tokens，在归一化后返回
            if self.return_all_tokens:
                x = self.fc_norm(x)
                return x
            # 否则只返回全局池化后的特征
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            outcome = self.fc_norm(x)
        else:
            # 如果需要所有tokens，在归一化后返回
            if self.return_all_tokens:
                x = self.norm(x)
                return x
            # 否则只返回CLS token
            x = self.norm(x)
            outcome = x[:, 0]

        return outcome
    
    def forward(self, x):
        """前向传播"""
        x = self.forward_features(x)
        
        if self.num_regression_outputs > 0:
            x = self.regression_head(x)
            
            # 如果启用归一化，对输出进行反归一化
            if self.normalize_outputs:
                valid_std = torch.clamp(self.output_std, min=1e-8)
                x = x - self.output_mean
                x = x / valid_std
                
        return x


def vit_base_patch16(**kwargs):
    """ViT-Base (ViT-B/16) 模型"""
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_large_patch16(**kwargs):
    """ViT-Large (ViT-L/16) 模型"""
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_huge_patch14(**kwargs):
    """ViT-Huge (ViT-H/14) 模型"""
    model = VisionTransformer(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


# 多分支回归头
class MultiBranchRegressionHead(nn.Module):
    """为每个回归目标创建独立的分支"""
    def __init__(self, embed_dim, num_outputs):
        super().__init__()
        self.num_outputs = num_outputs
        
        # 共享特征提取层
        self.shared_layers = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # 为每个输出创建独立分支
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim // 4),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(embed_dim // 4, 1)
            ) for _ in range(num_outputs)
        ])
    
    def forward(self, x):
        # 共享特征
        shared_features = self.shared_layers(x)
        
        # 每个分支独立处理
        outputs = []
        for branch in self.branches:
            outputs.append(branch(shared_features))
        
        return torch.cat(outputs, dim=1)

# 注意力池化回归头
class AttentionPoolingRegressionHead(nn.Module):
    """使用注意力机制来池化特征"""
    def __init__(self, embed_dim, num_outputs):
        super().__init__()
        
        # 注意力权重计算
        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads=8, dropout=0.1, batch_first=True
        )
        
        # 可学习的查询向量
        self.query = nn.Parameter(torch.randn(1, num_outputs, embed_dim))
        
        # 最终的回归层
        self.regression_layers = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, 1)
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # 扩展查询向量
        query = self.query.expand(batch_size, -1, -1)
        
        # 将单个特征向量扩展为序列
        key_value = x.unsqueeze(1).expand(-1, self.query.size(1), -1)
        
        # 注意力计算
        attended_features, _ = self.attention(query, key_value, key_value)
        
        # 对每个查询应用回归层
        outputs = []
        for i in range(attended_features.size(1)):
            output = self.regression_layers(attended_features[:, i, :])
            outputs.append(output)
        
        return torch.cat(outputs, dim=1)

# 残差回归头
class ResidualRegressionHead(nn.Module):
    """带有残差连接的回归头"""
    def __init__(self, embed_dim, num_outputs):
        super().__init__()
        
        self.layers = nn.ModuleList([
            self._make_residual_block(embed_dim, embed_dim),
            self._make_residual_block(embed_dim, embed_dim // 2),
            self._make_residual_block(embed_dim // 2, embed_dim // 4),
        ])
        
        self.final_layer = nn.Linear(embed_dim // 4, num_outputs)
        
    def _make_residual_block(self, in_dim, out_dim):
        return nn.ModuleDict({
            'norm1': nn.LayerNorm(in_dim),
            'linear1': nn.Linear(in_dim, out_dim),
            'activation1': nn.GELU(),
            'dropout1': nn.Dropout(0.1),
            'norm2': nn.LayerNorm(out_dim),
            'linear2': nn.Linear(out_dim, out_dim),
            'activation2': nn.GELU(),
            'dropout2': nn.Dropout(0.1),
            'shortcut': nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        })
    
    def forward(self, x):
        for layer in self.layers:
            residual = layer['shortcut'](x)
            
            out = layer['norm1'](x)
            out = layer['linear1'](out)
            out = layer['activation1'](out)
            out = layer['dropout1'](out)
            
            out = layer['norm2'](out)
            out = layer['linear2'](out)
            out = layer['activation2'](out)
            out = layer['dropout2'](out)
            
            x = out + residual
        
        return self.final_layer(x)