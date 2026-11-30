import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import models_mae

class Upsampler(nn.Module):
    """可复用的上采样网络"""
    def __init__(self, embed_dim=1024):
        super().__init__()
        self.upsampler = nn.Sequential(
            nn.ConvTranspose2d(embed_dim // 4, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )
    
    def forward(self, x):
        return self.upsampler(x)

class BoundaryRefine(nn.Module):
    """可复用的边界细化模块"""
    def __init__(self):
        super().__init__()
        self.boundary_refine = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
    
    def forward(self, x):
        return self.boundary_refine(x)

class ATMDecoder(nn.Module):
    """注意力转掩码解码器"""
    def __init__(self, embed_dim=1024, num_classes=4, img_size=224):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.img_size = img_size
        self.patch_size = 16
        self.num_patches = (img_size // self.patch_size) ** 2
        
        # 类别查询向量
        self.class_tokens = nn.Parameter(torch.randn(num_classes, embed_dim))
        
        # 多头交叉注意力
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=16, batch_first=True)
        
        # 类别存在性预测
        # self.cls_head = nn.Linear(embed_dim, num_classes)
        
        # 只为黏膜(nianmo)创建分类头 - 索引0是nianmo
        self.nianmo_cls_head = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),  # 防止过拟合
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)  # 最终输出层不需要激活函数
        )
        
        # 初始化MLP各层
        for m in self.nianmo_cls_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        # 特别处理最后一层的偏置，使初始预测偏向负面（保守预测）
        if isinstance(self.nianmo_cls_head[-1], nn.Linear):
            nn.init.constant_(self.nianmo_cls_head[-1].bias, -2.0)

        # 多尺度特征融合
        self.feature_fusion = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Linear(embed_dim // 2, embed_dim // 4),
                nn.ReLU()
            ) for _ in range(num_classes)  # num_class个不同尺度
        ])
        # 上采样网络
        self.upsampler = Upsampler(embed_dim=embed_dim)
        
        # 边界细化模块
        self.boundary_refine = BoundaryRefine()

    def forward(self, patch_tokens):
        """
        Args:
            patch_tokens: (B, N, D) where N=196 for 14x14 patches
        """
        B, N, D = patch_tokens.shape
        patch_h = patch_w = int(N ** 0.5)  # 14
        
        # 扩展类别查询
        class_queries = self.class_tokens.unsqueeze(0).expand(B, -1, -1)
        
        # 交叉注意力
        attn_output, attn_weights = self.cross_attn(
            query=class_queries,
            key=patch_tokens,
            value=patch_tokens
        )
        
        # 只为黏膜计算分类概率
        nianmo_feature = attn_output[:, 0, :]  # 黏膜是第0个类别
        nianmo_prob = torch.sigmoid(self.nianmo_cls_head(nianmo_feature)).squeeze(-1)  # (B,)
        
        # 为所有类别创建分类概率张量
        cls_probs = torch.ones(B, self.num_classes).to(patch_tokens.device)
        cls_probs[:, 0] = nianmo_prob  # 只有黏膜使用预测概率，其他类别设为1.0
        
        # 生成掩码（保持原有逻辑）
        masks = []
        for i in range(self.num_classes):
            # 获取第i类的注意力权重
            class_attn = attn_weights[:, i, :]  # (B, N)
            
            # 重塑为特征图
            attn_map = class_attn.view(B, patch_h, patch_w)  # (B, 14, 14)
            
            # 应用特征融合
            patch_features = patch_tokens.view(B, patch_h, patch_w, D)  # (B, 14, 14, D)
            fused_features = self.feature_fusion[i](patch_features)  # (B, 14, 14, D//4)
            
            # 调整维度用于上采样
            fused_features = fused_features.permute(0, 3, 1, 2)  # (B, D//4, 14, 14)
            
            # 渐进式上采样
            upsampled = self.upsampler(fused_features)  # (B, 1, 224, 224)
            
            # 边界细化
            refined_mask = self.boundary_refine(upsampled)  # (B, 1, 224, 224)
            
            # 只对黏膜应用分类概率过滤
            if i == 0:  # 黏膜
                refined_mask = refined_mask * cls_probs[:, i:i+1, None, None]
            # 其他类别不进行分类过滤
            
            masks.append(refined_mask)
        
        masks = torch.cat(masks, dim=1)  # (B, num_classes, 224, 224)
        
        return masks, cls_probs

class SegViT(nn.Module):
    """完整的分割模型"""
    def __init__(self, mae_model_path, num_classes=4, inference_mode=False):
        super().__init__()
        self.num_classes = num_classes
        
        # 加载预训练的MAE模型作为编码器
        self.encoder = models_mae.mae_vit_large_patch16()
        
        # # 加载预训练权重
        # checkpoint = torch.load(mae_model_path, map_location='cpu', weights_only=False)
        # self.encoder.load_state_dict(checkpoint['model'], strict=False)
        
        # # 冻结编码器参数
        # for param in self.encoder.parameters():
        #     param.requires_grad = False
        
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
                return 
        else:
            print("训练模式：使用随机初始化的MAE编码器")
            # 从头训练时，可以解冻编码器
            for param in self.encoder.parameters():
                param.requires_grad = True

        # 创建ATM解码器
        self.decoder = ATMDecoder(embed_dim=1024, num_classes=num_classes)
        
        # 类别名称映射
        self.class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
        
    def forward(self, x,  apply_gating=True, cls_threshold=0.5):
        """
        Args:
            x: 输入图像, shape: (B, 3, 224, 224)
        Returns:
            masks: 分割掩码, shape: (B, num_classes, 224, 224)
            cls_probs: 类别存在概率, shape: (B, num_classes)
        """
        # 编码器前向传播
        with torch.no_grad():
            # 获取patch embeddings
            x = self.encoder.patch_embed(x)
            
            # 添加位置编码
            x = x + self.encoder.pos_embed[:, 1:, :]
            
            # 通过Transformer块
            for blk in self.encoder.blocks:
                x = blk(x)
            
            # 层归一化
            x = self.encoder.norm(x)
        
        # 解码器前向传播
        masks, cls_probs = self.decoder(x)
        # 应用分类门控
        if apply_gating:
            nianmo_mask = (cls_probs[:, 0] > cls_threshold).float()  # 只检查黏膜
            masks[:, 0:1, :, :] = masks[:, 0:1, :, :] * nianmo_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    
        return masks, cls_probs
    # def forward(self, x):
    #     """
    #     Args:
    #         x: [B, 3, 224, 224] - 输入图像
    #     Returns:
    #         masks: [B, num_classes, 224, 224] - 分割掩码
    #         class_probs: [B, num_classes] - 类别存在概率
    #     """
    #     B, _, H, W = x.shape
        
    #     # 使用MAE编码器提取特征（不使用masking）
    #     with torch.no_grad():
    #         # MAE的forward_encoder方法只进行编码，不做masking和解码
    #         latent, mask, ids_restore = self.encoder.forward_encoder(x, mask_ratio=0.0)
    #         # latent: [B, N+1, D] 其中N是patch数量，+1是CLS token
        
    #     # 移除CLS token，只保留patch tokens
    #     patch_features = latent[:, 1:, :]  # [B, N, D]
        
    #     # 通过ATM解码器生成掩码
    #     masks, class_probs = self.decoder(patch_features)
    #
    #     return masks, class_probs