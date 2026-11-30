import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
from models_segvit import SegViT, ATMDecoder,Upsampler,BoundaryRefine


class TopologyGuideGenerator(nn.Module):
    """拓扑引导图生成器"""
    def __init__(self, sigma=0.45):
        super().__init__()
        self.sigma = sigma
    
    def forward(self, shanghedou_prob, threshold=0.5):
        """
        Args:
            shanghedou_prob: (B, H, W) - 上颌窦概率图
            threshold: 二值化阈值
        Returns:
            guide_map: (B, H, W) - 拓扑引导图
        """
        B, H, W = shanghedou_prob.shape
        guide_maps = []
        
        for i in range(B):
            # 转换为numpy进行处理
            prob_map = shanghedou_prob[i].detach().cpu().numpy().astype(np.float32)  # 确保float32类型
            
            # 二值化
            binary_mask = (prob_map > threshold).astype(np.float32)  # 使用float32
            
            # 距离变换
            distance_map = distance_transform_edt(binary_mask).astype(np.float32)  # 确保float32
            
            # 生成权重图：距离边界越近权重越高
            if distance_map.max() > 0:
                # 归一化距离
                normalized_dist = distance_map / distance_map.max()
                # 使用高斯函数转换：exp(-d²/2σ²)
                guide_map = np.exp(-(normalized_dist ** 2) / (2 * self.sigma ** 2)).astype(np.float32)
                # 只保留窦腔内部的权重
                guide_map = guide_map * binary_mask
            else:
                guide_map = binary_mask
            
            # 转换为tensor时确保类型和设备正确
            guide_tensor = torch.from_numpy(guide_map).float().to(shanghedou_prob.device)
            guide_maps.append(guide_tensor)
        
        return torch.stack(guide_maps)

class NianmoRefinementModule(nn.Module):
    """黏膜精细化模块 - 在特征层面直接引导"""
    def __init__(self, embed_dim=1024):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.feature_fusion = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.ReLU()
        )

        # 复用上采样和边界细化模块
        self.upsampler = Upsampler(embed_dim)
        self.boundary_refine = BoundaryRefine()
        
        # 特征层面的引导增强
        self.feature_enhancement_layer = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, patch_features, guide_map):
        """
        Args:
            patch_features: (B, N, D) - MAE编码器特征
            guide_map: (B, H, W) - 拓扑引导图
        Returns:
            refined_mask: (B, 1, H, W) - 精细化黏膜掩码
        """
        B, N, D = patch_features.shape
        patch_h = patch_w = int(N ** 0.5)  # 14
        
        # 1. 将patch特征重塑为2D特征图
        features_2d = patch_features.permute(0, 2, 1).reshape(B, D, patch_h, patch_w)  # (B, D, 14, 14)
        
        # 2. 将引导图下采样到与特征图相同的尺寸
        guide_attention = F.interpolate(
            guide_map.unsqueeze(1), 
            size=(patch_h, patch_w), 
            mode='bilinear', 
            align_corners=False
        )  # (B, 1, 14, 14)
        
        # 3. 特征增强
        enhanced_features = self.feature_enhancement_layer(features_2d)  # (B, D, 14, 14)
        
        # 4. 直接在特征层面进行加权（引导）
        guided_features = features_2d * enhanced_features * guide_attention
        
        # 5. 添加残差连接
        guided_features = guided_features + features_2d * 0.5
        
        # 6. 转换回patch格式并应用特征融合（复用原始设计）
        guided_patches = guided_features.permute(0, 2, 3, 1).reshape(B, patch_h, patch_w, D)  # (B, 14, 14, D)
        fused_features = self.feature_fusion(guided_patches)  # (B, 14, 14, D//4)
        
        # 7. 转换为上采样格式
        fused_features = fused_features.permute(0, 3, 1, 2)  # (B, D//4, 14, 14)
        
        # 8. 上采样和边界细化
        upsampled_features = self.upsampler(fused_features)  # (B, 1, 224, 224)
        refined_mask = self.boundary_refine(upsampled_features)
        
        return refined_mask


class RefinedSegViT(SegViT):
    """精细化的SegViT模型，增加黏膜二次精细化功能"""
    def __init__(self, mae_model_path, num_classes=4, inference_mode=False, use_refinement=True):
        # 调用父类初始化，但先不创建decoder
        super().__init__(mae_model_path, num_classes, inference_mode)
        
        # 精细化相关组件
        self.use_refinement = use_refinement
        if use_refinement:
            self.topology_guide_gen = TopologyGuideGenerator(sigma=2.0)
            self.nianmo_refiner = NianmoRefinementModule(embed_dim=1024)
    
    def forward(self, x, apply_gating=True, cls_threshold=0.5, use_refinement=None):
        """
        Args:
            x: 输入图像, shape: (B, 3, 224, 224)
            apply_gating: 是否对黏膜应用分类门控
            cls_threshold: 黏膜分类阈值
            use_refinement: 是否使用精细化，None时使用初始化设置
        Returns:
            masks: 分割掩码, shape: (B, num_classes, 224, 224)
            cls_probs: 类别存在概率, shape: (B, num_classes)
            initial_masks: 初始分割结果（仅在使用精细化时返回）
        """
        if use_refinement is None:
            use_refinement = self.use_refinement
        
        # 编码器前向传播 - 移除torch.no_grad()让梯度可以流动
        # 获取patch embeddings
        patch_features = self.encoder.patch_embed(x)
        
        # 添加位置编码
        patch_features = patch_features + self.encoder.pos_embed[:, 1:, :]
        
        # 通过Transformer块
        for blk in self.encoder.blocks:
            patch_features = blk(patch_features)
        
        # 层归一化
        patch_features = self.encoder.norm(patch_features)
        
        # 基础分割
        initial_masks, cls_probs = self.decoder(patch_features)
        
        if not use_refinement:
            # 不使用精细化，直接返回基础结果
            if apply_gating:
                nianmo_mask = (cls_probs[:, 0] > cls_threshold).float()
                initial_masks[:, 0:1, :, :] = initial_masks[:, 0:1, :, :] * nianmo_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            return initial_masks, cls_probs
        
        # 使用精细化
        # 第二步：生成拓扑引导图
        shanghedou_prob = torch.sigmoid(initial_masks[:, 1, :, :])  # 上颌窦概率图
        guide_map = self.topology_guide_gen(shanghedou_prob)
        
        # 第三步：黏膜精细化
        refined_nianmo = self.nianmo_refiner(patch_features, guide_map)
        
        # 第四步：整合结果
        final_masks = initial_masks.clone()
        final_masks[:, 0:1, :, :] = refined_nianmo  # 替换黏膜通道
        
        # 应用分类门控
        if apply_gating:
            nianmo_mask = (cls_probs[:, 0] > cls_threshold).float()
            final_masks[:, 0:1, :, :] = final_masks[:, 0:1, :, :] * nianmo_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        return final_masks, cls_probs, initial_masks

    def load_pretrained_weights(self, model_path, device, load_refinement=False):
        """加载预训练权重"""
        checkpoint = torch.load(model_path, map_location=device)
        
        if load_refinement:
            # 加载包含精细化模块的完整权重
            self.load_state_dict(checkpoint['model_state_dict'])
            print("加载完整精细化模型权重")
        else:
            pretrained_dict = checkpoint['model_state_dict']

            #权重加载核查
            missing_keys, unexpected_keys = self.load_state_dict(pretrained_dict, strict=False)
            if missing_keys:
                print(f"缺少权重: {missing_keys}")
            if unexpected_keys:
                print(f"意外的权重: {unexpected_keys}")
            print(f"加载基础模型权重，跳过精细化模块。")
    
    def freeze_base_model(self):
        """冻结基础模型参数，只训练精细化模块"""
        self._freeze_base = True  # 标记冻结
        # 先切到eval，防止BN更新
        self.encoder.eval()
        self.decoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False
        # 精细化模块可训练
        if hasattr(self, 'topology_guide_gen'):
            for p in self.topology_guide_gen.parameters():
                p.requires_grad = True
        if hasattr(self, 'nianmo_refiner'):
            for p in self.nianmo_refiner.parameters():
                p.requires_grad = True
        print("已冻结基础模型，只训练精细化模块")

    def unfreeze_all(self):
        self._freeze_base = False
        super().train(True)
        for p in self.parameters():
            p.requires_grad = True
        print("已解冻所有参数")

    def train(self, mode: bool = True):
        """覆写train：当_base冻结时，保持encoder/decoder为eval，避免BN统计漂移"""
        super().train(mode)
        if getattr(self, "_freeze_base", False):
            # 冻结时，每次进入训练都强制eval
            self.encoder.eval()
            self.decoder.eval()
        return self
    
def create_refined_model(base_model_path=None, device='cuda', use_refinement=True):
    """创建精细化模型的便捷函数"""
    model = RefinedSegViT(
        mae_model_path=None,  # 不在初始化时加载MAE权重
        num_classes=4,
        inference_mode=False,
        use_refinement=use_refinement
    )
    
    if base_model_path:
        model.load_pretrained_weights(base_model_path, device, load_refinement=False)
    
    model.to(device)
    return model