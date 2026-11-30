import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models_segvit_MoME import MoMESegViT, create_mome_model
from models_segvit_refine import TopologyGuideGenerator, NianmoRefinementModule

class ConnectivityModule(nn.Module):
    """增强连通性的后处理模块"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.kernel_size = kernel_size
        
        # 连通性卷积 - 大内核感受野有助于连通性
        self.conn_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=kernel_size, padding=kernel_size//2),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=kernel_size, padding=kernel_size//2),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: 输入的预测掩码 (B, 1, H, W)
        Returns:
            enhanced: 增强连通性后的掩码 (B, 1, H, W)
        """
        return self.conn_conv(x)

class SimpleRefinementModule(nn.Module):
    """简化的黏膜精细化模块，只使用两层特征和拓扑引导"""
    def __init__(self, embed_dim=1024, hidden_dim=256, img_size=224):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.img_size = img_size
        
        # 只使用两层特征的投影（最深层和最浅层）
        self.proj_deep = nn.Sequential(  # 最深层特征（layer_24）
            nn.Linear(embed_dim, hidden_dim//2),
            nn.GELU(),
            nn.Linear(hidden_dim//2, hidden_dim//2)
        )
        
        self.proj_shallow = nn.Sequential(  # 最浅层特征（layer_6）
            nn.Linear(embed_dim, hidden_dim//2),
            nn.GELU(),
            nn.Linear(hidden_dim//2, hidden_dim//2)
        )
        
        # 简化的特征融合层
        self.fusion_layer = nn.Conv2d(hidden_dim, hidden_dim//2, kernel_size=3, padding=1)
        
        # 简化的上采样器（减少层数）
        self.upsampler = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim//2, hidden_dim//4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim//4, hidden_dim//4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim//4, hidden_dim//8, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_dim//8, hidden_dim//8, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )
        
        # 拓扑引导处理
        self.topology_processor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_dim//8, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # 原始预测处理
        self.prediction_processor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_dim//8, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # 融合层
        self.fusion_head = nn.Sequential(
            nn.Conv2d(hidden_dim//8 + hidden_dim//8 + 1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # 残差输出头 - 不直接输出掩码，而是输出对原始预测的残差调整
        self.residual_head = nn.Conv2d(32, 1, kernel_size=1)
        
    def _patch_to_feature_map(self, patch_features, h, w):
        """将patch特征转换为特征图"""
        B, N, C = patch_features.shape
        features_2d = patch_features.view(B, h, w, C)
        return features_2d.permute(0, 3, 1, 2)  # B, C, h, w
        
    def forward(self, multi_layer_features, topology_guide, original_prediction):
        """
        Args:
            multi_layer_features: 字典，包含不同层的特征
                - 'layer_6': (B, N, embed_dim) 浅层特征
                - 'layer_24': (B, N, embed_dim) 深层特征
            topology_guide: (B, H, W) 拓扑引导图
            original_prediction: (B, H, W) 原始黏膜预测
        Returns:
            refined_logits: (B, 1, H, W) 精细化后的黏膜logits
            intermediates: 包含中间结果的字典
        """
        # 获取尺寸信息
        B = multi_layer_features['layer_24'].shape[0]
        N = multi_layer_features['layer_24'].shape[1]  # patch数量
        patch_h = patch_w = int(N ** 0.5)  # 通常是14x14
        H, W = topology_guide.shape[1:]  # 输出分辨率
        
        # 1. 只投影两层特征
        proj_deep = self.proj_deep(multi_layer_features['layer_24'])
        proj_shallow = self.proj_shallow(multi_layer_features['layer_6'])
        
        # 2. 转换为特征图
        feat_deep = self._patch_to_feature_map(proj_deep, patch_h, patch_w)    # (B, hidden_dim//2, 14, 14)
        feat_shallow = self._patch_to_feature_map(proj_shallow, patch_h, patch_w)  # (B, hidden_dim//2, 14, 14)
        
        # 3. 简化的特征融合（直接拼接然后融合）
        combined_features = torch.cat([feat_deep, feat_shallow], dim=1)  # (B, hidden_dim, 14, 14)
        fused_features = self.fusion_layer(combined_features)  # (B, hidden_dim//2, 14, 14)
        
        # 4. 上采样到原始分辨率
        upsampled_features = self.upsampler(fused_features)  # (B, hidden_dim//8, H, W)
        
        # 5. 处理拓扑引导和原始预测
        topology_features = self.topology_processor(topology_guide.unsqueeze(1))
        prediction_features = self.prediction_processor(original_prediction.unsqueeze(1))
        
        # 6. 最终融合
        fusion_input = torch.cat([
            upsampled_features,
            topology_features,
            original_prediction.unsqueeze(1)  # 直接使用原始预测作为引导
        ], dim=1)
        
        fused_features = self.fusion_head(fusion_input)
        
        # 7. 残差输出 - 只预测对原始预测的调整量
        residual = self.residual_head(fused_features)
        
        # 8. 添加到原始预测上 - 确保保留原始预测中好的部分
        refined_logits = residual + torch.logit(
            original_prediction.unsqueeze(1).clamp(min=0.01, max=0.99)
        )
        
        # 返回中间结果用于可视化
        intermediates = {
            'features': upsampled_features,
            'residual': residual,
            'topology_features': topology_features,
            'prediction_features': prediction_features
        }
        
        return refined_logits, intermediates

class SegmentationRefiner(nn.Module):
    """简化的分割精细化模型，移除ViG，只使用两层特征和拓扑引导"""
    def __init__(self, trained_mome_model_path=None, refiner_weights_path=None, device='cuda', inference_mode=False):
        super().__init__()
        
        # 1. 创建基础模型
        self.base_model = create_mome_model(base_model_path=None, device=device)
        
        # 2. 实例化拓扑引导生成器
        self.guide_generator = TopologyGuideGenerator(sigma=0.45)
        
        # 3. 使用简化的精细化模块
        self.refiner = SimpleRefinementModule(
            embed_dim=1024,
            hidden_dim=256,
            img_size=224
        )
        
        # 4. 连通性增强模块
        self.connectivity_enhancer = ConnectivityModule(kernel_size=7)
        
        # 根据不同模式处理模型权重
        if inference_mode and refiner_weights_path:
            print(f"推理模式：直接加载完整的精细化模型权重: {refiner_weights_path}")
            try:
                checkpoint = torch.load(refiner_weights_path, map_location=device, weights_only=False)
                
                # 检查点结构检查
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.load_state_dict(checkpoint['model_state_dict'])
                    print("精细化模型权重加载成功")
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    self.load_state_dict(checkpoint['state_dict'])
                    print("精细化模型权重加载成功 (state_dict格式)")
                else:
                    print("直接加载state_dict格式")
                    self.load_state_dict(checkpoint)
                
                # 在推理模式下冻结所有参数
                for param in self.parameters():
                    param.requires_grad = False
                    
            except Exception as e:
                print(f"精细化模型权重加载失败: {e}")
                
        elif trained_mome_model_path:
            # 先加载基础模型权重，用于训练新的精细化模型
            print(f"训练模式：加载基础MoME模型权重: {trained_mome_model_path}")
            try:
                checkpoint = torch.load(trained_mome_model_path, map_location=device, weights_only=False)
                
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.base_model.load_state_dict(checkpoint['model_state_dict'])
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    self.base_model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.base_model.load_state_dict(checkpoint)
                    
                print("基础MoME模型权重加载成功")
                
                # 冻结基础模型参数
                self.base_model.eval()
                for param in self.base_model.parameters():
                    param.requires_grad = False
                    
            except Exception as e:
                print(f"基础模型权重加载失败: {e}")
        else:
            print("训练模式：使用随机初始化的权重")
            # 仍然冻结基础模型以专注于训练精细化部分
            self.base_model.eval()
            for param in self.base_model.parameters():
                param.requires_grad = False

    def forward(self, x, return_intermediates=False, apply_gating=True, cls_threshold=0.4):
        """
        Args:
            x: 原始输入图像 (B, 3, 224, 224)
            return_intermediates: 是否返回中间结果
            apply_gating: 是否应用门控
            cls_threshold: 分类阈值
        Returns:
            final_masks_prob: 精修后的掩码概率图 (B, 4, H, W)
            cls_probs: 分类概率
            [可选] intermediates: 包含中间结果的字典
        """
        # 1. 获取初步分割结果和多层特征
        with torch.no_grad():
            initial_masks_logits, cls_probs, intermediates = self.base_model(
                x, return_intermediates=True, apply_gating=False, cls_threshold=cls_threshold
            )
            multi_layer_features = {
                'layer_6': intermediates['multi_layer_features']['layer_6'],
                'layer_24': intermediates['multi_layer_features']['layer_24']
            }  # 只保留两层特征
            
            initial_masks_prob = torch.sigmoid(initial_masks_logits)
            shanghedou_prob = initial_masks_prob[:, 1, :, :]
            nianmo_prob = initial_masks_prob[:, 0, :, :]
        
        # 2. 生成拓扑引导图
        topology_guide = self.guide_generator(shanghedou_prob)  # (B, H, W)
        
        # 3. 使用简化精细化模块处理黏膜分割
        refined_nianmo_logits, refiner_intermediates = self.refiner(
            multi_layer_features=multi_layer_features,
            topology_guide=topology_guide,
            original_prediction=nianmo_prob
        )
        
        # 4. 应用连通性增强
        refined_nianmo_prob = torch.sigmoid(refined_nianmo_logits)
        connected_nianmo_prob = self.connectivity_enhancer(refined_nianmo_prob)
        
        # 5. 整合最终结果
        final_masks_prob = initial_masks_prob.clone()
        final_masks_prob[:, 0, :, :] = connected_nianmo_prob.squeeze(1)
        
        # 应用门控
        if apply_gating:
            nianmo_gate = (cls_probs[:, 0] > cls_threshold).float().view(-1, 1, 1)
            final_masks_prob[:, 0, :, :] = final_masks_prob[:, 0, :, :] * nianmo_gate
        
        if return_intermediates:
            return final_masks_prob, cls_probs, {
                'initial_masks_prob': initial_masks_prob,
                'topology_guide': topology_guide,
                'refined_nianmo_prob': refined_nianmo_prob.squeeze(1),
                'connected_nianmo_prob': connected_nianmo_prob.squeeze(1),
                'features': refiner_intermediates['features'],
                'residual': refiner_intermediates['residual'],
                'cls_probs': cls_probs
            }

        return final_masks_prob, cls_probs

def create_refiner_model(trained_mome_path=None, refiner_weights_path=None, device='cuda', inference_mode=False):
    """创建精细化模型的便捷函数
    
    Args:
        trained_mome_path: 预训练的MoME模型路径 (如果未提供refiner_weights_path则使用)
        refiner_weights_path: 完整的精细化模型权重路径 (推理模式优先使用)
        device: 使用的设备
        inference_mode: 是否为推理模式，设置为True时会冻结所有参数
    """
    model = SegmentationRefiner(
        trained_mome_model_path=trained_mome_path,
        refiner_weights_path=refiner_weights_path,
        device=device,
        inference_mode=inference_mode
    )
    
    # 模型已在初始化时处理了参数冻结，此处可以省略
    if inference_mode:
        model.eval()
            
    model.to(device)
    return model