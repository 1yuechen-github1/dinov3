import torch
import torch.nn as nn
import torch.nn.functional as F
from models_segvit import SegViT
from dataset_segmentation import build_segmentation_dataset
from torch.utils.data import DataLoader

class DebugLoss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, pred_masks, gt_masks, pred_cls, gt_cls):
        # 只使用最简单的BCE损失
        mask_loss = F.binary_cross_entropy_with_logits(pred_masks, gt_masks)
        cls_loss = F.binary_cross_entropy_with_logits(pred_cls, gt_cls)
        return mask_loss + 0.1 * cls_loss

def debug_model():
    # 加载模型
    model = SegViT(mae_model_path='./output_dir/checkpoint-399.pth', num_classes=4)
    model.cuda()
    model.train()
    
    # 创建简单数据
    dummy_input = torch.randn(2, 3, 224, 224).cuda()
    dummy_masks = torch.randint(0, 2, (2, 4, 224, 224)).float().cuda()
    dummy_cls = torch.randint(0, 2, (2, 4)).float().cuda()
    
    # 测试前向传播
    try:
        pred_masks, pred_cls = model(dummy_input)
        print(f"✓ Forward pass success")
        print(f"  Pred masks shape: {pred_masks.shape}")
        print(f"  Pred cls shape: {pred_cls.shape}")
        
        # 测试损失计算
        criterion = DebugLoss()
        loss = criterion(pred_masks, dummy_masks, pred_cls, dummy_cls)
        print(f"✓ Loss calculation success: {loss.item():.4f}")
        
        # 测试反向传播
        loss.backward()
        print(f"✓ Backward pass success")
        
        # 检查梯度
        grad_norm = 0
        for param in model.atm_decoder.parameters():
            if param.grad is not None:
                grad_norm += param.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5
        print(f"✓ Gradient norm: {grad_norm:.6f}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    debug_model()