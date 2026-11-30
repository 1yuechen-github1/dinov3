import os
import argparse
import numpy as np
import torch
from torchvision import transforms
import cv2
from PIL import Image
import json
import base64
from models_segvit_MoME import create_mome_model
import matplotlib.pyplot as plt
from tqdm import tqdm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def img_to_base64(img_path):
    """将图像转换为base64编码"""
    with open(img_path, 'rb') as f:
        img_data = f.read()
    base64_str = base64.b64encode(img_data).decode('utf-8')
    return base64_str

def get_img_dimensions(img_path):
    """获取图像尺寸"""
    img = Image.open(img_path)
    return img.height, img.width

def preprocess_image(img_path, img_size=224):
    """预处理图像用于模型输入"""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(img_path).convert('RGB')
    orig_size = (img.height, img.width)  # 原始尺寸
    img_tensor = transform(img)
    return img_tensor.unsqueeze(0), orig_size

def adaptive_polygon_simplification(contour, target_points=30, min_epsilon=0.1, max_epsilon=10.0, max_iterations=50):
    """自适应调整epsilon以获得目标点数的多边形"""
    # 初始epsilon值
    epsilon_low = min_epsilon
    epsilon_high = max_epsilon
    best_approx = None
    best_diff = float('inf')
    
    for i in range(max_iterations):
        # 当前epsilon值
        epsilon = (epsilon_low + epsilon_high) / 2.0
        
        # 简化轮廓
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points_count = len(approx)
        
        # 检查点数是否接近目标
        diff = abs(points_count - target_points)
        
        # 保存最接近目标点数的结果
        if diff < best_diff:
            best_diff = diff
            best_approx = approx
        
        # 如果已经很接近目标点数，直接返回
        if diff <= 2:  # 允许±2个点的误差
            return approx
        
        # 二分搜索调整epsilon
        if points_count > target_points:  # 点太多，增大epsilon
            epsilon_low = epsilon
        else:  # 点太少，减小epsilon
            epsilon_high = epsilon
        
        # 如果搜索范围已经很小，终止搜索
        if epsilon_high - epsilon_low < 0.01:
            break
    
    return best_approx

def mask_to_polygon(mask, target_points=30, min_area=30):
    """将二值掩码转换为多边形表示，控制每个多边形约有30个点"""
    # 确保掩码是二值图像
    mask = (mask > 0.5).astype(np.uint8) * 255
    
    # 找到轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 根据面积过滤并简化轮廓
    polygons = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:  # 过滤小区域
            continue
            
        # 自适应简化轮廓点，目标约30个点
        approx = adaptive_polygon_simplification(contour, target_points=target_points)
        
        # 将轮廓转换为点列表
        points = approx.reshape(-1, 2).tolist()
        
        # 确保多边形至少有3个点
        if len(points) >= 3:
            polygons.append(points)
    
    return polygons

def resize_polygon(polygon, orig_size, model_size=(224, 224)):
    """将模型输出尺寸的多边形坐标调整为原始图像尺寸"""
    h_scale = orig_size[0] / model_size[0]
    w_scale = orig_size[1] / model_size[1]
    
    resized_polygon = []
    for point in polygon:
        x, y = point
        resized_polygon.append([x * w_scale, y * h_scale])
    
    return resized_polygon

def generate_labelme_json(img_path, polygons_dict, output_json_path, include_image_data=True):
    """生成Labelme格式的JSON文件"""
    # 获取图像尺寸
    img_height, img_width = get_img_dimensions(img_path)
    img_filename = os.path.basename(img_path)
    
    # 获取图像base64编码（可选）
    img_base64 = img_to_base64(img_path) if include_image_data else None
    
    # 构建JSON数据
    labelme_data = {
        "version": "5.2.1",
        "flags": {},
        "shapes": [],
        "imagePath": img_filename,
        "imageData":None,
        "imageHeight": img_height,
        "imageWidth": img_width
    }
    
    # 仅当需要时添加imageData
    if include_image_data:
        labelme_data["imageData"] = img_base64
    
    # 添加每个分割区域的多边形
    for label, polygons in polygons_dict.items():
        for polygon in polygons:
            shape = {
                "label": label,
                "points": polygon,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {}
            }
            labelme_data["shapes"].append(shape)
    
    # 保存JSON文件
    with open(output_json_path, 'w') as f:
        json.dump(labelme_data, f, indent=2)
    
    return output_json_path

def predict_segmentation(model, img_tensor, device):
    """使用模型预测分割掩码"""
    model.eval()
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        pred_masks, pred_cls = model(img_tensor)
        pred_probs = torch.sigmoid(pred_masks)
    
    return pred_probs.cpu().numpy()

def process_image(img_path, model, device, output_dir, threshold=0.5, 
                  target_points=30, min_area=30, visualize=True, 
                  include_image_data=False, maintain_dir_structure=True):
    """处理单张图像并生成Labelme JSON"""
    try:
        # 预处理图像
        img_tensor, orig_size = preprocess_image(img_path)
        
        # 模型预测
        pred_probs = predict_segmentation(model, img_tensor, device)
        
        # 获取掩码
        binary_masks = (pred_probs > threshold).astype(np.uint8)
        
        # 类别名称
        class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
        # 类别的中文名映射到JSON标签
        label_mapping = {
            'nianmo': 'nianmo',  # 黏膜
            'shanghedou': 'shanghedou',  # 上颌窦
            'doudigu': 'doudigu',  # 窦底骨
            'cebigu': 'cebigu'  # 侧壁骨
        }
        
        # 存储每个类别的多边形
        polygons_dict = {}
        
        # 处理每个类别的掩码
        for i, class_name in enumerate(class_names):
            mask = binary_masks[0, i]
            
            # 将掩码转换为多边形，控制约30个点
            polygons = mask_to_polygon(mask, target_points=target_points, min_area=min_area)
            
            # 将多边形坐标调整为原始图像尺寸
            resized_polygons = [resize_polygon(polygon, orig_size) for polygon in polygons]
            
            if resized_polygons:
                polygons_dict[label_mapping[class_name]] = resized_polygons
        
        # 确定输出JSON路径，保持原目录结构
        rel_path = os.path.relpath(os.path.dirname(img_path), os.path.commonprefix([img_path, output_dir])) if maintain_dir_structure else ""
        img_basename = os.path.splitext(os.path.basename(img_path))[0]
        
        # 创建目标子目录
        target_dir = os.path.join(output_dir, rel_path) if maintain_dir_structure else output_dir
        os.makedirs(target_dir, exist_ok=True)
        
        output_json_path = os.path.join(target_dir, f"{img_basename}.json")
        
        # 生成Labelme JSON
        generate_labelme_json(img_path, polygons_dict, output_json_path, include_image_data=include_image_data)
        
        # 可视化结果
        if visualize:
            viz_path = os.path.join(target_dir, f"{img_basename}_viz.png")
            
            plt.figure(figsize=(15, 10))
            
            # 显示原图
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.subplot(2, 3, 1)
            plt.imshow(img)
            plt.title("原始图像")
            plt.axis('off')
            
            # 显示分割结果
            for i, class_name in enumerate(class_names):
                plt.subplot(2, 3, i+2)
                mask = binary_masks[0, i]
                plt.imshow(mask, cmap='gray')
                plt.title(f"{class_name}")
                plt.axis('off')
            
            # 显示叠加结果
            plt.subplot(2, 3, 6)
            overlay = img.copy()
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]  # 不同类别的颜色
            
            for i, class_name in enumerate(class_names):
                if class_name in label_mapping and label_mapping[class_name] in polygons_dict:
                    color = colors[i % len(colors)]
                    for polygon in polygons_dict[label_mapping[class_name]]:
                        pts = np.array(polygon, np.int32)
                        pts = pts.reshape((-1, 1, 2))
                        cv2.polylines(overlay, [pts], True, color, 2)
            
            plt.imshow(overlay)
            plt.title("分割结果")
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(viz_path)
            plt.close()
        
        return output_json_path
    
    except Exception as e:
        print(f"处理图像 {img_path} 时出错: {e}")
        return None

def find_all_images(input_dir, recursive=True):
    """查找目录中的所有图像文件，支持递归查找"""
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    img_files = []
    
    if recursive:
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in img_extensions):
                    img_files.append(os.path.join(root, file))
    else:
        for file in os.listdir(input_dir):
            if any(file.lower().endswith(ext) for ext in img_extensions):
                img_files.append(os.path.join(input_dir, file))
    
    return img_files

def main():
    parser = argparse.ArgumentParser(description="使用MoME分割模型生成Labelme格式标注")
    parser.add_argument('--model_path', type=str, default=r'./seg_output_mome_1k_multicenters\best_model.pth', help='训练好的MoME模型路径')
    parser.add_argument('--input_dir', type=str, default=r'E:\CY\8.定量课题数据\1.多中心微调\2 预分割数据2.0', help='输入图像目录')
    parser.add_argument('--output_dir', type=str, default=r'E:\CY\8.定量课题数据\1.多中心微调\2 预分割数据2.0', help='输出JSON文件目录')
    parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值')
    parser.add_argument('--target_points', type=int, default=30, help='每个多边形的目标点数')
    parser.add_argument('--min_area', type=int, default=30, help='最小区域面积')
    parser.add_argument('--visualize', action='store_true', help='可视化分割结果')
    parser.add_argument('--include_image_data', action='store_true', help='在JSON中包含图像数据')
    parser.add_argument('--recursive', action='store_true', default=True, help='递归处理子目录')
    parser.add_argument('--maintain_structure', action='store_true', default=True, help='保持目录结构')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载模型
    print(f"加载模型: {args.model_path}")
    device = torch.device(args.device)
    
    try:
        # 尝试加载完整检查点
        checkpoint = torch.load(args.model_path, map_location=device,weights_only=False)
        if 'model_state_dict' in checkpoint:
            model = create_mome_model(device=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"成功加载模型检查点，最佳验证Dice: {checkpoint.get('best_val_dice', 'N/A')}")
        else:
            # 直接加载模型权重
            model = create_mome_model(device=device)
            model.load_state_dict(checkpoint)
            print("成功加载模型权重")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    model.to(device)
    model.eval()
    
    # 获取所有输入图像文件
    print(f"查找图像文件...")
    img_files = find_all_images(args.input_dir, recursive=args.recursive)
    
    if not img_files:
        print(f"未在 {args.input_dir} 中找到图像文件")
        return
    
    print(f"找到 {len(img_files)} 个图像文件，开始处理...")
    
    # 处理每个图像
    successful = 0
    failed = 0
    
    for img_path in tqdm(img_files, desc="处理图像"):
        try:
            output_json = process_image(
                img_path, model, device, args.output_dir,
                threshold=args.threshold,
                target_points=args.target_points,
                min_area=args.min_area,
                visualize=args.visualize,
                include_image_data=args.include_image_data,
                maintain_dir_structure=args.maintain_structure
            )
            
            if output_json:
                successful += 1
                # # 显示每10个文件一次进度信息，避免输出过多
                # if successful % 10 == 0:
                #     print(f"已成功处理 {successful} 个文件")
            else:
                failed += 1
                
        except Exception as e:
            print(f"处理 {img_path} 失败: {e}")
            failed += 1
    
    print(f"处理完成: 成功 {successful} 个, 失败 {failed} 个")
    print(f"结果保存在: {args.output_dir}")

if __name__ == "__main__":
    main()