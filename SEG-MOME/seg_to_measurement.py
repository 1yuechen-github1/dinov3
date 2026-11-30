import os
import json
import torch
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm  # 添加tqdm导入
from models_segvit import SegViT
from dataset_segmentation import build_segmentation_dataset
import sys
sys.path.append('./Qualitative measurement of maxillary sinus')
from contour_analyzer import ContourAnalyzer
from ExcelWriter import ExcelWriter

class SegmentationToMeasurement:
    """将分割结果转换为定量测量的桥接类"""
    
    def __init__(self, model_path, device='cuda'):
        self.device = device
        print("正在加载分割模型...")
        self.model = self._load_model(model_path)
        print("模型加载完成！")
        self.class_names = ['nianmo', 'shanghedou', 'doudigu', 'cebigu']
        
    def _load_model(self, model_path):
        """加载训练好的分割模型"""
        model = SegViT(mae_model_path=None, num_classes=4, inference_mode=True)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        return model
    
    def predict_single_image(self, image_path):
        """对单张图像进行分割预测"""
        # 加载并预处理图像
        image = Image.open(image_path).convert('RGB')
        
        # 这里需要与训练时相同的预处理
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            pred_masks, pred_cls = self.model(image_tensor)
            pred_masks = torch.sigmoid(pred_masks)
            pred_cls = torch.sigmoid(pred_cls)
        
        return pred_masks.cpu().numpy(), pred_cls.cpu().numpy(), image
    
    def masks_to_contours(self, masks, cls_probs, original_size, threshold=0.5, cls_threshold=0.5):
        """将分割掩码转换为轮廓点"""
        contours_dict = {}
        
        for i, class_name in enumerate(self.class_names):
            # 检查类别是否存在
            if cls_probs[0, i] < cls_threshold:
                continue
                
            # 获取掩码并调整到原始图像尺寸
            mask = masks[0, i]  # [224, 224]
            mask_resized = cv2.resize(mask, original_size, interpolation=cv2.INTER_LINEAR)
            
            # 二值化
            binary_mask = (mask_resized > threshold).astype(np.uint8)
            
            # 查找轮廓
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # 选择最大的轮廓
                largest_contour = max(contours, key=cv2.contourArea)
                # 转换为点列表格式 [[x1, y1], [x2, y2], ...]
                points = largest_contour.reshape(-1, 2).tolist()
                contours_dict[class_name] = points
        
        return contours_dict
    
    def create_labelme_json(self, image_path, contours_dict, output_path):
        """创建Labelme格式的JSON文件"""
        image = Image.open(image_path)
        
        labelme_data = {
            "version": "5.0.1",
            "flags": {},
            "shapes": [],
            "imagePath": os.path.basename(image_path),
            "imageData": None,
            "imageHeight": image.height,
            "imageWidth": image.width
        }
        
        # 添加每个类别的轮廓
        for class_name, points in contours_dict.items():
            shape = {
                "label": class_name,
                "points": points,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {}
            }
            labelme_data["shapes"].append(shape)
        
        # 保存JSON文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(labelme_data, f, ensure_ascii=False, indent=2)
    
    def process_image_and_measure(self, image_path, output_dir, excel_writer, pbar=None):
        """处理单张图像并进行定量测量"""
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # 更新进度条描述
        if pbar:
            pbar.set_description(f"处理: {image_name}")
        
        try:
            # 1. 模型预测
            masks, cls_probs, original_image = self.predict_single_image(image_path)
            
            # 2. 转换为轮廓点
            contours_dict = self.masks_to_contours(
                masks, cls_probs, 
                original_size=(original_image.width, original_image.height)
            )
            
            if not contours_dict:
                if pbar:
                    pbar.write(f"⚠️  警告: {image_name} 没有检测到任何轮廓")
                return False
            
            # 3. 创建临时的Labelme JSON文件
            temp_json_path = os.path.join(output_dir, f"{image_name}.json")
            self.create_labelme_json(image_path, contours_dict, temp_json_path)
            
            # 4. 使用原有的测量系统进行分析
            contour_analyzer = ContourAnalyzer(excel_writer)
            
            # 设置轮廓点
            for class_name, points in contours_dict.items():
                points_array = np.array(points, dtype=np.float32)
                if class_name == "doudigu":
                    contour_analyzer.doudigu_points = points_array
                elif class_name == "shanghedou":
                    contour_analyzer.shanghedou_points = points_array
                elif class_name == "cebigu":
                    contour_analyzer.cebigu = points_array
                elif class_name == "nianmo":
                    contour_analyzer.nianmo = points_array
            
            # 5. 执行测量并保存结果
            result_img_path = os.path.join(output_dir, f"{image_name}_result.jpg")
            result_img = contour_analyzer.draw_on_image(image_path, result_img_path)
            contour_analyzer.reset()
            
            # if pbar:
            #     pbar.write(f"✅ 完成测量: {image_name}")
            
            return True
            
        except Exception as e:
            if pbar:
                pbar.write(f"❌ 测量过程出错 {image_name}: {str(e)}")
            return False
    
    def batch_process_and_measure(self, image_dir, output_dir, excel_path):
        """批量处理图像并进行定量测量"""
        import shutil  # 添加文件复制功能
        
        print("🚀 开始批量处理...")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建失败图片存储目录
        failed_images_dir = os.path.join(output_dir, 'failed_images')
        os.makedirs(failed_images_dir, exist_ok=True)
        
        # 初始化Excel写入器
        print("📊 初始化Excel写入器...")
        excel_writer = ExcelWriter(excel_path)
        
        # 获取所有图像文件
        print("📁 扫描图像文件...")
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(image_dir) 
                              if f.lower().endswith(ext)])
        
        if not image_files:
            print("❌ 未找到任何图像文件！")
            return
        
        print(f"📋 找到 {len(image_files)} 张图像")
        
        # 统计变量
        success_count = 0
        failed_count = 0
        
        # 使用tqdm创建进度条
        with tqdm(total=len(image_files), 
                  desc="总体进度", 
                  unit="张",
                  ncols=100,
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
            
            # 处理每张图像
            for image_file in image_files:
                image_path = os.path.join(image_dir, image_file)
                
                # 处理单张图像
                success = self.process_image_and_measure(
                    image_path, output_dir, excel_writer, pbar
                )
                
                if success:
                    success_count += 1
                else:
                    failed_count += 1
                    # 复制失败的图片文件到专门的目录
                    failed_image_path = os.path.join(failed_images_dir, image_file)
                    shutil.copy2(image_path, failed_image_path)
                
                # 更新进度条
                pbar.update(1)
                
                # 更新后缀信息
                pbar.set_postfix({
                    '成功': success_count,
                    '失败': failed_count
                })
        
        # 输出最终统计结果
        print("\n" + "="*60)
        print("📊 处理结果统计:")
        print(f"   ✅ 成功处理: {success_count} 张")
        print(f"   ❌ 处理失败: {failed_count} 张")
        print(f"   📈 成功率: {success_count/(success_count+failed_count)*100:.1f}%")
        
        # 显示失败图片目录信息
        if failed_count > 0:
            print(f"   📁 失败图片已复制到: {failed_images_dir}")
        
        print("="*60)
        print(f"🎉 批量处理完成！")
        print(f"📁 结果保存在: {output_dir}")
        print(f"📊 测量数据保存在: {excel_path}")

def main():
    """主函数"""
    print("🔬 上颌窦分割结果定量测量系统")
    print("="*50)
    
    # 配置参数
    model_path = './segmentation_output/best_model.pth'  # 您的分割模型路径
    test_images_dir = './seg_label/test'  # 待测试的图像目录
    output_dir = './measurement_results/shanghedou_measurement'  # 输出目录
    excel_path = './measurement_results/测量数据_模型预测.xlsx'  # Excel结果文件
    
    # 显示配置信息
    print(f"📂 模型路径: {model_path}")
    print(f"📂 图像目录: {test_images_dir}")
    print(f"📂 输出目录: {output_dir}")
    print(f"📊 Excel文件: {excel_path}")
    print("-"*50)
    
    # 创建桥接器并执行批量处理
    try:
        bridge = SegmentationToMeasurement(model_path)
        bridge.batch_process_and_measure(test_images_dir, output_dir, excel_path)
    except Exception as e:
        print(f"❌ 程序执行出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()