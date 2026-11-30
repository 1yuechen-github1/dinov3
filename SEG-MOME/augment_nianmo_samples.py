import os
import json
import cv2
import numpy as np
from tqdm import tqdm
import random
import shutil
import base64
import copy
from scipy.ndimage import gaussian_filter, map_coordinates


def has_nianmo(json_path):
    """判断json标注文件是否包含黏膜"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for shape in data.get('shapes', []):
        if shape.get('label', '') == 'nianmo':
            return True
    return False


def transform_points(points, transform_type, img_shape, M=None,
                     displacement_field=None):
    """根据变换类型转换多边形的点坐标"""
    h, w = img_shape[:2]
    new_points = np.array(points, dtype=np.float32).copy()

    if len(new_points) == 0:
        return points

    if transform_type in ['flip_h', 'rotate', 'crop']:
        # 使用仿射矩阵
        ones = np.ones((new_points.shape[0], 1))
        pts_homo = np.hstack([new_points, ones])
        new_points = np.dot(M, pts_homo.T).T

    elif transform_type == 'elastic':
        dx = displacement_field[:, :, 0]
        dy = displacement_field[:, :, 1]
        coords_x = new_points[:, 0]
        coords_y = new_points[:, 1]
        disp_x = map_coordinates(dx, [coords_y, coords_x], order=1, mode='reflect')
        disp_y = map_coordinates(dy, [coords_y, coords_x], order=1, mode='reflect')
        new_points[:, 0] += disp_x
        new_points[:, 1] += disp_y

    return new_points.tolist()


def image_to_base64(img_path):
    """将图像转换为base64编码"""
    with open(img_path, 'rb') as f:
        img_data = f.read()
    return base64.b64encode(img_data).decode('utf-8')


def apply_elastic_transform(image, alpha=40, sigma=4, random_state=None):
    """应用弹性形变"""
    if random_state is None:
        random_state = np.random.RandomState(None)

    shape = image.shape
    dx = gaussian_filter((random_state.rand(*shape[:2]) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((random_state.rand(*shape[:2]) * 2 - 1), sigma) * alpha

    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (np.reshape(y + dy, (-1,)), np.reshape(x + dx, (-1,)))

    displacement_field = np.stack([dx, dy], axis=-1)

    warped = np.stack([
        map_coordinates(image[..., c], indices, order=1, mode='reflect').reshape(shape[:2])
        for c in range(shape[2])
    ], axis=-1)

    return warped.astype(image.dtype), displacement_field


def adjust_brightness_contrast(image, brightness=0, contrast=0):
    """调整图像的亮度和对比度"""
    img = image.copy()

    if brightness != 0:
        if brightness > 0:
            shadow, highlight = brightness, 255
        else:
            shadow, highlight = 0, 255 + brightness
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow
        img = cv2.addWeighted(img, alpha_b, img, 0, gamma_b)

    if contrast != 0:
        f = 131 * (contrast + 127) / (127 * (131 - contrast))
        alpha_c = f
        gamma_c = 127 * (1 - f)
        img = cv2.addWeighted(img, alpha_c, img, 0, gamma_c)

    return img


def augment_sample(img_path, json_path, output_dir, aug_idx):
    """增强单个样本并生成对应的JSON文件"""
    img = cv2.imread(img_path)
    with open(json_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)

    h, w = img.shape[:2]
    base_name = os.path.splitext(os.path.basename(img_path))[0]

    # 随机化增强参数
    augmentations = [
        {'type': 'original'},
        {'type': 'flip_h'},
        {'type': 'rotate', 'angle': random.uniform(-15, 15)},
        {'type': 'crop', 'params': (random.randint(0, w // 8), random.randint(0, h // 8),
                                    w * 7 // 8, h * 7 // 8)},
        {'type': 'elastic', 'alpha': random.uniform(30, 60), 'sigma': random.uniform(3, 5)},
        {'type': 'brightness_contrast',
         'brightness': random.randint(-40, 40),
         'contrast': random.randint(-20, 30)}
    ]

    aug = augmentations[aug_idx % len(augmentations)]
    aug_type = aug['type']

    aug_img_name = f"{base_name}_aug{aug_idx}.jpg"
    aug_json_name = f"{base_name}_aug{aug_idx}.json"
    aug_img_path = os.path.join(output_dir, aug_img_name)
    aug_json_path = os.path.join(output_dir, aug_json_name)

    displacement_field, M = None, None

    if aug_type == 'original':
        aug_img = img.copy()

    elif aug_type == 'flip_h':
        aug_img = cv2.flip(img, 1)
        M = np.array([[-1, 0, w],
                      [0, 1, 0]], dtype=np.float32)

    elif aug_type == 'rotate':
        angle = aug['angle']
        center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(center, angle, 1)
        aug_img = cv2.warpAffine(img, M, (w, h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)

    elif aug_type == 'crop':
        x, y, crop_w, crop_h = aug['params']
        crop_img = img[y:y + crop_h, x:x + crop_w]
        aug_img = cv2.resize(crop_img, (w, h))
        scale_x, scale_y = w / crop_w, h / crop_h
        M = np.array([[scale_x, 0, -x * scale_x],
                      [0, scale_y, -y * scale_y]], dtype=np.float32)

    elif aug_type == 'elastic':
        aug_img, displacement_field = apply_elastic_transform(
            img, aug['alpha'], aug['sigma'])

    elif aug_type == 'brightness_contrast':
        aug_img = adjust_brightness_contrast(img, aug['brightness'], aug['contrast'])

    cv2.imwrite(aug_img_path, aug_img)

    aug_json = copy.deepcopy(json_data)
    aug_json['imagePath'] = aug_img_name

    for shape in aug_json['shapes']:
        if 'points' not in shape or not shape['points']:
            continue
        if aug_type not in ['original', 'brightness_contrast']:
            shape['points'] = transform_points(
                shape['points'], aug_type, img.shape, M=M,
                displacement_field=displacement_field
            )

    aug_json['imageData'] = None

    with open(aug_json_path, 'w', encoding='utf-8') as f:
        json.dump(aug_json, f, ensure_ascii=False, indent=2)

    return aug_img_path, aug_json_path


def main():
    data_dir = './seg_label_modified'
    train_dir = os.path.join(data_dir, 'train')
    aug_dir = os.path.join(data_dir, 'train_balanced')
    os.makedirs(aug_dir, exist_ok=True)

    img_files = [f for f in os.listdir(train_dir) if f.endswith('.jpg')]
    nianmo_samples, non_nianmo_samples = [], []

    print("统计训练集中有/无黏膜的样本数...")
    for img_file in tqdm(img_files):
        json_file = img_file.replace('.jpg', '.json')
        img_path = os.path.join(train_dir, img_file)
        json_path = os.path.join(train_dir, json_file)

        if not os.path.exists(json_path):
            continue

        if has_nianmo(json_path):
            nianmo_samples.append((img_path, json_path))
        else:
            non_nianmo_samples.append((img_path, json_path))

    print(f"有黏膜样本数: {len(nianmo_samples)}")
    print(f"无黏膜样本数: {len(non_nianmo_samples)}")

    target_count = len(non_nianmo_samples)
    current_count = len(nianmo_samples)
    needed_count = target_count - current_count

    if needed_count <= 0 or len(nianmo_samples) == 0:
        print("有黏膜样本数已经足够或没有有黏膜样本，无需增强。")
        return

    print("复制原始样本到平衡数据集...")
    for samples in [nianmo_samples, non_nianmo_samples]:
        for img_path, json_path in samples:
            shutil.copy2(img_path, os.path.join(aug_dir, os.path.basename(img_path)))
            shutil.copy2(json_path, os.path.join(aug_dir, os.path.basename(json_path)))

    augs_per_sample = needed_count // len(nianmo_samples) + 1

    print(f"开始增强有黏膜样本，目标是生成{needed_count}个增强样本...")
    aug_count = 0
    with tqdm(total=needed_count) as pbar:
        for img_path, json_path in nianmo_samples:
            for aug_idx in range(augs_per_sample):
                if aug_count >= needed_count:
                    break
                augment_sample(img_path, json_path, aug_dir, aug_idx)
                aug_count += 1
                pbar.update(1)
            if aug_count >= needed_count:
                break

    final_nianmo_count = current_count + aug_count
    print(f"增强完成，最终有黏膜样本数: {final_nianmo_count}")
    print(f"无黏膜样本数: {len(non_nianmo_samples)}")
    print(f"比例: {final_nianmo_count / len(non_nianmo_samples):.2f}:1")


if __name__ == "__main__":
    main()
