import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 从 TFRecord 文件中读取数据
def read_tfrecord(file_path):
    raw_dataset = tf.data.TFRecordDataset(file_path)
    for raw_record in raw_dataset.take(1):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        return example.features.feature['data'].bytes_list.value[0]

# 将数据转换为图像
def convert_to_image(data, channels=3):
    # 调整形状，将多个通道合并为一个
    image = np.frombuffer(data, dtype=np.uint8).reshape((channels, 8, 8))

    # 如果图像有 3 个通道，则将其转换为标准的 RGB 图像
    if channels == 3:
        image = np.transpose(image, (1, 2, 0))

    return image

# 读取 TFRecord 文件并将数据转换为图像
file_path = r"C:\Users\Admin\Downloads\ffhq-r03.tfrecords"
data = read_tfrecord(file_path)
image = convert_to_image(data, channels=3)  # 假设图像有 3 个通道

# 可视化图像
plt.imshow(image)
plt.axis('off')
plt.show()
