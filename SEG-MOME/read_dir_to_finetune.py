# import os
#
# # 源文件夹路径
# folder_path = 'C:\\Users\\Admin\\Desktop\\新建文件夹\\训练所需图片\\400张生成的囊肿图片(已划分)\\黏膜厚度\\train'
#
# # 目标 txt 文件路径
# train_txt= 'C:\\Users\\Admin\\Desktop\\新建文件夹\\训练所需图片\\400张生成的囊肿图片(已划分)\\黏膜厚度\\meta\\train.txt'
# label_txt = 'C:\\Users\\Admin\\Desktop\\新建文件夹\\训练所需图片\\400张生成的囊肿图片(已划分)\\黏膜厚度\\meta\\train_labeled.txt'
#
# # 遍历文件夹下的子文件
# with open(train_txt, 'w') as txt_file:
#     for root, dirs, files in os.walk(folder_path):
#         print(root)
#         for file_name in files:
#             # 将文件名写入到 txt 文件中
#             txt_file.write(root.split('/')[-1] + '/' + file_name + '\n')
#
# with open(label_txt, 'w') as txt_file:
#     for root, dirs, files in os.walk(folder_path):
#         for file_name in files:
#             # 将文件名写入到 txt 文件中
#             txt_file.write(file_name + " " + str(int(root.split('/')[-1]) - 1) + '\n')


import os

# 源文件夹路径

folder_path = r'E:\CY\2 上颌窦CT库\新建文件夹\训练所需图片\100(170)训练\0610（100,170）\170\黏膜厚度\train'

# 目标 txt 文件路径train
train_txt = r'E:\CY\2 上颌窦CT库\新建文件夹\训练所需图片\100(170)训练\0610（100,170）\170\黏膜厚度\meta\train.txt'
label_txt = r'E:\CY\2 上颌窦CT库\新建文件夹\训练所需图片\100(170)训练\0610（100,170）\170\黏膜厚度\meta\train_labeled.txt'

# # 遍历文件夹下的子文件
with open(train_txt, 'w') as txt_file:
    for root, dirs, files in os.walk(folder_path):
        for file_name in files:
            # 将文件名写入到 txt 文件中
            # txt_file.write(os.path.join(root, file_name) + '\n')
            txt_file.write(root.split('\\')[-2] + '\\'+root.split('\\')[-1] + '\\' + file_name + '\n')

with open(label_txt, 'w') as txt_file:
    for root, dirs, files in os.walk(folder_path):
        for file_name in files:
            # 将文件名写入到 txt 文件中
            txt_file.write(root.split('\\')[-2]+ '\\'+root.split('\\')[-1] + '\\'+file_name + " " + str(int(root.split('\\')[-1]) ) + '\n')

