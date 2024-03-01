# import torch
# import torchvision.transforms as transforms
# from PIL import Image
# import numpy as np
#
# # 加载已训练的模型
# model = torch.load('medical_segmentation_model.pth')
# model.eval()
#
# # 定义预处理函数
# preprocess = transforms.Compose([
#     transforms.Resize((256, 256)),  # 调整图像大小
#     transforms.ToTensor(),           # 转换为张量
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
# ])
#
# # 加载并预处理图像
# image = Image.open('medical_image.jpg')
# input_image = preprocess(image).unsqueeze(0)  # 增加批次维度
#
# # 模型推理
# with torch.no_grad():
#     output = model(input_image)
#
# # 后处理
# segmentation_map = torch.argmax(output, dim=1).squeeze(0).numpy()  # 获取预测的分割图
# # 进行一些后处理操作，如去除小区域、填充空洞、边缘平滑等
#
# # 可视化结果
# segmentation_map_image = Image.fromarray(np.uint8(segmentation_map * 255))
# segmentation_map_image.show()
