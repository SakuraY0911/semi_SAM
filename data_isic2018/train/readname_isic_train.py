import os
import json

# Assume img_path and seg_path have the correct paths to the directories with images and masks
img_path = '../train/images'
seg_path = '../train/masks'
images = os.listdir(img_path)
masks = os.listdir(seg_path)

# Create the initial mapping from images to masks
files = {}
for img in images:
    img_name = os.path.join('data_isic2018/train/images', img)
    mask_name = os.path.join('data_isic2018/train/masks', img)
    files[img_name] = mask_name

# Split the data into 80% training and 20% testing
# split_index = int(0.8 * len(files))
split_index = int(1 * len(files))
# train_data = {k: files[k] for k in list(files)[:split_index]}
# test_data = {k: files[k] for k in list(files)[split_index:]}
# 首先，将文件的键转换为列表
file_keys = list(files)
# 接下来，拆分这个列表以创建训练和测试数据集的键
train_keys = file_keys[:split_index]
# test_keys = file_keys[split_index:]
# 最后，使用这些键来从原始文件字典中构造训练和测试数据字典
train_data = {}
for key in train_keys:
    train_data[key] = [files[key]]
# test_data = {}
# for key in test_keys:
#     test_data[key] = [files[key]]

# Swap keys and values for the test data
# test_data_swapped = {v: k for k, v in test_data.items()}
test_data_swapped = {}
# for img_path, mask_paths in test_data.items():
#     for mask_path in mask_paths:
#         if mask_path not in test_data_swapped:
#             test_data_swapped[mask_path] = img_path
#         else:
#             test_data_swapped[mask_path].append(img_path)

# Define file paths
train_json_path = './image2label_train.json'
# test_json_path = './label2image_test.json'

# Write the training data to a JSON file
with open(train_json_path, 'w') as f:
    json.dump(train_data, f, indent=4)

# Write the testing data to a JSON file
# with open(test_json_path, 'w') as f:
#     json.dump(test_data_swapped, f, indent=4)

print(f"Training JSON file saved to {train_json_path}")
# print(f"Testing JSON file saved to {test_json_path}")