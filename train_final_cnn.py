import json
from pathlib import Path
import numpy as np
from keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from keras.models import Sequential
from keras.utils import set_random_seed

# path
data_dir = Path(__file__).resolve().parent / "data"
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

class_names = [
    "airplane",
    "apple",
    "bird",
    "butterfly",
    "car",
    "cat",
    "dog",
    "fish",
    "house",
    "tree",
    "helicopter",
    "giraffe",
    "octopus",
    "kangaroo",
    "piano",
    "penguin",
    "pineapple",
    "pizza",
    "rabbit",
    "rainbow",
    "shark",
    "spider",
    "star",
    "strawberry",
    "tiger",
    "umbrella",
    "whale",
    "violin",
    "zebra",
    "train",
    "toaster",
    "toilet",
    "submarine",
    "sun",
    "squirrel",
    "snake",
    "snowman",
    "skull",
    "sailboat",
    "rhinoceros",
    "raccoon",
    "radio",
    "monkey",
    "moon",
    "mountain",
    "mushroom",
    "lion",
    "lighthouse",
    "elephant",
    "duck",
]
num_categories = len(class_names)

# 訓練/測試 張數
train_samples_per_class = 10000
test_samples_per_class = 500
hidden_units = 128
epochs = 10

# 卷積層濾鏡數量
conv_filters_1 = 32
conv_filters_2 = 64

# 固定亂數種子
np.random.seed(10)
set_random_seed(10)

# 載入圖片
train_images_by_class = []
train_labels_by_class = []
test_images_by_class = []
test_labels_by_class = []

for class_index, class_name in enumerate(class_names):
    file_path = data_dir / f"{class_name}.npy"
    if not file_path.exists():
        raise FileNotFoundError(
            f"找不到 {file_path}。請先下載 {class_name}.npy，放進 {data_dir}。"
        )

    class_images = np.load(file_path, mmap_mode="r")
    required_images = train_samples_per_class + test_samples_per_class
    if len(class_images) < required_images:
        raise ValueError(
            f"{class_name}.npy 只有 {len(class_images)} 張；"
            f"至少需要 {required_images} 張。"
        )

    # 隨機選出彼此不重疊的訓練與測試圖片
    random_indices = np.random.permutation(len(class_images))
    test_indices = random_indices[:test_samples_per_class]
    train_indices = random_indices[test_samples_per_class:required_images]

    train_images_by_class.append(
        np.asarray(class_images[train_indices], dtype=np.uint8).reshape(
            train_samples_per_class, 28, 28
        )
    )
    train_labels_by_class.append(
        np.full(train_samples_per_class, class_index, dtype=np.int64)
    )
    test_images_by_class.append(
        np.asarray(class_images[test_indices], dtype=np.uint8).reshape(
            test_samples_per_class, 28, 28
        )
    )
    test_labels_by_class.append(
        np.full(test_samples_per_class, class_index, dtype=np.int64)
    )

    print(
        f"{class_name}: 訓練 {train_samples_per_class} 張，"
        f"測試 {test_samples_per_class} 張"
    )

train_images = np.concatenate(train_images_by_class, axis=0)
train_labels = np.concatenate(train_labels_by_class, axis=0)
test_images = np.concatenate(test_images_by_class, axis=0)
test_labels = np.concatenate(test_labels_by_class, axis=0)

# 打亂資料
train_order = np.random.permutation(len(train_labels))
train_images = train_images[train_order]
train_labels = train_labels[train_order]
test_order = np.random.permutation(len(test_labels))
test_images = test_images[test_order]
test_labels = test_labels[test_order]

print("訓練圖片形狀：", train_images.shape)
print("測試圖片形狀：", test_images.shape)

# 圖片像素縮放到 0–1，並加入 CNN 單一色彩通道
train_images = train_images / 255.0
test_images = test_images / 255.0
train_images = train_images.reshape(-1, 28, 28, 1)
test_images = test_images.reshape(-1, 28, 28, 1)

# 建立 CNN
model = Sequential()
# 2層卷積層加池化層抽取線條和形狀
model.add(Conv2D(conv_filters_1, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(conv_filters_2, kernel_size=(3, 3), activation="relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))
# 攤平再由全連接層分類
model.add(Flatten())
model.add(Dense(hidden_units, activation="relu"))
model.add(Dense(num_categories, activation="softmax"))

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 只用訓練資料訓練
model.fit(train_images, train_labels, epochs=epochs)

# 測試圖片評估模型
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print("測試資料準確度 = {:.2f}".format(test_acc))
print("測試資料 loss = {:.4f}".format(test_loss))

# 保存模型與類別順序
model_path = results_dir / "model.keras"
model.save(model_path)
(results_dir / "class_names.json").write_text(
    json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("CNN 模型已保存：", model_path)
print("類別順序已保存：", results_dir / "class_names.json")
