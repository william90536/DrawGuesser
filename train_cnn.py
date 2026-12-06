import csv
import json
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from keras.models import Sequential
from keras.utils import set_random_seed

def draw_loss(history):
    loss = history.history["loss"]
    epoch_numbers = range(1, len(loss) + 1)
    plt.plot(epoch_numbers, loss, "bo", label="Training Loss")
    plt.title("Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(result_dir / "training_loss.png", dpi=150, bbox_inches="tight")
    plt.show()

def draw_acc(history):
    acc = history.history["accuracy"]
    epoch_numbers = range(1, len(acc) + 1)
    plt.plot(epoch_numbers, acc, "b-", label="Training Acc")
    plt.title("Training Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(result_dir / "training_accuracy.png", dpi=150, bbox_inches="tight")
    plt.show()

# path
data_dir = Path(__file__).resolve().parent / "data"
results_dir = Path(__file__).resolve().parent / "results"
record_root = results_dir / "test_records"
record_root.mkdir(parents=True, exist_ok=True)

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
]
num_categories = len(class_names)

# 訓練/測試 張數
train_samples_per_class = 100000
test_samples_per_class = 500
hidden_units = 128
epochs = 10

# 卷積層濾鏡數量
conv_filters_1 = 32
conv_filters_2 = 64

# 固定亂數種子
np.random.seed(10)
set_random_seed(10)

# 建立結果資料夾
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
result_dir = record_root / (
    f"{run_timestamp}_cnn_train_{train_samples_per_class}"
    f"_filters_{conv_filters_1}_{conv_filters_2}"
    f"_dense_{hidden_units}_epochs_{epochs}"
)
result_dir.mkdir(parents=True, exist_ok=False)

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
    # 先固定測試資料；訓練張數改變時，測試集仍是同一批圖片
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

# 顯示第一張訓練圖片
plt.figure()
image = plt.imshow(train_images[0], cmap="gray")
plt.colorbar(image)
plt.grid(False)
plt.show()

# 圖片像素縮放到 0–1，並加入 CNN 單一色彩通道
train_images = train_images / 255.0
test_images = test_images / 255.0
train_images = train_images.reshape(-1, 28, 28, 1)
test_images = test_images.reshape(-1, 28, 28, 1)

# 顯示部分訓練圖片與標籤
plt.figure(figsize=(10, 10))
for i in range(24):
    plt.subplot(4, 6, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(train_images[i].squeeze(), cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i]])
plt.tight_layout()
plt.savefig(result_dir / "training_samples.png", dpi=150)
plt.show()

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
history = model.fit(train_images, train_labels, epochs=epochs)
draw_acc(history)
draw_loss(history)

# 測試圖片評估模型
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print("測試資料準確度 = {:.2f}".format(test_acc))
print("測試資料 loss = {:.4f}".format(test_loss))
train_loss, train_acc = model.evaluate(train_images, train_labels, verbose=0)
accuracy_gap = train_acc - test_acc
print("最終模型訓練準確度 = {:.4f}".format(train_acc))
print("訓練與測試準確度差距 = {:.4f}".format(accuracy_gap))

# 紀錄結果
test_record = [
    f"模型類型：CNN",
    f"測試時間：{run_timestamp}",
    f"每類訓練圖片：{train_samples_per_class}",
    f"每類測試圖片：{test_samples_per_class}",
    f"訓練圖片總數：{len(train_images)}",
    f"測試圖片總數：{len(test_images)}",
    f"卷積層濾鏡數：{conv_filters_1}, {conv_filters_2}",
    f"全連接層神經元：{hidden_units}",
    f"訓練回合數：{epochs}",
    f"最終模型訓練準確度：{train_acc:.6f}",
    f"訓練與測試準確度差距：{accuracy_gap:.6f}",
    f"測試準確度：{test_acc:.6f}",
    f"測試 loss：{test_loss:.6f}",
    f"亂數種子：10",
    f"類別順序：{', '.join(class_names)}",
]
(result_dir / "test_result.txt").write_text(
    "\n".join(test_record) + "\n", encoding="utf-8"
)

comparison_file = results_dir / "cnn_model_comparison.csv"
write_header = not comparison_file.exists()
with comparison_file.open("a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    if write_header:
        writer.writerow(
            [
                "run_time",
                "model_type",
                "train_samples_per_class",
                "total_train_images",
                "test_samples_per_class",
                "total_test_images",
                "conv_filters_1",
                "conv_filters_2",
                "hidden_units",
                "epochs",
                "train_accuracy",
                "accuracy_gap_train_minus_test",
                "test_accuracy",
                "test_loss",
            ]
        )
    writer.writerow(
        [
            run_timestamp,
            "CNN",
            train_samples_per_class,
            len(train_images),
            test_samples_per_class,
            len(test_images),
            conv_filters_1,
            conv_filters_2,
            hidden_units,
            epochs,
            f"{train_acc:.6f}",
            f"{accuracy_gap:.6f}",
            f"{test_acc:.6f}",
            f"{test_loss:.6f}",
        ]
    )

# 預測測試圖片
predictions = model.predict(test_images)
print("第一張測試圖預測：", class_names[np.argmax(predictions[0])])
print("第一張測試圖答案：", class_names[test_labels[0]])

# 顯示圖片與模型預測結果
def plot_image(i, predictions_array, true_label, img):
    predictions_array, true_label, img = predictions_array, true_label[i], img[i]
    plt.xticks([])
    plt.yticks([])
    plt.imshow(img.squeeze(), cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)
    color = "blue" if predicted_label == true_label else "red"
    plt.xlabel(
        "{} {:2.0f}% (True: {})".format(
            class_names[predicted_label],
            100 * np.max(predictions_array),
            class_names[true_label],
        ),
        color=color,
    )

def plot_value_array(i, predictions_array, true_label):
    predictions_array, true_label = predictions_array, true_label[i]
    plt.xticks(range(num_categories), rotation=45)
    plt.yticks([])
    thisplot = plt.bar(range(num_categories), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)
    thisplot[predicted_label].set_color("red")
    thisplot[true_label].set_color("blue")

def show_prediction(i):
    plt.figure(figsize=(8, 3))
    plt.subplot(1, 2, 1)
    plot_image(i, predictions[i], test_labels, test_images)
    plt.subplot(1, 2, 2)
    plot_value_array(i, predictions[i], test_labels)
    plt.tight_layout()
    plt.show()

# 顯示測試預測，再整理成圖片與分數圖
show_prediction(0)
show_prediction(10)

num_rows = 5
num_cols = 3
num_images = min(num_rows * num_cols, len(test_images))
plt.figure(figsize=(2 * 2 * num_cols, 2 * num_rows))
for i in range(num_images):
    plt.subplot(num_rows, 2 * num_cols, 2 * i + 1)
    plot_image(i, predictions[i], test_labels, test_images)
    plt.subplot(num_rows, 2 * num_cols, 2 * i + 2)
    plot_value_array(i, predictions[i], test_labels)
plt.tight_layout()
plt.savefig(result_dir / "test_predictions.png", dpi=150, bbox_inches="tight")
plt.show()

# 混淆矩陣：列表實際類別 欄表模型預測類別
predicted_labels = np.argmax(predictions, axis=1)
confusion = np.zeros((num_categories, num_categories), dtype=np.int64)
np.add.at(confusion, (test_labels, predicted_labels), 1)

confusion_csv = result_dir / "confusion_matrix.csv"
with confusion_csv.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["實際類別\\預測類別"] + class_names)
    for class_name, row in zip(class_names, confusion):
        writer.writerow([class_name] + row.tolist())

# 顏色越深代表該組合的圖片數越多
fig, ax = plt.subplots(figsize=(10, 8))
matrix_image = ax.imshow(confusion, cmap="Blues")
fig.colorbar(matrix_image, ax=ax, label="Number of images")
ax.set_xticks(range(num_categories))
ax.set_yticks(range(num_categories))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title("CNN Confusion Matrix")

threshold = confusion.max() / 2
for row_index in range(num_categories):
    for column_index in range(num_categories):
        ax.text(
            column_index,
            row_index,
            str(confusion[row_index, column_index]),
            ha="center",
            va="center",
            color="white" if confusion[row_index, column_index] > threshold else "black",
        )

fig.tight_layout()
confusion_image_path = result_dir / "confusion_matrix.png"
fig.savefig(confusion_image_path, dpi=150, bbox_inches="tight")
plt.show()

# 保存模型
model.save(result_dir / "cnn_model.keras")
(result_dir / "class_names.json").write_text(
    json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("CNN 模型已保存：", result_dir / "cnn_model.keras")
print("類別順序已保存：", result_dir / "class_names.json")
print("混淆矩陣圖片已保存：", confusion_image_path)
print("混淆矩陣數值已保存：", confusion_csv)
print("本次測試紀錄資料夾：", result_dir)
print("CNN 實驗比較表：", comparison_file)
