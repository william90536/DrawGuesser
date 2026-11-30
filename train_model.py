import csv
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Flatten

def draw_loss(history):
    loss = history.history["loss"]
    epochs = range(1, len(loss) + 1)
    plt.plot(epochs, loss, "bo", label="Training Loss")
    plt.title("Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(result_dir / "training_loss.png", dpi=150, bbox_inches="tight")
    plt.show()

def draw_acc(history):
    acc = history.history["accuracy"]
    epochs = range(1, len(acc) + 1)
    plt.plot(epochs, acc, "b-", label="Training Acc")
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

# 訓練/測試數
train_samples_per_class = 10000
test_samples_per_class = 500
hidden_units = 128
epochs = 10

# 固定亂數種子
np.random.seed(10)  

# 建立結果資料夾
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
result_dir = record_root / (
    f"{run_timestamp}_train_{train_samples_per_class}"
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
    # 先固定測試資料；訓練張數改變時，測試集仍是同一批圖片。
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

# 圖片像素從 0–255 縮到 0–1
train_images = train_images / 255.0
test_images = test_images / 255.0

# 顯示部分訓練圖片與標籤
plt.figure(figsize=(10, 10))
for i in range(24):
    plt.subplot(4, 6, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i]])
plt.tight_layout()
plt.savefig(result_dir / "training_samples.png", dpi=150)
plt.show()


# 建立模型
model = Sequential()
model.add(Flatten(input_shape=(28, 28)))
model.add(Dense(hidden_units, activation="relu"))
model.add(Dense(num_categories, activation="softmax"))

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 只用訓練資料訓練模型；測試資料不傳入 fit()
history = model.fit(train_images, train_labels, epochs=epochs)
draw_acc(history)
draw_loss(history)

# 測試圖片評估模型
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print("測試資料準確度 = {:.2f}".format(test_acc))
print("測試資料 loss = {:.4f}".format(test_loss))
train_acc = history.history["accuracy"][-1]
accuracy_gap = train_acc - test_acc
print("最後一回合訓練準確度 = {:.4f}".format(train_acc))
print("訓練與測試準確度差距 = {:.4f}".format(accuracy_gap))

# 紀錄結果
test_record = [
    f"測試時間：{run_timestamp}",
    f"每類訓練圖片：{train_samples_per_class}",
    f"每類測試圖片：{test_samples_per_class}",
    f"訓練圖片總數：{len(train_images)}",
    f"測試圖片總數：{len(test_images)}",
    f"隱藏層神經元：{hidden_units}",
    f"訓練回合數：{epochs}",
    f"最後一回合訓練準確度：{train_acc:.6f}",
    f"訓練與測試準確度差距：{accuracy_gap:.6f}",
    f"測試準確度：{test_acc:.6f}",
    f"測試 loss：{test_loss:.6f}",
    f"亂數種子：10",
    f"類別順序：{', '.join(class_names)}",
]
(result_dir / "test_result.txt").write_text(
    "\n".join(test_record) + "\n", encoding="utf-8"
)

comparison_file = results_dir / "model_comparison.csv"
write_header = not comparison_file.exists()
with comparison_file.open("a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    if write_header:
        writer.writerow(
            [
                "run_time",
                "train_samples_per_class",
                "total_train_images",
                "test_samples_per_class",
                "total_test_images",
                "hidden_units",
                "epochs",
                "train_accuracy_last_epoch",
                "accuracy_gap_train_minus_test",
                "test_accuracy",
                "test_loss",
            ]
        )
    writer.writerow(
        [
            run_timestamp,
            train_samples_per_class,
            len(train_images),
            test_samples_per_class,
            len(test_images),
            hidden_units,
            epochs,
            f"{train_acc:.6f}",
            f"{accuracy_gap:.6f}",
            f"{test_acc:.6f}",
            f"{test_loss:.6f}",
        ]
    )

# 對測試圖片進行預測
predictions = model.predict(test_images)
print("第一張測試圖預測：", class_names[np.argmax(predictions[0])])
print("第一張測試圖答案：", class_names[test_labels[0]])

# 顯示圖片與模型預測結果（依照 Fashion-MNIST 的 plot_image）
def plot_image(i, predictions_array, true_label, img):
    predictions_array, true_label, img = predictions_array, true_label[i], img[i]
    plt.xticks([])
    plt.yticks([])
    plt.imshow(img, cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)
    if predicted_label == true_label:
        color = "blue"
    else:
        color = "red"
    plt.xlabel(
        "{} {:2.0f}% (True: {})".format(
            class_names[predicted_label],
            100 * np.max(predictions_array),
            class_names[true_label],
        ),
        color=color,
    )

# 顯示每個類別的預測分數（依照 Fashion-MNIST 的 plot_value_array）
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


# 顯示幾筆測試預測，再整理成課堂範例的圖片與分數圖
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


# 保存模型與類別順序，之後遊戲依此順序顯示模型輸出
model.save(result_dir / "quickdraw_model.keras")
(result_dir / "class_names.json").write_text(
    json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("模型已保存：", result_dir / "quickdraw_model.keras")
print("類別順序已保存：", result_dir / "class_names.json")
print("本次測試紀錄資料夾：", result_dir)
print("所有實驗比較表：", comparison_file)

# 提升準確度方法：
# 1. 一次只改 train_samples_per_class、epochs 或 hidden_units 其中一項。
# 2. 固定 test_samples_per_class、亂數種子與類別，公平比較 test_acc 和 test_loss。
# 3. Dense 神經元數可從 128 改成 256；若訓練準確率升高但測試沒改善，代表開始過度擬合。
