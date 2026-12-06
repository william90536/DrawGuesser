# DrawGuesser

## 下載專案

在 GitHub 專案頁按 **Code → Download ZIP**，解壓縮後用 VS Code 開啟 `DrawGuesser` 資料夾。

## 建立 Python 環境

建議使用 **Python 3.13.x**。在 VS Code 開啟專案資料夾後：

1. 開啟 `game/app.py`。
2. 點 VS Code 右下角顯示的 Python 版本，選擇 **建立虛擬環境**。
3. 選 **Venv**，再選 **Python 3.13.x**。
4. 勾`requirements.txt`安裝套件。

## 啟動遊戲

確定右下角選的是剛剛建的虛擬環境，開終端機，在專案根目錄執行：

```powershell
python game\app.py
```

等看到「遊戲網址：[http://127.0.0.1:5000](http://127.0.0.1:5000) 或 Running on [http://127.0.0.1:5000](http://127.0.0.1:5000)」後，在瀏覽器開啟 [http://127.0.0.1:5000](http://127.0.0.1:5000) 即可開啟網頁。要關閉伺服器，回到終端機按 `Ctrl+C`。

## 遊戲說明

- 每回合會出現一個要畫的題目。畫完停筆後0.5秒，遊戲 AI 會辨識，猜錯繼續畫。
- AI 猜中題目過關，會自動下一題。第一關 60 秒，每過一關時間縮短 2 秒，最短 6 秒。

## 常見問題

### 找不到模型或類別清單

確認 `results` 資料夾內有 `model_50.keras` 和 `class_names.json`。

### 找不到 Flask、TensorFlow 或其他套件

確認 VS Code 使用專案的 `.venv`，確認 `requirements.text` 有:

```powershell
pathlib
numpy
matplotlib
keras
tensorflow
flask
pillow
```

並在專案根目錄重新安裝：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 網址無法開啟

確認啟動遊戲的終端機仍在執行，並使用 `http://127.0.0.1:5000`。網址只供執行遊戲的電腦本機使用。

## 專案檔案

```text
game/                    Flask 遊戲與網頁前端
results/model_50.keras   遊戲使用的 CNN 模型
results/class_names.json 模型能辨識的圖片類別
train_cnn.py             CNN 訓練程式
train_dense.py           Dense 訓練程式
train_final_cnn.py       最終遊戲用 CNN 訓練程式
requirements.txt         Python 套件清單
```
