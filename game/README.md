# Quick Draw AI 畫圖猜猜看

前端使用 HTML、CSS、JavaScript；Flask Python 後端載入 Keras CNN 模型並預測畫布內容。

## 啟動

在 PowerShell 開啟專題根目錄 `D:\機器學習\期末專題`，執行：

```powershell
python -m pip install -r requirements.txt
python game\app.py
```

瀏覽器開啟 `http://127.0.0.1:5000`。

遊戲預設載入目前最佳模型：
`results/test_records/20261205_120848_470096_cnn_train_100000_filters_32_64_dense_128_epochs_10/cnn_model.keras`

若模型存放位置改變，請調整 `game/app.py` 上方的 `MODEL_DIR`。

## 規則

- 每一輪隨機出一個類別，AI 第一名猜中才算過關。
- 每次停筆約 0.5 秒，遊戲自動把目前畫面送給 AI 更新猜測；繼續畫就會再次辨識。
- AI 第一名猜中題目就過關；猜錯可繼續補畫。
- 第一關 20 秒，每過一關縮短 2 秒，最低 6 秒；時間到即結束並顯示連續過關數。
