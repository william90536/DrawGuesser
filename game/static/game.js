const categories = [
  { name: "airplane", display: "飛機" },
  { name: "apple", display: "蘋果" },
  { name: "bird", display: "鳥" },
  { name: "butterfly", display: "蝴蝶" },
  { name: "car", display: "汽車" },
  { name: "cat", display: "貓" },
  { name: "dog", display: "狗" },
  { name: "fish", display: "魚" },
  { name: "house", display: "房子" },
  { name: "tree", display: "樹" },
  { name: "helicopter", display: "直升機" },
  { name: "giraffe", display: "長頸鹿" },
  { name: "octopus", display: "章魚" },
  { name: "kangaroo", display: "袋鼠" },
  { name: "piano", display: "鋼琴" },
  { name: "penguin", display: "企鵝" },
  { name: "pineapple", display: "鳳梨" },
  { name: "pizza", display: "披薩" },
  { name: "rabbit", display: "兔子" },
  { name: "rainbow", display: "彩虹" },
  { name: "shark", display: "鯊魚" },
  { name: "spider", display: "蜘蛛" },
  { name: "star", display: "星星" },
  { name: "strawberry", display: "草莓" },
  { name: "tiger", display: "老虎" },
  { name: "umbrella", display: "雨傘" },
  { name: "whale", display: "鯨魚" },
  { name: "violin", display: "小提琴" },
  { name: "zebra", display: "斑馬" },
  { name: "train", display: "火車" },
  { name: "toaster", display: "烤麵包機" },
  { name: "toilet", display: "馬桶" },
  { name: "submarine", display: "潛水艇" },
  { name: "sun", display: "太陽" },
  { name: "squirrel", display: "松鼠" },
  { name: "snake", display: "蛇" },
  { name: "snowman", display: "雪人" },
  { name: "skull", display: "骷髏" },
  { name: "sailboat", display: "帆船" },
  { name: "rhinoceros", display: "犀牛" },
  { name: "raccoon", display: "浣熊" },
  { name: "radio", display: "收音機" },
  { name: "monkey", display: "猴子" },
  { name: "moon", display: "月亮" },
  { name: "mountain", display: "山" },
  { name: "mushroom", display: "蘑菇" },
  { name: "lion", display: "獅子" },
  { name: "lighthouse", display: "燈塔" },
  { name: "elephant", display: "大象" },
  { name: "duck", display: "鴨子" },
];
const canvas = document.getElementById("draw-canvas");
const context = canvas.getContext("2d");
const startButton = document.getElementById("start-button");
const clearButton = document.getElementById("clear-button");
const autoGuessDisplay = document.getElementById("auto-guess-display");
const autoGuessDetail = document.getElementById("auto-guess-detail");
const canvasHint = document.getElementById("canvas-hint");
const timerBox = document.getElementById("timer-box");
const timerValue = document.getElementById("timer-value");
const timerBar = document.getElementById("timer-bar");
const statusLine = document.getElementById("status-line");
const guessList = document.getElementById("guess-list");
const processedImage = document.getElementById("processed-image");
const processedPlaceholder = document.getElementById("processed-placeholder");

const state = {
  phase: "ready",
  round: 0,
  cleared: 0,
  target: null,
  previousTarget: null,
  categoryBag: [],
  hasInk: false,
  isDrawing: false,
  timerId: null,
  deadline: 0,
  roundDuration: 60,
  requestToken: 0,
  autoGuessTimeout: null,
  nextRoundTimeout: null,
};

function setStatus(message, kind = "") {
  statusLine.textContent = message;
  statusLine.className = `status-line ${kind}`.trim();
}

function updateButtons() {
  const drawing = state.phase === "drawing";
  startButton.disabled = ["drawing", "success"].includes(state.phase);
  clearButton.disabled = !drawing;
  autoGuessDisplay.classList.toggle("is-live", drawing);
  startButton.innerHTML = state.phase === "gameover"
    ? '<span aria-hidden="true">↻</span> 再玩一次'
    : '<span aria-hidden="true">▶</span> 開始挑戰';
}

function fillCanvasWhite() {
  context.save();
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.restore();
}

function clearCanvas() {
  clearTimeout(state.autoGuessTimeout);
  state.autoGuessTimeout = null;
  state.requestToken += 1;
  fillCanvasWhite();
  state.hasInk = false;
  clearProcessedPreview();
  setGuessPlaceholder("等待你的畫…");
  document.getElementById("guess-subtitle").textContent = "停筆後，AI 會自動更新猜測";
  updateButtons();
}

function clearDrawingFromButton() {
  clearCanvas();
  autoGuessDetail.textContent = "已清除；重新畫一筆後自動猜";
  if (state.phase === "drawing") setStatus("畫布已清除，重新畫圖後 AI 會自動猜。" );
}

function setGuessPlaceholder(message) {
  guessList.replaceChildren();
  const placeholder = document.createElement("span");
  placeholder.className = "empty-guess";
  placeholder.textContent = message;
  guessList.append(placeholder);
}

function clearProcessedPreview() {
  processedImage.removeAttribute("src");
  processedImage.hidden = true;
  processedPlaceholder.hidden = false;
}

function showPredictions(predictions) {
  guessList.replaceChildren();
  predictions.forEach((prediction, index) => {
    const item = document.createElement("div");
    item.className = `guess-item${index === 0 ? " top-hit" : ""}`;

    const name = document.createElement("span");
    name.className = "guess-item-name";
    name.textContent = prediction.display;

    const score = document.createElement("span");
    score.className = "guess-item-score";
    score.textContent = `${(prediction.confidence * 100).toFixed(1)}%`;

    item.append(name, score);
    guessList.append(item);
  });
}

function drawRandomCategory() {
  if (state.categoryBag.length === 0) {
    state.categoryBag = [...categories];
    for (let index = state.categoryBag.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(Math.random() * (index + 1));
      [state.categoryBag[index], state.categoryBag[swapIndex]] =
        [state.categoryBag[swapIndex], state.categoryBag[index]];
    }
    if (state.categoryBag.length > 1 &&
        state.categoryBag[state.categoryBag.length - 1].name === state.previousTarget) {
      [state.categoryBag[0], state.categoryBag[state.categoryBag.length - 1]] =
        [state.categoryBag[state.categoryBag.length - 1], state.categoryBag[0]];
    }
  }
  state.target = state.categoryBag.pop();
  state.previousTarget = state.target.name;
}

function roundSeconds(roundNumber) {
  return Math.max(6, 60 - (roundNumber - 1) * 2);
}

function updateScoreboard() {
  document.getElementById("score-value").textContent = state.cleared;
  document.getElementById("side-round").textContent = state.round ? `第 ${state.round} 關` : "—";
  document.getElementById("side-time").textContent = `${state.roundDuration} 秒`;
  document.getElementById("round-label").textContent = state.round ? `ROUND ${String(state.round).padStart(2, "0")}` : "準備開始";
}

function stopTimer() {
  if (state.timerId) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
}

function startTimer() {
  stopTimer();
  state.roundDuration = roundSeconds(state.round);
  state.deadline = Date.now() + state.roundDuration * 1000;
  timerBox.classList.remove("urgent");
  timerBar.style.width = "100%";
  timerValue.textContent = String(state.roundDuration);
  updateScoreboard();

  state.timerId = setInterval(() => {
    const remaining = Math.max(0, state.deadline - Date.now());
    const seconds = Math.ceil(remaining / 1000);
    timerValue.textContent = String(seconds);
    timerBar.style.width = `${(remaining / (state.roundDuration * 1000)) * 100}%`;
    timerBox.classList.toggle("urgent", remaining <= 5000);

    if (remaining <= 0) {
      finishGame("時間到！");
    }
  }, 80);
}

function startRound() {
  drawRandomCategory();
  state.phase = "drawing";
  autoGuessDisplay.classList.remove("thinking");
  state.hasInk = false;
  clearCanvas();
  canvasHint.classList.add("hidden");
  document.getElementById("prompt-word").textContent = state.target.display;
  autoGuessDetail.textContent = "停筆約 0.5 秒後辨識";
  setStatus("時間開始！每次停筆後，AI 都會自動更新猜測。");
  updateButtons();
  startTimer();
}

function startGame() {
  stopTimer();
  clearTimeout(state.autoGuessTimeout);
  clearTimeout(state.nextRoundTimeout);
  state.requestToken += 1;
  state.phase = "drawing";
  state.round = 1;
  state.cleared = 0;
  state.categoryBag = [];
  state.previousTarget = null;
  document.getElementById("prompt-word").textContent = "準備中…";
  timerValue.textContent = "20";
  updateScoreboard();
  startRound();
}

function finishGame(reason) {
  if (state.phase === "gameover") return;
  stopTimer();
  clearTimeout(state.autoGuessTimeout);
  state.autoGuessTimeout = null;
  state.requestToken += 1;
  state.phase = "gameover";
  state.isDrawing = false;
  autoGuessDisplay.classList.remove("thinking");
  autoGuessDetail.textContent = "本局挑戰已結束";
  timerBox.classList.remove("urgent");
  timerBar.style.width = "0%";
  document.getElementById("round-label").textContent = "CHALLENGE OVER";
  document.getElementById("prompt-word").textContent = "挑戰結束";
  document.getElementById("guess-subtitle").textContent = reason;
  canvasHint.classList.remove("hidden");
  canvasHint.innerHTML = `<span class="hint-icon" aria-hidden="true">✦</span><span>你連續過了 ${state.cleared} 關</span>`;
  setStatus(`${reason} 你撐過 ${state.cleared} 關，按「再玩一次」再挑戰。`, "failure");
  updateButtons();
}

function pointerPosition(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (canvas.width / rect.width),
    y: (event.clientY - rect.top) * (canvas.height / rect.height),
  };
}

canvas.addEventListener("pointerdown", (event) => {
  if (state.phase !== "drawing") return;
  event.preventDefault();
  clearTimeout(state.autoGuessTimeout);
  state.autoGuessTimeout = null;
  state.requestToken += 1;
  autoGuessDisplay.classList.remove("thinking");
  canvas.setPointerCapture(event.pointerId);
  const point = pointerPosition(event);
  state.isDrawing = true;
  state.hasInk = true;
  context.beginPath();
  context.moveTo(point.x, point.y);
  context.lineTo(point.x + 0.1, point.y + 0.1);
  context.strokeStyle = "#171724";
  context.lineWidth = 20;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.stroke();
  autoGuessDetail.textContent = "繼續畫，停筆後會重新辨識";
  updateButtons();
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.isDrawing || state.phase !== "drawing") return;
  event.preventDefault();
  const point = pointerPosition(event);
  context.lineTo(point.x, point.y);
  context.stroke();
});

function stopDrawing() {
  const hadStroke = state.isDrawing;
  state.isDrawing = false;
  context.closePath();
  if (hadStroke && state.phase === "drawing" && state.hasInk) {
    scheduleAutoGuess();
  }
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);

function scheduleAutoGuess() {
  clearTimeout(state.autoGuessTimeout);
  autoGuessDetail.textContent = "AI 將在停筆後自動猜";
  state.autoGuessTimeout = setTimeout(runAutoGuess, 500);
}

async function runAutoGuess() {
  state.autoGuessTimeout = null;
  if (state.phase !== "drawing" || !state.hasInk) return;

  const token = ++state.requestToken;
  autoGuessDisplay.classList.add("thinking");
  autoGuessDetail.textContent = "AI 正在辨識…";
  document.getElementById("guess-subtitle").textContent = "AI 正在看目前的畫…";
  setGuessPlaceholder("分析中…");
  setStatus("AI 正在辨識；你也可以繼續補畫。");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/png") }),
    });
    const result = await response.json();
    if (token !== state.requestToken || state.phase !== "drawing") return;
    if (!response.ok) throw new Error(result.error || "AI 暫時無法辨識，請再試一次。");

    processedImage.src = result.preview;
    processedImage.hidden = false;
    processedPlaceholder.hidden = true;
    showPredictions(result.predictions);
    autoGuessDisplay.classList.remove("thinking");
    const topGuess = result.predictions[0];
    if (topGuess.name === state.target.name) {
      stopTimer();
      state.phase = "success";
      state.cleared += 1;
      updateScoreboard();
      document.getElementById("guess-subtitle").textContent = "猜中了！下一關會更快。";
      setStatus(`答對了！AI 猜到「${state.target.display}」，準備下一關…`, "success");
      autoGuessDetail.textContent = "猜中了！準備下一關";
      updateButtons();
      state.nextRoundTimeout = setTimeout(() => {
        if (state.phase !== "success") return;
        state.round += 1;
        startRound();
      }, 1300);
    } else {
      document.getElementById("guess-subtitle").textContent = "繼續補畫，停筆後 AI 會再猜";
      autoGuessDetail.textContent = `目前猜：${topGuess.display}，可繼續補畫`;
      setStatus(`AI 猜成「${topGuess.display}」，繼續補畫看看。`);
    }
  } catch (error) {
    if (token !== state.requestToken || state.phase !== "drawing") return;
    autoGuessDisplay.classList.remove("thinking");
    document.getElementById("guess-subtitle").textContent = "補畫或重畫後會再次辨識";
    autoGuessDetail.textContent = "連線問題；停筆後可再試";
    setStatus(error.message || "連線失敗，請確認遊戲伺服器正在執行。", "failure");
  }
}

startButton.addEventListener("click", startGame);
clearButton.addEventListener("click", clearDrawingFromButton);

fillCanvasWhite();
updateScoreboard();
updateButtons();
