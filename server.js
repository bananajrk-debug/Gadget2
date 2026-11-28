// 授業補助ガジェット（試作版）サーバー
// 必要な環境変数（Renderの Environment に設定）:
//   ANTHROPIC_API_KEY : AIのAPIキー（サーバー側だけに置く）
//   APP_PASSWORD      : このページを使うための合言葉（他人に使われてAPI料金がかかるのを防ぐ）
//   MODEL             : 使うモデル名（省略時は claude-haiku-5-5）
//   OPENAI_API_KEY    : 高感度モードの音声認識に使うAPIキー（なければ高感度モードは使えない）
//   STT_MODEL         : 音声認識のモデル名（省略時は gpt-transcribe）

const express = require("express");
const http = require("http");
const path = require("path");
const { Server } = require("socket.io");

const PORT = process.env.PORT || 3000;
const API_KEY = process.env.ANTHROPIC_API_KEY;
const APP_PASSWORD = process.env.APP_PASSWORD || "";
const MODEL = process.env.MODEL || "claude-haiku-5-5";
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const STT_MODEL = process.env.STT_MODEL || "gpt-transcribe";

const HISTORY_MS = 3 * 60 * 1000; // 直近3分の授業内容を文脈として使う
const MIN_ASK_INTERVAL_MS = 4000; // 自動判定でAIを呼びすぎないための間隔（手動ボタンには適用しない）
const MAX_AUDIO_BYTES = 2 * 1024 * 1024; // 1回に送れる音声は2MBまで（16kHzモノラルで約60秒）

if (!API_KEY) console.warn("⚠ ANTHROPIC_API_KEY が設定されていません");
if (!OPENAI_API_KEY) console.warn("⚠ OPENAI_API_KEY がないため、高感度モードは使えません");
if (!APP_PASSWORD) console.warn("⚠ APP_PASSWORD が設定されていません（誰でも使える状態です）");

const app = express();
app.use(express.static(__dirname)); // index.html を配信
app.get("/", (_req, res) => res.sendFile(path.join(__dirname, "index.html")));

const server = http.createServer(app);
const io = new Server(server, { maxHttpBufferSize: 6 * 1024 * 1024 }); // 黒板写真用に6MBまで

// 合言葉チェック
io.use((socket, next) => {
  if (!APP_PASSWORD || socket.handshake.auth?.password === APP_PASSWORD) return next();
  next(new Error("合言葉が違います"));
});

const SYSTEM_PROMPT = `あなたは授業を受ける生徒を補助するアシスタントです。
入力として「教科書の内容（ある場合）」「直近の授業の文字起こし」「今の先生の発言」「黒板の写真（ある場合）」が与えられます。

やること:
1. 「今の先生の発言」が、先生から生徒に向けた質問かどうかを判定する。
   （例:「この答えは何ですか」「〇〇さん、これ分かる？」は質問。「教科書を開いて」「〜でしょうか、と考えてみましょう」の説明は質問ではない）
2. 質問なら、黒板の内容・教科書の内容・授業の流れをふまえて、生徒がそのまま理解できる短い答えを作る。
   - 教科書に答えや手がかりがあるときは、その内容を優先する。教科書のページが分かれば answer の最後に「（教科書p.〇〇）」と添える。
   - 答えは1〜2文。計算なら結果を先に書き、短い式を添える。
   - 黒板が読めない、情報が足りないなどで自信がないときは confidence を「低」にする。

出力は次のJSONだけにしてください。前後に文章を付けないこと。
{"isQuestion": true または false, "question": "質問の要約", "answer": "答え", "confidence": "高" または "中" または "低"}`;

const TEXTBOOK_PROMPT = `あなたは教科書のページを文字に書き起こすアシスタントです。
写真に写っている教科書のページを、授業中の質問に答えるための参考資料として書き起こしてください。
- ページ番号が見えれば最初の行に「p.〇〇」と書く。
- 見出し、本文の要点、太字の用語、公式、例題とその答え、表の中身は省略せずに書く。
- イラストは「（図:〜の様子）」のように一言で説明する。
- 読めない部分は「（読めない）」と書く。推測で埋めない。
書き起こした文章だけを出力してください。`;

const MAX_TEXTBOOK_CHARS = 15000; // 送りすぎて料金が上がらないように上限を決めておく

async function callAI({ system, content, maxTokens }) {
  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-api-key": API_KEY,
      "anthropic-version": "2023-06-01",
    },
    body: JSON.stringify({
      model: MODEL,
      max_tokens: maxTokens,
      system,
      messages: [{ role: "user", content }],
    }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`AI API エラー ${res.status}: ${text.slice(0, 200)}`);
  }

  const data = await res.json();
  return (data.content || []).map((c) => c.text || "").join("");
}

// 教科書の写真を1回だけ文字にしておく（質問のたびに写真を送るより安くて速い）
async function transcribeTextbook(image) {
  return callAI({
    system: TEXTBOOK_PROMPT,
    maxTokens: 2000,
    content: [
      { type: "image", source: { type: "base64", media_type: "image/jpeg", data: image } },
      { type: "text", text: "この教科書のページを書き起こしてください。" },
    ],
  });
}

async function askAI({ history, utterance, image, textbook }) {
  const content = [];
  if (image) {
    content.push({
      type: "image",
      source: { type: "base64", media_type: "image/jpeg", data: image },
    });
  }
  content.push({
    type: "text",
    text:
      `【教科書の内容】\n${textbook || "（なし）"}\n\n` +
      `【直近の授業の文字起こし】\n${history || "（なし）"}\n\n` +
      `【今の先生の発言】\n${utterance}\n\n` +
      (image ? "【黒板の写真】上の画像です。" : "【黒板の写真】なし"),
  });

  const text = await callAI({ system: SYSTEM_PROMPT, content, maxTokens: 400 });
  const match = text.match(/\{[\s\S]*\}/);
  if (!match) throw new Error("AIの返答を読み取れませんでした");
  return JSON.parse(match[0]);
}

// ---------- 高感度モードの音声認識 ----------
// 無音のときに音声認識AIが出しがちな「ありもしない文」を捨てる
const HALLUCINATIONS = /^(ご視聴ありがとうございました|ご清聴ありがとうございました|チャンネル登録|字幕|おやすみなさい|はい[。、]?$|うん[。、]?$|。+$)/;

async function sendTranscription(wav, withHints) {
  const form = new FormData();
  form.append("file", new Blob([wav], { type: "audio/wav" }), "speech.wav");
  form.append("model", STT_MODEL);
  if (withHints) {
    form.append("language", "ja");
    form.append("prompt", "学校の授業で、先生が生徒に向けて日本語で話している音声です。");
  }
  return fetch("https://api.openai.com/v1/audio/transcriptions", {
    method: "POST",
    headers: { Authorization: `Bearer ${OPENAI_API_KEY}` },
    body: form,
  });
}

async function transcribeAudio(wav) {
  let res = await sendTranscription(wav, true);
  // モデルによっては language や prompt を受け付けないので、その場合は付けずにやり直す
  if (res.status === 400) res = await sendTranscription(wav, false);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`音声認識エラー ${res.status}: ${text.slice(0, 200)}`);
  }
  const data = await res.json();
  const text = (data.text || "").trim();
  if (text.length < 2 || HALLUCINATIONS.test(text)) return "";
  return text;
}

io.on("connection", (socket) => {
  // 使える機能をブラウザに伝える
  socket.emit("config", { highSensitivity: Boolean(OPENAI_API_KEY) });

  // 文字起こしはこの接続のメモリ上だけに置き、切断したら消える（保存しない）
  let transcript = []; // { t: 時刻, text: 発言 }
  let lastAsk = 0;
  let busy = false;
  let queue = Promise.resolve(); // 手動の質問は順番待ちさせて、必ず処理する
  let audioInFlight = 0;
  let textbookPages = []; // 書き起こした教科書の文章（ブラウザ側にも保存されていて、接続時に送られてくる）
  let textbookBusy = false;

  const textbookText = () => textbookPages.join("\n\n---\n\n").slice(0, MAX_TEXTBOOK_CHARS);

  // 接続したとき、ブラウザに保存してある教科書の文章を受け取る
  socket.on("setTextbook", ({ pages }) => {
    if (!Array.isArray(pages)) return;
    textbookPages = pages.filter((p) => typeof p === "string").map((p) => p.slice(0, 5000)).slice(0, 30);
  });

  // 新しく撮った教科書の写真を文字にする
  socket.on("textbookPhoto", async ({ image }, reply) => {
    if (typeof reply !== "function") return;
    if (typeof image !== "string") return reply({ error: "写真がありません" });
    if (textbookBusy) return reply({ error: "前の写真を処理中です。少し待ってください" });
    textbookBusy = true;
    try {
      const text = (await transcribeTextbook(image)).trim();
      textbookPages.push(text.slice(0, 5000));
      reply({ text });
    } catch (err) {
      console.error(err.message);
      reply({ error: err.message });
    } finally {
      textbookBusy = false; // 写真そのものは保存しない
    }
  });

  const recentHistory = () => {
    const now = Date.now();
    transcript = transcript.filter((u) => now - u.t < HISTORY_MS);
    return transcript.map((u) => u.text).join("\n");
  };

  socket.on("utterance", ({ text }) => {
    if (typeof text !== "string" || !text.trim()) return;
    transcript.push({ t: Date.now(), text: text.trim().slice(0, 500) });
  });

  // 高感度モード:ブラウザで区切った音声を受け取って文字にする
  socket.on("audio", async ({ wav }, reply) => {
    const ack = typeof reply === "function" ? reply : () => {};
    if (!OPENAI_API_KEY) return ack({ error: "高感度モードの設定がありません" });
    if (typeof wav !== "string") return ack({ error: "音声がありません" });
    const buf = Buffer.from(wav, "base64");
    if (buf.length > MAX_AUDIO_BYTES) return ack({ error: "音声が長すぎます" });
    if (audioInFlight >= 3) return ack({ error: "音声認識が混み合っています" });

    audioInFlight++;
    try {
      const text = await transcribeAudio(buf);
      if (text) transcript.push({ t: Date.now(), text: text.slice(0, 500) });
      ack({ text });
    } catch (err) {
      console.error(err.message);
      ack({ error: err.message });
    } finally {
      audioInFlight--; // 音声データはここで参照が切れて、保存されない
    }
  });

  async function runAsk({ utterance, image, manual }) {
    busy = true;
    lastAsk = Date.now();
    try {
      const result = await askAI({
        history: recentHistory(),
        utterance: utterance.slice(0, 1000),
        image: typeof image === "string" ? image : null,
        textbook: textbookText(),
      });
      // 手動で押したときは、質問判定がfalseでも答えを出す
      if (result.isQuestion || manual) {
        socket.emit("answer", {
          question: result.question || utterance,
          answer: result.answer || "（答えを作れませんでした）",
          confidence: result.confidence || "低",
          manual: Boolean(manual),
        });
        return { shown: true };
      }
      return { shown: false };
    } finally {
      busy = false; // 写真はここで参照が切れて、どこにも保存されない
    }
  }

  socket.on("ask", (payload, reply) => {
    const ack = typeof reply === "function" ? reply : () => {};
    const { utterance, image, manual } = payload || {};
    if (typeof utterance !== "string" || !utterance.trim()) return ack({ error: "発言がありません" });

    // 自動判定のときは、混んでいたら見送る（手動ボタンは見送らない）
    if (!manual && (busy || Date.now() - lastAsk < MIN_ASK_INTERVAL_MS)) return ack({ skipped: true });

    queue = queue
      .then(() => runAsk({ utterance, image, manual }))
      .then(ack, (err) => {
        console.error(err.message);
        ack({ error: err.message });
      });
  });

  socket.on("clear", () => {
    transcript = [];
  });

  socket.on("disconnect", () => {
    transcript = [];
  });
});

server.listen(PORT, () => console.log(`授業補助サーバー起動: http://localhost:${PORT}`));
