/**
 * Cloudflare Worker: Telegram Bot Webhook for AI Film Studio (Studio Live H3)
 *
 * Responds in < 1 second even when the Kaggle notebook is OFF or queued.
 * Required Worker Environment Variables / Secrets:
 *   - TELEGRAM_BOT_TOKEN      : Telegram Bot token
 *   - TELEGRAM_CHAT_ID        : Allowed numeric Telegram chat ID (string)
 *   - TELEGRAM_WEBHOOK_SECRET : Random secret string passed to setWebhook(secret_token)
 *   - GITHUB_TOKEN            : Fine-grained PAT (Actions: Read/Write, Contents: Read)
 *   - GITHUB_REPO             : "subelips/ai-film-studio-kaggle-cluster"
 *   - GITHUB_REF              : Optional branch (default: "main")
 */

const BTN_MAP = {
  "🟢 bật notebook": "/on",
  "🔴 tắt notebook": "/off",
  "📊 trạng thái": "/status",
  "🌐 mở web ui": "/ui",
  "🎛️ menu": "/menu",
};

const FALLBACK_UI = "https://subelips.github.io/ai-film-studio-kaggle-cluster/";

function persistentKeyboard() {
  return {
    keyboard: [
      [{ text: "🟢 Bật Notebook" }, { text: "🔴 Tắt Notebook" }],
      [{ text: "📊 Trạng thái" }, { text: "🌐 Mở Web UI" }],
      [{ text: "🎛️ Menu" }],
    ],
    resize_keyboard: true,
    is_persistent: true,
  };
}

function inlineKeyboard(url = "") {
  const rows = [];
  if (url) {
    rows.push([{ text: "🎬 Mở Web UI", url }]);
  }
  rows.push([
    { text: "🟢 Bật Notebook", callback_data: "on" },
    { text: "🔴 Tắt Notebook", callback_data: "off" },
  ]);
  rows.push([{ text: "📊 Trạng thái", callback_data: "status" }]);
  return { inline_keyboard: rows };
}

async function tgCall(env, method, payload) {
  const resp = await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return resp.ok;
}

async function tgSend(env, text, replyMarkup = null) {
  return tgCall(env, "sendMessage", {
    chat_id: env.TELEGRAM_CHAT_ID,
    text,
    reply_markup: replyMarkup || persistentKeyboard(),
  });
}

async function dispatchWorkflow(env, action) {
  const ref = env.GITHUB_REF || "main";
  const resp = await fetch(
    `https://api.github.com/repos/${env.GITHUB_REPO}/actions/workflows/notebook_server.yml/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "ai-film-studio-tg-worker",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        ref,
        inputs: { action },
      }),
    },
  );
  if (!resp.ok) {
    const body = await resp.text();
    throw new Error(`GitHub dispatch ${resp.status}: ${body.slice(0, 160)}`);
  }
}

async function readServerState(env) {
  const resp = await fetch(
    `https://api.github.com/repos/${env.GITHUB_REPO}/contents/server-state.json?ref=media-state`,
    {
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "ai-film-studio-tg-worker",
      },
    },
  );
  if (!resp.ok) return {};
  const data = await resp.json();
  const decoded = atob((data.content || "").replace(/\s+/g, ""));
  return JSON.parse(decoded);
}

async function handleCommand(env, cmd, cbId = null) {
  if (cbId) {
    await tgCall(env, "answerCallbackQuery", {
      callback_query_id: cbId,
      text: `Đang xử lý ${cmd}...`,
    });
  }

  try {
    if (cmd === "/on" || cmd === "/start_studio") {
      await dispatchWorkflow(env, "start");
      await tgSend(
        env,
        "🚀 Đã kích hoạt bật Studio Video H3 ngay lập tức!\nChờ ~4–6 phút để Kaggle cấp máy & tải mô hình, bot sẽ tự gửi link Web UI khi sẵn sàng.",
      );
      return;
    }

    if (cmd === "/off" || cmd === "/stop") {
      await dispatchWorkflow(env, "stop");
      await tgSend(
        env,
        "🛑 Đã gửi lệnh TẮT Studio Video H3 ngay lập tức!\n(Hoạt động cả khi notebook đang queued hoặc đang chạy.)",
      );
      return;
    }

    if (cmd === "/status" || cmd === "/ping") {
      await dispatchWorkflow(env, "status");
      const st = await readServerState(env);
      const url = st.url || "";
      await tgSend(
        env,
        `📊 Đang kiểm tra trạng thái mới nhất từ Kaggle...\n• Server: ${st.status || "off"} | desired=${st.desired || "off"}\n• Kernel: v${st.version || "?"}\n• URL: ${url || "(chưa có)"}`,
        inlineKeyboard(st.status === "ready" && url ? url : ""),
      );
      return;
    }

    if (cmd === "/ui" || cmd === "/web") {
      const st = await readServerState(env);
      const live = st.status === "ready" && st.url ? st.url : "";
      const msg = live
        ? `🌐 Studio Live URL: ${live}\n(Dùng link kèm ?token=... do notebook gửi khi khởi động)`
        : "⚪ Studio Video H3 đang tắt — bấm 🟢 Bật Notebook trước, hoặc mở giao diện GitHub Pages dự phòng:";
      await tgSend(env, msg, inlineKeyboard(live || FALLBACK_UI));
      return;
    }

    if (cmd === "/menu" || cmd === "/start") {
      await tgSend(env, "🎛️ Bảng điều khiển AI Film Studio (Studio Video H3 · T4×2):");
      await tgSend(env, "Chọn nhanh:", inlineKeyboard());
    }
  } catch (err) {
    await tgSend(env, `❌ Lỗi xử lý ${cmd}: ${err.message}`);
  }
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return new Response(JSON.stringify({ ok: true }), {
        headers: { "Content-Type": "application/json" },
      });
    }
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    // Verify Telegram webhook secret header
    if (env.TELEGRAM_WEBHOOK_SECRET) {
      const got = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
      if (got !== env.TELEGRAM_WEBHOOK_SECRET) {
        return new Response("Forbidden", { status: 403 });
      }
    }

    let update;
    try {
      update = await request.json();
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    const allowedChat = String(env.TELEGRAM_CHAT_ID || "");
    let cmd = "";
    let cbId = null;

    if (update.callback_query) {
      const cb = update.callback_query;
      const chatId = String(cb.message?.chat?.id ?? "");
      if (chatId !== allowedChat) return new Response("OK");
      const data = String(cb.data || "").trim().toLowerCase();
      if (["on", "off", "status"].includes(data)) {
        cmd = "/" + data;
        cbId = cb.id;
      }
    } else if (update.message) {
      const msg = update.message;
      const chatId = String(msg.chat?.id ?? "");
      if (chatId !== allowedChat) return new Response("OK");
      const text = String(msg.text || "").trim();
      if (text.startsWith("/")) {
        cmd = text.split(/\s+/)[0].toLowerCase().split("@")[0];
      } else {
        cmd = BTN_MAP[text.toLowerCase()] || "";
      }
    }

    if (cmd) {
      ctx.waitUntil(handleCommand(env, cmd, cbId));
    }

    // Return 200 immediately so Telegram doesn't retry
    return new Response("OK");
  },
};
