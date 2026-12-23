# Cloudflare Worker · Điều khiển Telegram tức thì (< 1 giây)

Worker miễn phí này nhận trực tiếp webhook từ Telegram và gọi ngay `workflow_dispatch` tới GitHub Actions (`Studio Live H3`), **không** phụ thuộc vào cron `*/5 * * * *` của GitHub Actions.

## Bước 1 · Tạo Worker trên Cloudflare (chọn 1 trong 2 cách)

### Cách A: Qua giao diện Web (không cần cài gì)
1. Đăng nhập Cloudflare Dashboard → **Workers & Pages** → **Create** → **Create Worker**.
2. Đặt tên (ví dụ: `ai-film-studio-tg`) → bấm **Deploy**.
3. Bấm **Edit code**, dán toàn bộ nội dung [worker.js](worker.js) vào → bấm **Deploy**.

### Cách B: Qua CLI (`wrangler`)
```bash
cd cloudflare-worker
npx wrangler deploy
```

## Bước 2 · Thêm biến môi trường / Secrets cho Worker
Vào Worker → **Settings** → **Variables and Secrets** và thêm:

| Tên biến | Kiểu | Giá trị |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Secret | Token bot Telegram của bạn |
| `TELEGRAM_CHAT_ID` | Secret | Chat ID Telegram được phép điều khiển (ví dụ `9059541653`) |
| `TELEGRAM_WEBHOOK_SECRET` | Secret | Chuỗi ngẫu nhiên tự đặt (chỉ gồm `A-Z a-z 0-9 _ -`) |
| `GITHUB_TOKEN` | Secret | Fine-grained PAT cho repo `subelips/ai-film-studio-kaggle-cluster` với quyền **Actions: Read and write** & **Contents: Read** |
| `GITHUB_REPO` | Text | `subelips/ai-film-studio-kaggle-cluster` |
| `GITHUB_REF` | Text | `main` |

## Bước 3 · Đăng ký Webhook với Telegram
Thay `<WORKER_URL>`, `<BOT_TOKEN>`, `<WEBHOOK_SECRET>` rồi chạy 1 lần:

```bash
curl -sS -X POST "https://api.telegram.org/bot<BOT_TOKEN>/setWebhook" \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://<WORKER_URL>",
    "secret_token": "<WEBHOOK_SECRET>",
    "allowed_updates": ["message", "callback_query"]
  }'
```

Kiểm tra webhook đã hoạt động:
```bash
curl -sS "https://api.telegram.org/bot<BOT_TOKEN>/getWebhookInfo"
```

## Lưu ý
- Khi đã bật webhook, bạn có thể **tắt lịch cron** trong `.github/workflows/telegram_bot.yml` (hoặc cứ để đó, không ảnh hưởng).
- Notebook Kaggle khi chạy sẽ tự phát hiện webhook (mã `409 Conflict` khi gọi `getUpdates`) và chuyển sang chỉ đọc `server-state.json` trên GitHub để nhận lệnh tắt — không xảy ra xung đột.
