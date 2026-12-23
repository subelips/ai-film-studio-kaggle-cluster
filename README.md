# AI Film Studio

[Cấu hình Secrets](https://github.com/subelips/ai-film-studio-kaggle-cluster/settings/secrets/actions) · [Chuẩn bị dữ liệu](https://github.com/subelips/ai-film-studio-kaggle-cluster/actions/workflows/prepare_assets_bundle.yml) · [Studio Live H3](https://github.com/subelips/ai-film-studio-kaggle-cluster/actions/workflows/notebook_server.yml)

Web UI chạy trực tiếp bên trong notebook Kaggle (`Studio Video H3`) qua Cloudflare Tunnel, bật/tắt tức thì bằng Telegram Bot (qua Cloudflare Worker webhook) hoặc GitHub Actions (`Studio Live H3`). GitHub Pages cũ đã được gỡ bỏ.

## Cấu hình lần đầu

1. Đặt KAGGLE_USER thành dangtuankiet. Cấp lại token API Kaggle và lưu vào KAGGLE_KEY. Lưu thông tin Telegram ở TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID. Bắt đầu hội thoại với bot trước khi gửi. Chỉ dùng tài khoản được ủy quyền cho dự án và trong hạn mức của tài khoản.
2. Để bật/tắt nhanh từ Telegram, triển khai Cloudflare Worker trong [cloudflare-worker/](cloudflare-worker/README.md).
3. Mở **Actions → Studio Live H3 → Run workflow** (hoặc bấm **`🟢 Bật Notebook`** trên Telegram) để khởi động Web UI live trên Kaggle T4×2. Bot Telegram sẽ tự gửi link Web UI kèm token khi sẵn sàng.
4. Nếu cần chạy `stage_image` hoặc `stage_audio_mux`, mở Prepare media assets trên `main` và chọn `a`.

| stage | Tài khoản | Kernel | Dataset |
| --- | --- | --- | --- |
| stage_image, stage_audio_mux | dangtuankiet | studio-img-audio | media-assets-bundle-a |
| stage_video | dangtuankiet | studio-video-h3 | media-assets-minimax-h3 |

## Kiểm nghiệm một GPU

Chạy thử từ Actions → AI Film Studio, chọn stage_image và gửi payload dưới đây với UUID mới. Quy trình kiểm tra trạng thái cả hai node, chạy đúng một kernel riêng trên node 1, tạo ảnh thử màu bằng phép nhân ma trận FP16, tải PNG và manifest theo phiên bản rồi chuyển Telegram. Có thể thực hiện trước khi đóng gói mô hình. Ảnh dùng để xác minh hệ thống, không đánh giá chất lượng FLUX hoặc RAM của FramePack.

```json
{"request_id":"ff7341b1-fced-45dd-a5a7-63872cb01f92","diagnostic":true}
```

## Giao tiếp

Gửi workflow_dispatch tới run_media_job.yml trên main với stage và payload_json dạng chuỗi. Ví dụ cho stage_video

```json
{"request_id":"6a889f28-644e-4f28-a5d1-55550d7817bf","keyframe":"123456789","prompt":"Slow forward camera motion","seconds":5,"inference_steps":25,"teacache":true}
```

Tạo UUID mới cho mỗi yêu cầu. Dùng lại UUID khi thử lại cùng yêu cầu. Dùng ID run dạng chuỗi trong keyframe, reference hoặc clips. Cũng hỗ trợ URL HTTPS công khai, ảnh PNG/JPEG/WebP tối đa 10 MB, MP4 tối đa 250 MB mỗi clip và tổng 1 GB. Thông số chi tiết nằm trong studio/spec.py.

## Đo tốc độ FramePack

Tab Chuyển động cho phép chọn `inference_steps` bằng 10, 15 hoặc 25. Khi bỏ qua trường này, hệ thống vẫn dùng 25 bước cho mỗi đoạn. Hai mức 10 và 15 dành cho xem thử và có thể làm giảm chi tiết hoặc độ mượt. Độ phân giải, số khung hình mỗi giây và thời lượng giữ nguyên. Số bước của ảnh keyframe dùng trường `steps` riêng.

FramePack giữ trọng số nén trong tối đa 5,5 GiB VRAM và 9 GiB RAM, tự giảm dung lượng theo bộ nhớ còn lại khi nạp. Các lớp vượt ngân sách đọc lại từ tệp. Trọng số FP8 được chuyển sang GPU trước khi giải nén để tính toán FP16. Bộ nhớ đệm trọng số hoạt động độc lập với TeaCache.

Trong `result.json` của video, `worker_seconds` đo từ khi chương trình Kaggle bắt đầu đến lúc ghi xong clip. `setup_seconds` bao gồm `staging_seconds` (chuẩn bị dữ liệu). Tiếp theo là `encode_seconds` (mã hóa đầu vào), `cache_seconds` (khởi tạo mô hình và nạp trọng số) và `windows` (thời gian tạo, giải mã và ghi từng đoạn). `weight_cache` ghi dung lượng theo byte, số lượt lấy từ bộ nhớ và số lần phải đọc lại tệp. `pinned_bytes` nằm trong `host_bytes`. Dùng cùng ảnh, mô tả, seed, thời lượng, số bước và cấu hình TeaCache khi so sánh. Thời gian toàn bộ workflow còn bao gồm hàng đợi, cấp GPU và chuyển kết quả.

## Khôi phục

- Các workflow dùng chung nhóm media-batches với queue được đặt ở max theo [tài liệu GitHub](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency). Tránh gửi kernel thủ công trong khi sử dụng hệ thống.
- Nhánh media-state lưu 1.000 yêu cầu gần nhất và lượt đang hoạt động. Khi mất kết nối sau khi gửi, chạy lại job lỗi trên cùng run. Nếu chưa ghi nhận số phiên bản, đối chiếu mã dataset đầu vào trên Kaggle và cập nhật trường version của yêu cầu trên nhánh này. Chỉ xóa active khi đã xác nhận không có phiên đang chạy hoặc chờ trên cả hai tài khoản.
- Khi Telegram lỗi, chọn Re-run failed jobs cho bước deliver để tải lại artifact. Khi video lớn hơn 49 MB, hệ thống gửi bản nhẹ cùng link riêng. Nếu không thể giảm đủ dung lượng, hệ thống gửi link.
- Sau khi hủy đột ngột, kiểm tra các nhánh input- và dataset media-input- theo ID run, dọn dữ liệu còn sót sau khi phiên đã kết thúc. Kaggle có thể lưu kết quả cuối trong lịch sử phiên và GitHub có thể giữ lịch sử tệp tạm sau khi xóa nhánh.

## Kiểm thử

Chạy thử giao diện bằng Playwright với API GitHub mô phỏng. Dùng `python tests/browser.py --live` cho Chromium và `python tests/browser.py --live --webkit` cho WebKit. Bỏ `--live` để đọc tệp trong docs.

Dùng Python 3.11, FFmpeg, PyTorch 2.8 CPU và các gói trong requirements-test.txt.

```sh
python -m py_compile studio/*.py scripts/*.py
python -m pytest -q
actionlint
```

Bản actionlint 1.7.12 chưa nhận khóa queue của GitHub. Với bản này dùng lệnh sau để giới hạn ngoại lệ ở thông báo chưa nhận khóa đó. Bộ kiểm thử YAML vẫn kiểm tra giá trị max.

```sh
actionlint -ignore 'unexpected key "queue" for "concurrency" section'
```

Các bài kiểm thử cục bộ dùng tensor nhỏ, video tổng hợp và dịch vụ mô phỏng. Chạy trên T4 thật để đo bộ nhớ, kiểm tra FP16, chất lượng và độ tương thích của các phụ thuộc trước khi nghiệm thu.
