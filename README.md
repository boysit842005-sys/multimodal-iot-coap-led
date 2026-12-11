# Điều khiển Đa phương thức bằng Giọng nói và Cử chỉ tay qua Mạng 6LoWPAN/CoAP

Hệ thống điều khiển 3 nút đèn LED mô phỏng trên mạng **6LoWPAN/CoAP (Contiki OS / Cooja)** bằng **giọng nói (Vosk)** và **cử chỉ tay (MediaPipe)** chạy ngoại tuyến trên Windows, kết nối qua **HTTP-to-CoAP Gateway** trên máy ảo Ubuntu.

---

## 1. Kiến trúc hệ thống

- **Tầng 1 — Edge Host (Windows 11, Python 3.13):** Đọc webcam (`gesture.py`) và micro (`voice.py` + `audio_frontend.py`), phân xử đa phương thức (`arbitration.py` với 3 chính sách `priority`, `fusion`, `fcfs`) và gửi lệnh HTTP qua `GatewaySender` (`main.py`).
- **Tầng 2 — Edge Gateway (Ubuntu 14.04 VM, Python 3.4+):** `gateway.py` nhận HTTP `POST /command` (cổng `8000`) và chuyển sang `CoAP CON PUT /actuator` (giao thức v3: `<seq>,<command_id>,<ON|OFF>`) qua cầu nối `tunslip6` (`tun0 aaaa::1/64` ↔ Serial Socket cổng `60001`).
- **Tầng 3 — Mạng 6LoWPAN (Cooja, 4 nút Tmote Sky):** 1 Border Router (`Mote 1`) và 3 nút đèn LED (`Mote 4, 5, 6`) chạy `nullmac + nullrdc`, kênh IEEE 802.15.4 số `26`, `PAN ID = 0xABCD`.

---

## 2. Cấu trúc thư mục

```text
.
├── README.md                    # Hướng dẫn cài đặt và chạy chương trình
├── contiki_v1/                  # Firmware Contiki OS (chép lên Ubuntu: ~/contiki/examples/multimodal-led)
│   ├── build.sh                 # Biên dịch đồng bộ node.sky và border-router.sky
│   ├── er-example-server.c      # CoAP server trên node đèn
│   ├── project-conf.h           # Cấu hình RF kênh 26, PAN ID, nullmac/nullrdc
│   ├── resources/res-actuator.c # Tài nguyên /actuator v3 (chống trùng dup, chống lệnh cũ 4.12)
│   ├── multimodal-v3.csc        # Kịch bản mô phỏng Cooja chính (M1 BR + M4, M5, M6)
│   ├── powertracker_dump.js     # Script Cooja xuất thống kê PowerTracker mỗi 30 s
│   └── runs/seed1.csc..seed5.csc# 5 kịch bản random seed độc lập
├── gateway_v1/                  # Gateway & công cụ phía VM (chép lên Ubuntu: ~/multimodal-gateway)
│   ├── gateway.py               # HTTP-to-CoAP Gateway (cổng 8000, giao thức v3)
│   ├── load_gen.py              # Bộ phát tải nền NON GET /actuator (kịch bản nghẽn 10 req/s)
│   ├── test_coap.py             # CLI kiểm tra CoAP PUT trực tiếp tới node
│   └── collect_environment.py   # Ghi thông tin môi trường Ubuntu/Contiki
├── host_v1/                     # Phần mềm chạy trên Windows
│   ├── main.py                  # Chương trình chính (voice + gesture + arbitration + gửi lệnh)
│   ├── gesture.py               # Nhận dạng 6 cử chỉ tay bằng MediaPipe
│   ├── voice.py                 # Nhận dạng 6 câu lệnh tiếng Anh bằng Vosk
│   ├── audio_frontend.py        # Lọc Butterworth 100–4000 Hz, noise gate, tính SQI
│   ├── arbitration.py           # Bộ phân xử log-odds (fcfs / fusion / priority)
│   ├── command_seq.py           # Cấp phát số thứ tự seq 32-bit (RFC 1982)
│   ├── config.json              # Cấu hình camera, ngưỡng cử chỉ và bảng ánh xạ 6 lệnh
│   ├── requirements.txt         # Thư viện Python phía Windows
│   ├── models/                  # gesture_recognizer.task và vosk-model-small-en-us-0.15/
│   ├── experiments/             # Bộ kịch bản kiểm thử và xử lý số liệu
│   └── tests/                   # Bộ kiểm thử đơn vị và tích hợp (pytest)
└── results/                     # Dữ liệu log thô, CSV tổng hợp và biểu đồ thực nghiệm
```

---

## 3. Cài đặt môi trường (chỉ làm lần đầu)

### 3.1. Phía Windows (Edge Host)
Mở **PowerShell** trong thư mục `host_v1`:

```powershell
cd host_v1
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install --upgrade pip
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu thiếu model trong `host_v1/models/`, tải tự động bằng:

```powershell
.\.venv313\Scripts\python.exe .\gesture.py --download-model
.\.venv313\Scripts\python.exe .\voice.py --download-model
```

### 3.2. Phía Ubuntu VM (Instant Contiki 3.0)
1. Chép thư mục `contiki_v1/` vào `~/contiki/examples/multimodal-led` và `gateway_v1/` vào `~/multimodal-gateway`.
2. Biên dịch đồng bộ firmware nút đèn và Border Router (`nullmac + nullrdc`):

```bash
cd ~/contiki/examples/multimodal-led
sed -i 's/\r$//' *.c *.h Makefile build.sh *.csc resources/*.c
chmod +x build.sh
./build.sh nullrdc
```

3. Biên dịch `tunslip6` (nếu chưa có):

```bash
cd ~/contiki/tools
make tunslip6
```

---

## 4. Hướng dẫn chạy chương trình

Hệ thống cần **3 cửa sổ Terminal trên Ubuntu VM** (giữ mở suốt phiên) và **1 cửa sổ PowerShell trên Windows**.

### Bước 1 — Mở mô phỏng Cooja (Ubuntu, Terminal 1)
```bash
cd ~/contiki/tools/cooja
ant run
```
Trong giao diện Cooja:
1. Chọn **File → Open simulation** → mở `~/contiki/examples/multimodal-led/multimodal-v3.csc`.
2. Chọn **View → LEDs** để quan sát trực tiếp đèn đỏ trên **Mote 4, 5, 6**.
3. Kiểm tra cửa sổ **Serial Socket (SERVER)** của Mote 1 đang lắng nghe cổng `60001` (nếu chưa, bấm **Start**).
4. Đảm bảo **Speed limit = 100%**, sau đó bấm **Start** mô phỏng và chờ cửa sổ *Mote output* hiện `[BOOT] /actuator protocol v3`.

### Bước 2 — Nối cầu IPv6 `tunslip6` (Ubuntu, Terminal 2)
```bash
cd ~/contiki/tools
sudo ./tunslip6 -a 127.0.0.1 -p 60001 aaaa::1/64
```
Chờ thấy `Server IPv6 addresses: aaaa::212:7401:1:101` là nối thông.

### Bước 3 — Chạy Gateway HTTP-to-CoAP (Ubuntu, Terminal 3)
Xem địa chỉ IPv4 của VM rồi khởi chạy `gateway.py`:

```bash
ip -4 addr | grep inet
cd ~/multimodal-gateway
python3 gateway.py
```
- Ghi lại địa chỉ IPv4 của `eth0` (ví dụ `192.168.91.134`).
- Mặc định `gateway.py` mở cổng `8000` và ánh xạ sẵn 3 đèn tới `Mote 4, 5, 6` (`aaaa::212:7404:4:404`, `...505`, `...606`).
- *(Tùy chọn kiểm tra nhanh trong VM: `python3 test_coap.py aaaa::212:7404:4:404 ON`.)*

### Bước 4 — Chạy chương trình điều khiển (Windows, PowerShell)
Mở PowerShell tại thư mục `host_v1`:

```powershell
cd host_v1
$GatewayUrl = "http://<IP_VM>:8000"   # Thay <IP_VM> bằng IPv4 ở Bước 3, ví dụ 192.168.91.134

# 1. Kiểm tra kết nối tới Gateway (trả về protocol: 3 là đạt)
Invoke-RestMethod "$GatewayUrl/health" -TimeoutSec 5

# 2. Xem chỉ số microphone (--device)
.\.venv313\Scripts\python.exe .\voice.py --list-devices

# 3. Chạy đầy đủ Giọng nói + Cử chỉ (chính sách đề xuất: priority)
.\.venv313\Scripts\python.exe .\main.py `
  --modality both `
  --policy priority `
  --device 1 `
  --camera 0 `
  --gateway-url $GatewayUrl `
  --accept-threshold 0.70 `
  --voice-activity-floor 0.001 `
  --voice-activity-noise-ratio 1.5
```

> **Lưu ý khi sử dụng:**
> - Giữ **im lặng khoảng 1,5 giây đầu** để bộ lọc âm thanh hiệu chuẩn mức nhiễu nền phòng.
> - Đổi chính sách phân xử bằng `--policy priority` (mặc định), `--policy fusion` hoặc `--policy fcfs` (baseline).
> - Nhấn **`Ctrl + C`** trong PowerShell để dừng chương trình.

### Các chế độ chạy bổ sung trên Windows
- **Chỉ điều khiển bằng cử chỉ:**
  ```powershell
  .\.venv313\Scripts\python.exe .\main.py --modality gesture --camera 0 --gateway-url $GatewayUrl --accept-threshold 0.70
  ```
- **Chỉ điều khiển bằng giọng nói:**
  ```powershell
  .\.venv313\Scripts\python.exe .\main.py --modality voice --device 1 --gateway-url $GatewayUrl --accept-threshold 0.70 --voice-activity-floor 0.001 --voice-activity-noise-ratio 1.5
  ```
- **Chạy thử cục bộ không cần Ubuntu VM / Cooja:** thêm cờ `--local-only` (dùng webcam/micro thật, không gửi mạng) hoặc chạy giả lập nhanh:
  ```powershell
  .\.venv313\Scripts\python.exe .\main.py --demo --policy priority
  ```

---

## 5. Bảng 6 câu lệnh giọng nói & 6 cử chỉ tay

| Đèn (Mote Cooja) | Địa chỉ IPv6 | Hành động | Câu lệnh giọng nói | Cử chỉ tay (MediaPipe) |
|---|---|---|--- |---|
| **Đèn 1** (`Mote 4`) | `aaaa::212:7404:4:404` | Bật (`ON`) | `light one on` | `Thumb_Up` (Ngón cái lên) |
| **Đèn 1** (`Mote 4`) | `aaaa::212:7404:4:404` | Tắt (`OFF`) | `light one off` | `Thumb_Down` (Ngón cái xuống) |
| **Đèn 2** (`Mote 5`) | `aaaa::212:7405:5:505` | Bật (`ON`) | `light two on` | `Victory` (Chữ V — 2 ngón) |
| **Đèn 2** (`Mote 5`) | `aaaa::212:7405:5:505` | Tắt (`OFF`) | `light two off` | `Closed_Fist` (Nắm tay) |
| **Đèn 3** (`Mote 6`) | `aaaa::212:7406:6:606` | Bật (`ON`) | `light three on` | `Pointing_Up` (Ngón trỏ lên) |
| **Đèn 3** (`Mote 6`) | `aaaa::212:7406:6:606` | Tắt (`OFF`) | `light three off` | `Open_Palm` (Xòe bàn tay) |

---

## 6. Chạy bộ kiểm thử và kịch bản thực nghiệm

Tất cả các lệnh phía Windows chạy trong thư mục `host_v1`:

```powershell
# 1. Kiểm thử đơn vị và tích hợp (116 ca, không cần VM)
.\.venv313\Scripts\python.exe -m pytest

# 2. Replay tất định bộ phân xử (180 ca, không cần VM)
.\.venv313\Scripts\python.exe .\experiments\replay_arbitration.py

# 3. Kiểm thử đầu-cuối trên Cooja thật (15 ca TC01..TC15, cần bật Bước 1–3)
.\.venv313\Scripts\python.exe .\experiments\live_cooja_suite.py --gateway-url $GatewayUrl

# 4. Đo hiệu năng mạng 6LoWPAN và hai lệnh gần đồng thời (ví dụ seed 1, tải nhẹ)
.\.venv313\Scripts\python.exe .\experiments\network_probe.py --condition light --seed 1 --gateway-url $GatewayUrl
.\.venv313\Scripts\python.exe .\experiments\simultaneous_network.py --condition light --seed 1 --repeats 1 --gateway-url $GatewayUrl

# 5. Tổng hợp đa seed và vẽ biểu đồ từ kết quả đã thu
.\.venv313\Scripts\python.exe .\experiments\compare_runs.py
.\.venv313\Scripts\python.exe .\experiments\plot_results.py
```

Với kịch bản **nghẽn mạng (`congested`)**, chạy song song bộ phát tải nền trên Ubuntu VM trong một terminal riêng:

```bash
cd ~/multimodal-gateway
python3 load_gen.py --condition congested --seed 1 --pps 10
```

---

## 7. Xử lý nhanh lỗi thường gặp

| Hiện tượng | Nguyên nhân | Cách khắc phục |
|---|---|---|
| Windows không gọi được `/health` | Sai IPv4 của VM hoặc `gateway.py` chưa chạy | Chạy `ip -4 addr` trên Ubuntu lấy lại IP mới (không dùng `127.0.0.1` trên Windows) |
| `tunslip6` báo `Connection refused` | Cổng Serial Socket `60001` hoặc mô phỏng Cooja chưa chạy | Bấm **Start** ở cả *Serial Socket (SERVER)* lẫn *Simulation control* trong Cooja |
| Webcam không mở được | Ứng dụng khác đang dùng camera hoặc sai chỉ số | Đóng app đang chiếm webcam hoặc thử đổi `--camera 0` thành `--camera 1` |
| Trả mã `4.12 (stale)` khi chạy lại | Node còn nhớ `last_seq` cao hơn từ phiên trước hoặc lệch giờ giữa Windows và VM | Bấm **Reload** lại mô phỏng Cooja hoặc đồng bộ đồng hồ giữa Windows và Ubuntu VM |
