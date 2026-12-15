# Quiz Reader

Overlay desktop non-fokus berbasis Python untuk membaca soal atau teks di layar dan menampilkan jawaban singkat dengan cepat. Aplikasi menangkap layar, mengekstrak teks secara lokal dengan OCR (RapidOCR), lalu mengirimnya ke LLM melalui endpoint OpenAI-compatible seperti `9router`, OpenRouter, atau endpoint lain.

Overlay berjalan di Windows, tidak mencuri fokus jendela aktif, dan otomatis bersembunyi setelah jawaban ditampilkan.

## Fitur Utama

- **Hybrid OCR lokal (RapidOCR)** - `rapidocr-onnxruntime` mengekstrak teks langsung di perangkat dengan mode grayscale dan `use_angle_cls=False`, `use_cls=False` agar cepat. Jika OCR kosong atau gagal, aplikasi otomatis beralih ke gambar JPEG terkompresi (`base64`, crop margin 15%, grayscale, lebar maks 768px, quality 60).
- **Overlay Windows non-focus-stealing** - memakai `WS_EX_NOACTIVATE` dan `WS_EX_TOOLWINDOW` sehingga overlay muncul tanpa mengambil alih fokus jendela aktif.
- **Capture bersih** - overlay disembunyikan sejenak sebelum screenshot diambil, sehingga teks jawaban lama tidak ikut terbaca oleh OCR.
- **Streaming LLM API** - respons ditampilkan bertahap tiap chunk (`stream=True`, `temperature=0.1`, `max_tokens=512`) sehingga huruf pertama cepat terlihat; jika stream kosong, otomatis fallback ke non-streaming. Prompt memaksa format singkat `<HURUF>. <jawaban singkat> — <alasan 1 kalimat>` tanpa pembuka atau mengulang soal.
- **Konfigurasi `.env`** - API key, endpoint, model, timeout, OCR, dan hotkey dikelola lewat `.env` (template tersedia di `.env.example`).
- **Tampilan minimalis & auto-reset** - jawaban dibersihkan dari markdown, overlay reset ke standby lalu tersembunyi otomatis setelah 8 detik.
- **Profiling ringkas** - terminal menampilkan `[timing] ocr=...s ttft=...s total=...s` untuk melihat bottleneck.

## Instalasi & Konfigurasi

### 1. Instal dependensi

```powershell
py -m pip install -r requirements.txt
```

Dependensi: `mss`, `pillow`, `keyboard`, `openai`, `python-dotenv`, `rapidocr-onnxruntime`, `numpy`.

### 2. Buat file `.env`

Salin template lalu isi API key dan sesuaikan nilainya:

```powershell
Copy-Item .env.example .env
```

### 3. Variabel `.env`

| Variabel | Default / Contoh | Keterangan |
| --- | --- | --- |
| `API_BASE_URL` | `http://localhost:20128/v1` | Base URL endpoint OpenAI-compatible (mis. `9router` lokal atau OpenRouter). |
| `API_KEY` | `your-api-key-here` | API key endpoint. Wajib diisi; aplikasi menampilkan error saat startup jika kosong. |
| `MODEL_NAME` | `tokenizer/gemini-3.6-flash` | Nama model pada provider/router. |
| `API_TIMEOUT` | `25.0` | Batas waktu request API dalam detik. |
| `USE_LOCAL_OCR` | `true` | `true` = kirim hasil teks OCR lokal; `false` = langsung kirim gambar layar. Fallback gambar tetap otomatis jika OCR kosong. |
| `DISABLE_THINKING` | `true` | **Disarankan `true`** untuk menekan reasoning berlebih. Aplikasi mencoba format `extra_body` DeepSeek/OpenAI/Gemini secara berurutan sampai ada yang diterima (HTTP 400 otomatis fallback). |
| `OCR_MAX_SIDE` | `1100` | Sisi maksimal gambar untuk detektor OCR. Nilai lebih besar menjaga titik desimal kecil seperti `0.05` tetap terbaca. |
| `OCR_SCALE` | `1.0` | Faktor skala gambar sebelum OCR (default `1.0`). |
| `CORNER` | `bottom-right` | Posisi overlay: `bottom-right` atau `bottom-left`. |
| `HOTKEY_TRIGGER` | `alt+q` | Hotkey untuk menampilkan overlay dan membaca layar. |
| `HOTKEY_HIDE` | `alt+w` | Hotkey untuk menyembunyikan overlay saat sedang tampil. |

> **Penting:** gunakan `DISABLE_THINKING=true` agar respons cepat dan bebas `ReadTimeout`, terutama untuk model dengan hidden reasoning tokens.

## Cara Penggunaan & Shortcut

Jalankan aplikasi:

```powershell
py screen_overlay.py
```

Jalankan self-test:

```powershell
py screen_overlay.py --self-test
```

Overlay tersembunyi saat startup dan hanya muncul ketika `HOTKEY_TRIGGER` ditekan.

| Aksi | Fungsi |
| --- | --- |
| `Alt+Q` | Tampilkan overlay dan mulai membaca layar (`HOTKEY_TRIGGER`). |
| `Alt+W` | Sembunyikan overlay saat sedang tampil (`HOTKEY_HIDE`); tampilkan lagi dengan `Alt+Q`. |
| Klik kiri overlay | Sembunyikan overlay sementara. |
| `Ctrl+C` di terminal | Keluar dari aplikasi. |

## Troubleshooting Singkat

- **`ReadTimeout`**
  - Pastikan `.env` berisi `DISABLE_THINKING=true`.
  - Pastikan router/endpoint lokal (mis. `9router` di `http://localhost:20128/v1`) aktif dan `API_BASE_URL` benar.
  - Cek `API_KEY`, `MODEL_NAME`, dan pertimbangkan menaikkan `API_TIMEOUT` bila jaringan lambat.
- **Respons lambat karena reasoning model**
  - Pilih model non-reasoning yang cepat (atau model flash) dan tetap setel `DISABLE_THINKING=true` agar fase thinking dilewati.
- **Perintah `python` membuka Microsoft Store di Windows**
  - Gunakan `py`, misalnya `py screen_overlay.py` dan `py -m pip install -r requirements.txt`.
- **API key jangan terunggah ke GitHub**
  - `.gitignore` sudah mengecualikan `.env` dan `__pycache__/`. Jangan commit `.env`; gunakan `.env.example` sebagai template.
