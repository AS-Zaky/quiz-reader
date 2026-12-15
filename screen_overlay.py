import base64
import ctypes
import io
import os
import queue
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes

import keyboard
import mss
import numpy as np
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, RateLimitError
from PIL import Image

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:20128/v1")
API_KEY = os.getenv("API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "tokenizer/gemini-3.6-flash")
try:
    API_TIMEOUT = float(os.getenv("API_TIMEOUT", "25.0"))
except ValueError:
    API_TIMEOUT = 25.0
if API_TIMEOUT <= 0:
    API_TIMEOUT = 25.0
USE_LOCAL_OCR = os.getenv("USE_LOCAL_OCR", "true").strip().lower() in ("1", "true", "yes", "on")
DISABLE_THINKING = os.getenv("DISABLE_THINKING", "true").strip().lower() in ("1", "true", "yes", "on")
CORNER = os.getenv("CORNER", "bottom-right").strip().lower()
HOTKEY_TRIGGER = os.getenv("HOTKEY_TRIGGER", "alt+q")
HOTKEY_HIDE = os.getenv("HOTKEY_HIDE", "alt+w")

if CORNER not in ("bottom-right", "bottom-left"):
    CORNER = "bottom-right"

OVERLAY_WIDTH = 230
OVERLAY_ALPHA = 0.45
BG_COLOR = "#1a1f2b"
FG_COLOR = "#8b949e"
FONT = ("Segoe UI", 8)
PAD_X = 8
PAD_Y = 5
MARGIN = 8
AUTO_RESET_MS = 8_000
POLL_MS = 30
CROP_MARGIN = 0.15
MAX_IMAGE_WIDTH = 768
JPEG_QUALITY = 60
try:
    OCR_MAX_SIDE = int(os.getenv("OCR_MAX_SIDE", "1100"))
except ValueError:
    OCR_MAX_SIDE = 1100
if OCR_MAX_SIDE <= 0:
    OCR_MAX_SIDE = 1100
try:
    OCR_SCALE = float(os.getenv("OCR_SCALE", "1.0"))
except ValueError:
    OCR_SCALE = 1.0
if OCR_SCALE <= 0:
    OCR_SCALE = 1.0

STANDBY_TEXT = "Standby. Tekan hotkey untuk membaca layar."
LOADING_TEXT = "Membaca layar..."

SYSTEM_PROMPT = (
    "Baca teks soal di bawah dan langsung jawab dengan format: "
    "'<HURUF>. <jawaban singkat> — <alasan 1 kalimat>'. "
    "DILARANG menulis pembuka seperti 'Question context:' atau mengulang soal."
)
USER_PROMPT = SYSTEM_PROMPT

WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
GWL_EXSTYLE = -20
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SPI_GETWORKAREA = 0x0030

_ocr_engine = None
_ocr_init_lock = threading.Lock()
_ocr_run_lock = threading.Lock()
_reasoning_extras = [
    {"thinking": {"type": "disabled"}, "reasoning_effort": "low"},
    {"thinking": {"type": "disabled"}},
    {"reasoning_effort": "low"},
]


def capture_screen():
    with mss.MSS() as sct:
        shot = sct.grab(sct.monitors[1])
    return Image.frombytes("RGB", shot.size, shot.rgb)


def crop_margins(image):
    margin_x = int(image.width * CROP_MARGIN)
    margin_y = int(image.height * CROP_MARGIN)
    return image.crop((margin_x, margin_y, image.width - margin_x, image.height - margin_y))


def prepare_image(image):
    image = crop_margins(image).convert("L")
    if image.width > MAX_IMAGE_WIDTH:
        height = max(1, round(image.height * MAX_IMAGE_WIDTH / image.width))
        image = image.resize((MAX_IMAGE_WIDTH, height), Image.Resampling.LANCZOS)
    return image


def encode_screen_image(image):
    buffer = io.BytesIO()
    prepare_image(image).save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_init_lock:
            if _ocr_engine is None:
                from rapidocr_onnxruntime import RapidOCR

                kwargs = dict(
                    det_limit_type="max",
                    det_limit_side_len=OCR_MAX_SIDE,
                    use_angle_cls=False,
                    det_model_path=None,
                    rec_model_path=None,
                    rec_batch_num=1,
                )
                try:
                    _ocr_engine = RapidOCR(use_cls=False, **kwargs)
                except TypeError:
                    _ocr_engine = RapidOCR(**kwargs)
    return _ocr_engine


def join_ocr_text(result):
    lines = []
    for item in result or []:
        if len(item) > 1 and item[1]:
            line = str(item[1]).strip()
            if line:
                lines.append(line)
    return "\n".join(lines)


def prepare_ocr_image(image):
    image = crop_margins(image).convert("L")
    size = (round(image.width * OCR_SCALE), round(image.height * OCR_SCALE))
    return image.resize(size, Image.Resampling.BICUBIC)


def extract_text_ocr(image):
    engine = get_ocr_engine()
    image = prepare_ocr_image(image)
    with _ocr_run_lock:
        result, _ = engine(np.asarray(image))
    return join_ocr_text(result)


def warm_up_ocr(image=None):
    try:
        engine = get_ocr_engine()
        image = prepare_ocr_image(image if image is not None else capture_screen())
        with _ocr_run_lock:
            engine(np.asarray(image))
    except Exception:
        pass


def build_messages(text=None, image_b64=None):
    prompt = f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}" if USER_PROMPT != SYSTEM_PROMPT else SYSTEM_PROMPT
    if text:
        user_content = f"{prompt}\n\n{text}"
    elif image_b64:
        user_content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}",
                    "detail": "low",
                },
            },
        ]
    else:
        raise ValueError("Teks OCR atau gambar diperlukan.")
    return [{"role": "user", "content": user_content}]


def clean_answer(text):
    return text.replace("**", "").strip()


def extract_response_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "".join(extract_response_text(item) for item in content)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        return extract_response_text(content.get("content"))
    text = getattr(content, "text", None)
    if isinstance(text, str):
        return text
    piece = getattr(content, "content", None)
    return extract_response_text(piece) if piece is not None else ""


def _create_chat(client, messages, stream):
    params = dict(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.1,
        max_tokens=512,
        stream=stream,
    )
    if not DISABLE_THINKING:
        return client.chat.completions.create(**params)
    while True:
        extra_body = _reasoning_extras[0] if _reasoning_extras else None
        try:
            return client.chat.completions.create(
                **params,
                **({"extra_body": extra_body} if extra_body else {}),
            )
        except APIStatusError as exc:
            if exc.status_code != 400 or not _reasoning_extras:
                raise
            _reasoning_extras.pop(0)


def _stream_answer(stream, on_chunk):
    parts = []
    try:
        for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            piece = extract_response_text(
                getattr(getattr(choices[0], "delta", None), "content", None)
            )
            if not piece:
                continue
            parts.append(piece)
            if on_chunk:
                on_chunk(piece)
    finally:
        stream.close()
    return "".join(parts)


def ask_llm(text=None, image_b64=None, on_chunk=None):
    if not API_KEY:
        raise RuntimeError("API_KEY belum diatur di .env atau environment.")
    client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL, timeout=API_TIMEOUT, max_retries=0)
    messages = build_messages(text=text, image_b64=image_b64)
    try:
        stream = _create_chat(client, messages, stream=True)
        answer = clean_answer(_stream_answer(stream, on_chunk))
        if answer:
            return answer
        completion = _create_chat(client, messages, stream=False)
    except APIConnectionError as e:
        print(repr(e), file=sys.stderr)
        print(repr(e.__cause__), file=sys.stderr)
        cause_name = type(e.__cause__).__name__ if e.__cause__ is not None else type(e).__name__
        raise RuntimeError(f"Koneksi API gagal: {cause_name}") from e
    choices = getattr(completion, "choices", None)
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    answer = clean_answer(extract_response_text(getattr(message, "content", None)))
    if not answer:
        finish_reason = getattr(choice, "finish_reason", None)
        try:
            raw = completion.model_dump_json()
        except Exception:
            raw = repr(completion)
        print(
            f"Respons API kosong. finish_reason={finish_reason!r} raw={_short(raw, 500)}",
            file=sys.stderr,
        )
        raise RuntimeError("Respons API kosong (lihat terminal untuk detail).")
    if on_chunk:
        on_chunk(answer)
    return answer


def _short(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def log_timing(ocr_s, ttft_s, total_s):
    print(f"[timing] ocr={ocr_s:.2f}s ttft={ttft_s:.2f}s total={total_s:.2f}s", flush=True)


def format_error(exc):
    if isinstance(exc, AuthenticationError):
        return "Error API 401: API_KEY ditolak. Periksa konfigurasi."
    if isinstance(exc, RateLimitError):
        return "Error API 429: kuota atau rate limit tercapai. Coba lagi nanti."
    if isinstance(exc, APIConnectionError):
        return "Error koneksi: gagal menghubungi API. Periksa jaringan dan API_BASE_URL."
    if isinstance(exc, APIStatusError):
        detail = _short(exc.message or "", 120)
        return f"Error API {exc.status_code}: {detail}" if detail else f"Error API {exc.status_code}."
    return f"Error: {_short(str(exc) or exc.__class__.__name__, 160)}"


def enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def get_work_area(root):
    if sys.platform == "win32":
        rect = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
            return rect.left, rect.top, rect.right, rect.bottom
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def toplevel_hwnd(widget):
    user32 = ctypes.windll.user32
    user32.GetParent.argtypes = [wintypes.HWND]
    user32.GetParent.restype = wintypes.HWND
    child = widget.winfo_id()
    return user32.GetParent(child) or child


def apply_no_activate(hwnd):
    user32 = ctypes.windll.user32
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    user32.SetWindowLongW.restype = ctypes.c_long
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
    flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED
    user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, flags)


class ScreenOverlay:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self._busy = False
        self._visible = False
        self._reset_job = None
        self._response = ""

        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", OVERLAY_ALPHA)
        root.configure(bg=BG_COLOR)

        self.label = tk.Label(
            root,
            text="",
            bg=BG_COLOR,
            fg=FG_COLOR,
            font=FONT,
            justify="left",
            anchor="nw",
            wraplength=OVERLAY_WIDTH - 2 * PAD_X,
            padx=PAD_X,
            pady=PAD_Y,
        )
        self.label.pack(fill="both", expand=True)

        for widget in (root, self.label):
            widget.bind("<Button-1>", self._on_click)

        self.root.update_idletasks()
        self._apply_styles()
        self._render(STANDBY_TEXT)
        self.hide()
        root.after(POLL_MS, self._poll_events)

    def _apply_styles(self):
        if sys.platform == "win32":
            apply_no_activate(toplevel_hwnd(self.root))

    def _render(self, text):
        self.label.configure(text=clean_answer(str(text)))
        self.root.update_idletasks()

        height = self.label.winfo_reqheight()
        left, top, right, bottom = get_work_area(self.root)
        x = right - OVERLAY_WIDTH - MARGIN if CORNER == "bottom-right" else left + MARGIN
        y = max(top + MARGIN, bottom - height - MARGIN)
        self.root.geometry(f"{OVERLAY_WIDTH}x{height}+{x}+{y}")

    def show(self):
        self._apply_styles()
        self.root.deiconify()
        self._apply_styles()
        self.root.attributes("-topmost", True)
        self.root.lift()
        self._visible = True

    def hide(self):
        self._visible = False
        self.root.withdraw()

    def toggle(self):
        if self._visible:
            self.hide()

    def _on_click(self, _event):
        self.hide()
        return "break"

    def display(self, text):
        self._render(text)
        self._schedule_reset()

    def _schedule_reset(self):
        self._cancel_reset()
        self._reset_job = self.root.after(AUTO_RESET_MS, self._reset_to_standby)

    def _cancel_reset(self):
        if self._reset_job is not None:
            self.root.after_cancel(self._reset_job)
            self._reset_job = None

    def _reset_to_standby(self):
        self._reset_job = None
        self._response = ""
        self._render(STANDBY_TEXT)
        self.hide()

    def _start_reading(self):
        if self._busy:
            self.show()
            return
        self._busy = True
        self._response = ""
        self._cancel_reset()
        t0 = time.perf_counter()
        self.root.withdraw()
        self._visible = False
        self.root.update_idletasks()
        time.sleep(0.03)
        try:
            image = capture_screen()
        except Exception as exc:
            self._fail(format_error(exc))
            self.show()
            return
        self._render(LOADING_TEXT)
        self.show()
        threading.Thread(target=self._read_screen, args=(image, t0), daemon=True).start()

    def _read_screen(self, image=None, t0=None):
        if t0 is None:
            t0 = time.perf_counter()
        api_start = None
        first_chunk_at = None
        try:
            if image is None:
                image = capture_screen()
            ocr_text = ""
            if USE_LOCAL_OCR:
                try:
                    ocr_text = extract_text_ocr(image)
                except Exception:
                    ocr_text = ""
            if ocr_text:
                payload = {"text": ocr_text}
            else:
                payload = {"image_b64": encode_screen_image(image)}
            ocr_s = time.perf_counter() - t0
            api_start = time.perf_counter()

            def on_chunk(piece):
                nonlocal first_chunk_at
                if first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                self.events.put(("chunk", piece))

            answer = ask_llm(on_chunk=on_chunk, **payload)
            api_s = time.perf_counter() - api_start
            ttft_s = first_chunk_at - api_start if first_chunk_at is not None else api_s
            log_timing(ocr_s, ttft_s, time.perf_counter() - t0)
            self.events.put(("result", answer))
        except Exception as exc:
            now = time.perf_counter()
            api_s = now - api_start if api_start is not None else 0.0
            ocr_s = max(0.0, now - t0 - api_s)
            ttft_s = first_chunk_at - api_start if first_chunk_at is not None else api_s
            log_timing(ocr_s, ttft_s, now - t0)
            self.events.put(("error", format_error(exc)))

    def _finish(self, text):
        self._busy = False
        self._response = clean_answer(text)
        self.display(self._response)

    def _fail(self, message):
        self._busy = False
        self._response = ""
        self.display(message)

    def _poll_events(self):
        dirty = False
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "trigger":
                    self._start_reading()
                elif kind == "toggle":
                    self.toggle()
                elif kind == "chunk" and self._busy:
                    self._response += payload
                    dirty = True
                elif kind == "result" and self._busy:
                    if clean_answer(payload):
                        self._finish(payload)
                    else:
                        self._fail("Error: Respons API kosong.")
                    dirty = False
                elif kind == "error" and self._busy:
                    self._fail(payload)
                    dirty = False
        except queue.Empty:
            pass
        if dirty and self._busy:
            self._render(clean_answer(self._response) or LOADING_TEXT)
        self.root.after(POLL_MS, self._poll_events)


def register_hotkeys(overlay):
    keyboard.add_hotkey(HOTKEY_TRIGGER, lambda: overlay.events.put(("trigger", None)))
    keyboard.add_hotkey(HOTKEY_HIDE, lambda: overlay.events.put(("toggle", None)))


def main():
    if not API_KEY:
        raise SystemExit(
            "Error: API_KEY belum diatur. Salin .env.example menjadi .env lalu isi API_KEY."
        )
    enable_dpi_awareness()
    root = tk.Tk()
    overlay = ScreenOverlay(root)
    if USE_LOCAL_OCR:
        threading.Thread(target=warm_up_ocr, daemon=True).start()
    try:
        register_hotkeys(overlay)
    except Exception as exc:
        overlay.display(format_error(exc))
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        keyboard.unhook_all()
        root.destroy()


def _self_test():
    from PIL import ImageDraw, ImageFont

    sample = Image.new("RGB", (1920, 1080), (240, 240, 240))
    prepared = prepare_image(sample)
    assert prepared.mode == "L"
    assert prepared.size == (768, 432)
    raw = base64.b64decode(encode_screen_image(sample))
    assert raw[:2] == b"\xff\xd8"
    with Image.open(io.BytesIO(raw)) as jpeg:
        assert jpeg.format == "JPEG"
        assert jpeg.mode == "L"
        assert jpeg.size == (768, 432)
    small = prepare_image(Image.new("RGB", (640, 480)))
    assert small.size == (448, 336)

    text_messages = build_messages(text="Apa ibu kota Indonesia?")
    assert len(text_messages) == 1 and text_messages[0]["role"] == "user"
    user_content = text_messages[0]["content"]
    assert isinstance(user_content, str)
    assert user_content.startswith(SYSTEM_PROMPT) and "Apa ibu kota Indonesia?" in user_content
    image_messages = build_messages(image_b64="YWJj")
    assert len(image_messages) == 1 and image_messages[0]["role"] == "user"
    image_content = image_messages[0]["content"]
    assert image_content[0]["text"] == SYSTEM_PROMPT
    assert image_content[1]["image_url"]["url"] == "data:image/jpeg;base64,YWJj"
    assert SYSTEM_PROMPT == (
        "Baca teks soal di bawah dan langsung jawab dengan format: "
        "'<HURUF>. <jawaban singkat> — <alasan 1 kalimat>'. "
        "DILARANG menulis pembuka seperti 'Question context:' atau mengulang soal."
    )
    assert USER_PROMPT == SYSTEM_PROMPT
    assert clean_answer("  **A. Jakarta** — ibu kota ") == "A. Jakarta — ibu kota"
    prepared_ocr = prepare_ocr_image(sample)
    assert prepared_ocr.mode == "L"
    assert OCR_MAX_SIDE == 1100
    assert prepared_ocr.size == (round(1344 * OCR_SCALE), round(756 * OCR_SCALE))
    assert format_error(RuntimeError("API_KEY belum diatur.")).startswith("Error: API_KEY")
    assert len(format_error(RuntimeError("x" * 500))) <= 167
    assert extract_response_text(None) == ""
    assert extract_response_text("A. Jakarta") == "A. Jakarta"
    assert extract_response_text([{"type": "text", "text": "A. "}, {"text": "Jakarta"}]) == "A. Jakarta"
    assert extract_response_text({"content": [{"text": "A. Jakarta"}]}) == "A. Jakarta"
    assert extract_response_text([type("Part", (), {"text": "A. Jakarta"})()]) == "A. Jakarta"
    assert extract_response_text([{"type": "image_url"}]) == ""

    if USE_LOCAL_OCR:
        ocr_image = Image.new("RGB", (1200, 360), "white")
        draw = ImageDraw.Draw(ocr_image)
        try:
            font = ImageFont.truetype("arial.ttf", 56)
        except OSError:
            font = ImageFont.load_default(size=56)
        draw.text((300, 80), "Jawaban: Jakarta", fill="black", font=font)
        draw.text((300, 190), "Nilai: 0.05", fill="black", font=font)
        ocr_text = extract_text_ocr(ocr_image)
        assert "jakarta" in ocr_text.lower(), f"OCR gagal: {ocr_text!r}"
        assert "0.05" in ocr_text, f"OCR desimal gagal: {ocr_text!r}"
    print("self-test OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        main()
