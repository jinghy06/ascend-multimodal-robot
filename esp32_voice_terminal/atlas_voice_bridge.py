"""Atlas 端语音读取与语音回复桥接服务（阶段 2：KWS/ASR + 意图解析 + 事件闭环播报）。

数据流：
  UDP 127.0.0.1:5004 (16kHz int16 PCM, 20ms/640B, 来自 ESP32 USB 串口复用器)
    -> sherpa-onnx KWS ("你好小车"/"小车小车") + silero-VAD + streaming-zipformer 中文 ASR
    -> 桥接快捷词 / voice_control.router.Router（规则优先 + LocalLlamaIntentClient 兜底）
    -> 未命中任务则走本机 llama-server 8080 流式闲聊回复
    -> 监听 visual_follow_status.json / vla_status.json / demo_status.json 并用 feedback_policy 播报
    -> 文本发往 UDP 127.0.0.1:5007 (ESP32 本地 ESP-TTS) + 字幕发往 UDP 127.0.0.1:5008
"""

from __future__ import annotations

import argparse
import http.client
import json
import queue
import re
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from atlas_voice_logic import (
    DIRECT_WAKE_COMMANDS,
    STOP_INTERRUPT_COMMANDS,
    UNSUPPORTED_NAV_REPLIES,
    LocalLlamaIntentClient,
    StateEventWatcher,
    build_status_report,
    execute_demo_shortcut,
    match_bridge_shortcut,
    match_phonetic_command,
)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 320
PCM_FRAME_BYTES = FRAME_SAMPLES * 2  # 640 bytes = 20 ms
CHUNK_FRAMES = 3  # 60 ms = 960 samples fed to AsrPipeline


def add_voice_control_to_path(voice_root: Path) -> None:
    root_str = str(voice_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


SYSTEM_PROMPT = "你是机器人小车助手，只做简短中文闲聊，不超过20字。不要假装执行了移动、停止、跟随或抓取动作。"
SPLIT_PUNCT = set("，。！？；,!?;：:\n")
_EMPTY_PUNCT_RE = re.compile(r"[\s，。！？；：、,.!?;:~～·…\"'“”‘’（）()\[\]【】]+")


_LLAMA_STREAM_LOCK = threading.Lock()
_LLAMA_STREAM_CONNS: dict[tuple[str, int], http.client.HTTPConnection] = {}


def stream_local_llama(
    text: str,
    url: str,
    on_sentence,
    timeout: float = 15.0,
    cancel_event: threading.Event | None = None,
) -> str | None:
    """流式调用本机 llama-server，每凑满一小句立刻回调 on_sentence 实现边生成边播报。"""
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8080
    path = parsed.path or "/v1/chat/completions"
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.4,
        "max_tokens": 42,
        "cache_prompt": True,
        "stream": True,
    }
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    full_chunks: list[str] = []
    pending = ""
    with _LLAMA_STREAM_LOCK:
        conn = _LLAMA_STREAM_CONNS.pop((host, port), None)
        try:
            for attempt in range(2):
                if conn is None:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout)
                try:
                    conn.request("POST", path, body=body_bytes, headers=headers)
                    resp = conn.getresponse()
                    break
                except (http.client.HTTPException, OSError):
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    if attempt == 1:
                        raise
            for raw in resp:
                if cancel_event is not None and cancel_event.is_set():
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                data = json.loads(body)
                delta = data["choices"][0].get("delta", {}).get("content", "")
                if not delta:
                    continue
                full_chunks.append(delta)
                pending += delta
                if (len(pending) >= 4 and pending[-1] in SPLIT_PUNCT) or len(pending) >= 12:
                    seg = pending.strip()
                    if seg and on_sentence is not None and not (cancel_event and cancel_event.is_set()):
                        on_sentence(seg)
                    pending = ""
            if conn is not None and resp.headers.get("Connection", "").lower() != "close":
                _LLAMA_STREAM_CONNS[(host, port)] = conn
                conn = None
            rem = pending.strip()
            if rem and on_sentence is not None and not (cancel_event and cancel_event.is_set()):
                on_sentence(rem)
            result = "".join(full_chunks).strip()
            return result or None
        except (http.client.HTTPException, TimeoutError, KeyError, IndexError, ValueError, OSError):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            rem = pending.strip()
            if rem and on_sentence is not None and not (cancel_event and cancel_event.is_set()):
                on_sentence(rem)
            result = "".join(full_chunks).strip()
            return result or None


def query_local_llama(text: str, url: str, timeout: float = 15.0) -> str | None:
    return stream_local_llama(text, url, on_sentence=None, timeout=timeout)


class SpeakerStream:
    """将文本经 VITS 合成为 16kHz int16 PCM，并按 20ms 节拍发送到 UDP 5006。"""

    def __init__(self, tts_engine, target_host: str, target_port: int, resample_fn):
        self.tts = tts_engine
        self.target = (target_host, target_port)
        self.resample_fn = resample_fn
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._cache: dict[str, bytes] = {}
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=8)
        self._speaking_until = 0.0
        self._cancelled = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def is_speaking(self) -> bool:
        return time.monotonic() < self._speaking_until

    def cancel(self) -> None:
        self._cancelled = True
        self._speaking_until = 0.0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._cancelled = False
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
        self.sock.close()

    def _synthesize_pcm16k(self, text: str) -> bytes:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        t0 = time.monotonic()
        audio = self.tts.synthesize(text)
        samples = np.asarray(audio.samples, dtype=np.float32)
        if audio.sample_rate != SAMPLE_RATE:
            samples = self.resample_fn(samples, audio.sample_rate, SAMPLE_RATE)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        rem = len(pcm) % PCM_FRAME_BYTES
        if rem:
            pcm += b"\x00" * (PCM_FRAME_BYTES - rem)
        dt = time.monotonic() - t0
        print(f"[TTS] '{text}' -> {len(pcm)}B ({len(pcm)/32000:.2f}s audio) in {dt:.2f}s", flush=True)
        if len(text) <= 24 and len(self._cache) < 64:
            self._cache[text] = pcm
        return pcm

    def _worker(self) -> None:
        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                pcm = self._synthesize_pcm16k(text)
                total_frames = len(pcm) // PCM_FRAME_BYTES
                self._speaking_until = time.monotonic() + total_frames * 0.02 + 0.35
                next_tick = time.monotonic()
                for offset in range(0, len(pcm), PCM_FRAME_BYTES):
                    if self._cancelled:
                        break
                    self.sock.sendto(pcm[offset : offset + PCM_FRAME_BYTES], self.target)
                    next_tick += 0.02
                    sleep_for = next_tick - time.monotonic()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
            except Exception as exc:
                print(f"[TTS] error: {exc}", flush=True)


class EspTextSpeaker:
    """将中文回复文本发往 UDP 5007 -> atlas_serial_control -> ESP32-S3 本地 ESP-TTS 流式播报。"""

    def __init__(self, target_host: str, target_port: int):
        self.target = (target_host, target_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._speaking_until = 0.0
        self._saw_mute_frames = 0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return time.monotonic() < self._speaking_until

    def clear_speaking(self) -> None:
        with self._lock:
            self._speaking_until = 0.0
            self._saw_mute_frames = 0

    def observe_mic_peak(self, peak: int) -> bool:
        """Return True while mic input should remain suppressed during ESP32 TTS playback.

        Requires >= 2 strict-zero echo-mute frames before non-zero mic audio can clear
        speaking early, avoiding premature clear during USB/UART delivery latency.
        """
        with self._lock:
            if time.monotonic() >= self._speaking_until:
                self._saw_mute_frames = 0
                return False
            if peak <= 16:
                self._saw_mute_frames += 1
                return True
            if peak > 64 and self._saw_mute_frames >= 2:
                self._speaking_until = 0.0
                self._saw_mute_frames = 0
                return False
            return True

    def cancel(self) -> None:
        with self._lock:
            self._speaking_until = 0.0
            self._saw_mute_frames = 0
        try:
            self.sock.sendto(b'{"cmd":"tts_cancel"}', self.target)
            print("[ESP-TTS] -> tts_cancel", flush=True)
        except OSError as exc:
            print(f"[ESP-TTS] cancel error: {exc}", flush=True)

    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        now = time.monotonic()
        with self._lock:
            base = max(now, self._speaking_until)
            self._speaking_until = base + max(0.55, len(text) * 0.15 + 0.22)
            self._saw_mute_frames = 0
        try:
            self.sock.sendto(text.encode("utf-8"), self.target)
            print(f"[ESP-TTS] -> '{text}'", flush=True)
        except OSError as exc:
            print(f"[ESP-TTS] send error: {exc}", flush=True)

    def close(self) -> None:
        self.sock.close()


class SubtitleRenderer:
    """将顶部(听到的声音)和底部(对话回复)渲染为 160x28 1-bit 位图(560B)发往 ESP32 叠加显示。"""

    FONT_CANDIDATES = (
        "/usr/share/fonts/cjkuni-ukai/ukai.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    )

    def __init__(self, target_host: str, target_port: int):
        self.target = (target_host, target_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._font = None
        self._Image = None
        self._ImageDraw = None
        self._last_pair = ("", "")
        try:
            from PIL import Image, ImageDraw, ImageFont

            self._Image = Image
            self._ImageDraw = ImageDraw
            for fp in self.FONT_CANDIDATES:
                if Path(fp).is_file():
                    self._font = ImageFont.truetype(fp, 12)
                    break
            if self._font is None:
                self._font = ImageFont.load_default()
        except Exception as exc:
            print(f"[SUBTITLE] Pillow/font unavailable: {exc}", flush=True)

    def _fit_tail(self, text: str, max_chars: int = 12) -> str:
        text = (text or "").replace("\n", " ").strip()
        if len(text) <= max_chars:
            return text
        return "…" + text[-(max_chars - 1) :]

    def update(self, heard: str, reply: str) -> None:
        if self._Image is None or self._font is None:
            return
        pair = (heard or "", reply or "")
        with self._lock:
            if pair == self._last_pair:
                return
            self._last_pair = pair
            img = self._Image.new("1", (160, 28), 0)
            draw = self._ImageDraw.Draw(img)
            if pair[0]:
                draw.text((2, 1), self._fit_tail(pair[0]), fill=1, font=self._font)
            if pair[1]:
                draw.text((2, 15), self._fit_tail(pair[1]), fill=1, font=self._font)
            raw = img.tobytes()
        if len(raw) == 560:
            try:
                self.sock.sendto(raw, self.target)
            except OSError:
                pass

    def close(self) -> None:
        self.sock.close()


def write_command_record(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _llama_port_from_url(url: str) -> int:
    try:
        host_port = url.split("://", 1)[-1].split("/", 1)[0]
        return int(host_port.rsplit(":", 1)[-1])
    except (ValueError, IndexError):
        return 8080


def main() -> None:
    parser = argparse.ArgumentParser(description="Atlas ESP32 UDP voice bridge (ASR + reply + VITS TTS)")
    parser.add_argument("--voice-root", default="/root/ascend-multimodal-robot/voice_control")
    parser.add_argument("--mic-port", type=int, default=5004)
    parser.add_argument("--speaker-host", default="127.0.0.1")
    parser.add_argument("--speaker-port", type=int, default=5006)
    parser.add_argument("--tts-port", type=int, default=5007)
    parser.add_argument("--subtitle-port", type=int, default=5008)
    parser.add_argument("--tts-mode", choices=("esp", "vits", "none"), default="esp", help="esp=发文本给ESP32本地ESP-TTS, vits=Atlas本地VITS, none=静默")
    parser.add_argument("--llama-url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--enable-llm-intent", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--command-out", default="/root/so101-lekiwi/last_voice_command.json")
    parser.add_argument("--no-kws", action="store_true", help="跳过唤醒词，直接进行流式语音识别")
    parser.add_argument("--wake-reply", default="我在")
    parser.add_argument("--mic-gain", type=float, default=1.0, help="软件麦克风增益（默认 1.0 保持原波形）")
    parser.add_argument("--max-record-sec", type=float, default=3.8, help="唤醒后单次指令最长录音秒数")
    parser.add_argument("--asr-backend", choices=("auto", "sensevoice", "zipformer"), default="auto")
    parser.add_argument("--kws-threads", type=int, default=1)
    parser.add_argument("--asr-threads", type=int, default=2)
    args = parser.parse_args()

    voice_root = Path(args.voice_root)
    add_voice_control_to_path(voice_root)

    from voice_control.asr_engine import AsrPipeline, OfflineSenseVoiceAsrEngine, StreamingAsrEngine, VadSegmenter
    from voice_control.audio_source import resample_linear
    from voice_control.command_rules import CommandCatalog
    from voice_control.feedback_policy import LocalLlamaStyleClient, render_feedback
    from voice_control.kws_engine import KwsEngine
    from voice_control.router import Router
    from voice_control.tts_engine import TTSConfig, TTSEngine

    models_dir = voice_root / "models"
    catalog = CommandCatalog(voice_root / "configs" / "commands.yaml")
    intent_client = (
        LocalLlamaIntentClient(catalog, url=args.llama_url)
        if args.llama_url and args.enable_llm_intent
        else None
    )
    router = Router(catalog, llm=intent_client)

    class _AlwaysWake:
        def feed(self, _samples):
            return "always"

        def reset(self):
            pass

    if args.no_kws:
        kws = _AlwaysWake()
    else:
        kws = KwsEngine(
            models_dir / "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01",
            keywords_file=voice_root / "configs" / "keywords.txt",
            num_threads=args.kws_threads,
        )
    sv_dir = models_dir / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    use_sensevoice = args.asr_backend == "sensevoice" or (
        args.asr_backend == "auto" and (sv_dir / "model.int8.onnx").is_file()
    )
    if use_sensevoice:
        asr_backend = "sensevoice"
        asr = OfflineSenseVoiceAsrEngine(
            sv_dir,
            num_threads=args.asr_threads,
            language="zh",
            use_itn=True,
        )
    else:
        asr_backend = "zipformer"
        asr = StreamingAsrEngine(
            models_dir / "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
            num_threads=args.asr_threads,
        )
    vad = VadSegmenter(
        models_dir / "silero_vad_v4.onnx",
        threshold=0.32,
        min_silence_duration=0.28,
        min_speech_duration=0.12,
    )
    pipeline = AsrPipeline(kws, asr, vad=vad, max_record_sec=args.max_record_sec, post_speech_silence_sec=0.12)

    speaker = None
    if args.tts_mode == "esp":
        speaker = EspTextSpeaker(args.speaker_host, args.tts_port)
    elif args.tts_mode == "vits":
        tts_cfg = TTSConfig.from_yaml(voice_root / "configs" / "tts.yaml")
        tts_cfg.play = False
        tts_cfg.num_threads = 4
        tts = TTSEngine(tts_cfg)
        speaker = SpeakerStream(tts, args.speaker_host, args.speaker_port, resample_linear)
        if args.wake_reply:
            try:
                speaker._synthesize_pcm16k(args.wake_reply)
            except Exception as exc:
                print(f"[TTS] warmup failed: {exc}", flush=True)
    subtitle = SubtitleRenderer(args.speaker_host, args.subtitle_port)

    command_out = Path(args.command_out)
    work_dir = command_out.parent
    style_client = LocalLlamaStyleClient(port=_llama_port_from_url(args.llama_url), timeout=0.8) if args.llama_url else None
    event_watcher = StateEventWatcher(work_dir, style_select=style_client)

    mic_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    mic_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    mic_sock.bind(("127.0.0.1", args.mic_port))
    mic_sock.settimeout(0.2)

    running = True

    def handle_stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    print(
        f"[VOICE] Bridge ready: mic=127.0.0.1:{args.mic_port} -> spk={args.speaker_host}:{args.speaker_port} "
        f"(require_wake={not args.no_kws}, asr={asr_backend}, kws_t={args.kws_threads}, asr_t={args.asr_threads})",
        flush=True,
    )

    pcm_acc = bytearray()
    last_partial = ""
    last_state_poll = 0.0
    pending_state_events: list[tuple[str, str]] = []
    chat_cancel_lock = threading.Lock()
    active_chat_cancel: threading.Event | None = None
    llm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-llm")

    def _cancel_active_chat() -> None:
        nonlocal active_chat_cancel
        with chat_cancel_lock:
            if active_chat_cancel is not None:
                active_chat_cancel.set()

    def _dispatch_matched_outcome(text: str, outcome) -> None:
        reply = outcome.reply
        source = outcome.source
        if outcome.command_id in STOP_INTERRUPT_COMMANDS or outcome.command_id == "arm_relax":
            _cancel_active_chat()

        if outcome.command_id in UNSUPPORTED_NAV_REPLIES:
            reply = UNSUPPORTED_NAV_REPLIES[outcome.command_id]
            record = {
                "timestamp": time.time(),
                "text": text,
                "ok": False,
                "source": "unsupported_nav",
                "task_id": outcome.command_id,
                "params": outcome.params,
                "reply": reply,
            }
            try:
                write_command_record(command_out, record)
            except OSError:
                pass
            subtitle.update(f"听:{text}", f"答:{reply}")
            print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
            if speaker is not None:
                speaker.say(reply)
            return

        if outcome.command_id == "report_status":
            reply = build_status_report(work_dir)
            record = {
                "timestamp": time.time(),
                "text": text,
                "ok": True,
                "source": source,
                "task_id": "report_status",
                "params": {},
                "reply": reply,
            }
            try:
                write_command_record(command_out, record)
            except OSError:
                pass
            subtitle.update(f"听:{text}", f"答:{reply}")
            print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
            if speaker is not None:
                speaker.say(reply)
            return

        if outcome.command_id == "query_battery":
            executor_alive = (work_dir / "arm_status.json").is_file()
            record = {
                "timestamp": time.time(),
                "text": text,
                "ok": True,
                "source": source,
                "task_id": "query_battery",
                "params": {},
                "reply": reply,
            }
            try:
                write_command_record(command_out, record)
            except OSError:
                pass
            subtitle.update(f"听:{text}", "查询电量中…" if executor_alive else f"答:{reply}")
            print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
            if speaker is not None and not executor_alive:
                speaker.say(reply)
            return

        if outcome.command_id in STOP_INTERRUPT_COMMANDS:
            record = {
                "timestamp": time.time(),
                "text": text,
                "ok": True,
                "source": source,
                "task_id": outcome.command_id,
                "params": outcome.params,
                "reply": render_feedback("stopped_confirmed", None).text,
            }
            try:
                write_command_record(command_out, record)
            except OSError:
                pass
            if speaker is not None:
                speaker.cancel()
                speaker.say(record["reply"])
            subtitle.update(f"听:{text}", f"答:{record['reply']}")
            print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
            return

        if not reply:
            reply = catalog.fallback_reply
        subtitle.update(f"听:{text}", f"答:{reply}")
        record = {
            "timestamp": time.time(),
            "text": text,
            "ok": True,
            "source": source,
            "task_id": outcome.command_id,
            "params": outcome.params,
            "reply": reply,
        }
        print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
        try:
            write_command_record(command_out, record)
        except OSError:
            pass
        if speaker is not None:
            speaker.say(reply)

    def _match_fast_outcome(text: str):
        outcome = router.route(text)
        if not outcome.ok:
            phonetic = match_phonetic_command(text)
            if phonetic is not None:
                from types import SimpleNamespace

                outcome = SimpleNamespace(
                    ok=True,
                    command_id=phonetic["task_id"],
                    params=phonetic["params"],
                    source=phonetic["source"],
                    reply=phonetic["reply"],
                )
        return outcome

    def _handle_route_and_chat_async(text: str, pre_outcome=None) -> None:
        nonlocal active_chat_cancel
        cancel_ev = threading.Event()
        with chat_cancel_lock:
            if active_chat_cancel is not None:
                active_chat_cancel.set()
            active_chat_cancel = cancel_ev
        try:
            outcome = pre_outcome if pre_outcome is not None else _match_fast_outcome(text)
            if cancel_ev.is_set():
                return
            if outcome.ok:
                _dispatch_matched_outcome(text, outcome)
                return

            reply = outcome.reply
            source = outcome.source
            streamed_already = False
            if args.llama_url:
                shown_reply = []

                def _on_seg(seg):
                    if cancel_ev.is_set():
                        return
                    shown_reply.append(seg)
                    subtitle.update(f"听:{text}", f"答:{''.join(shown_reply)}")
                    if speaker is not None:
                        speaker.say(seg)

                llm_reply = stream_local_llama(
                    text,
                    args.llama_url,
                    on_sentence=_on_seg,
                    cancel_event=cancel_ev,
                )
                if cancel_ev.is_set():
                    return
                if llm_reply:
                    reply = llm_reply
                    source = "llama_chat"
                    streamed_already = True
            if not reply:
                reply = catalog.fallback_reply
            subtitle.update(f"听:{text}", f"答:{reply}")
            record = {
                "timestamp": time.time(),
                "text": text,
                "ok": False,
                "source": source,
                "task_id": outcome.command_id,
                "params": outcome.params,
                "reply": reply,
            }
            print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
            try:
                write_command_record(command_out, record)
            except OSError:
                pass
            if speaker is not None and not streamed_already:
                speaker.say(reply)
        except Exception as exc:
            print(f"[VOICE] Async route error: {exc}", flush=True)

    try:
        while running:
            now = time.monotonic()
            if now - last_state_poll >= 0.25:
                last_state_poll = now
                pending_state_events.extend(event_watcher.poll())
            if pipeline.state == pipeline.LISTENING and pending_state_events:
                for ev_name, speech in pending_state_events:
                    print(f"[STATE] {ev_name} -> '{speech}'", flush=True)
                    subtitle.update(f"状:{ev_name}", f"答:{speech}")
                    if speaker is not None:
                        speaker.say(speech)
                pending_state_events.clear()

            try:
                data, _ = mic_sock.recvfrom(2048)
            except socket.timeout:
                continue
            if len(data) != PCM_FRAME_BYTES:
                continue
            pcm_i16 = np.frombuffer(data, dtype=np.int16)
            if speaker is not None:
                if isinstance(speaker, EspTextSpeaker):
                    if speaker.observe_mic_peak(int(np.max(np.abs(pcm_i16)))):
                        pcm_acc.clear()
                        continue
                elif speaker.is_speaking:
                    pcm_acc.clear()
                    continue
            pcm_acc.extend(data)
            if len(pcm_acc) < PCM_FRAME_BYTES * CHUNK_FRAMES:
                continue
            samples = np.frombuffer(pcm_acc, dtype=np.int16).astype(np.float32) / 32768.0
            if args.mic_gain != 1.0:
                samples = np.clip(samples * args.mic_gain, -1.0, 1.0)
            pcm_acc.clear()
            events = pipeline.feed(samples)
            for event in events:
                etype = event.get("type")
                if etype == "wake":
                    last_partial = ""
                    keyword = str(event.get("keyword") or "你好小车")
                    direct_tid = DIRECT_WAKE_COMMANDS.get(keyword)
                    if direct_tid:
                        _cancel_active_chat()
                        pipeline.cancel_recording()
                        reply = (
                            render_feedback("stopped_confirmed", None).text
                            if direct_tid == "stop_all"
                            else "好的，正在给机械臂卸力。"
                        )
                        record = {
                            "timestamp": time.time(),
                            "text": keyword,
                            "ok": True,
                            "source": "kws_direct",
                            "task_id": direct_tid,
                            "params": {},
                            "reply": reply,
                        }
                        try:
                            write_command_record(command_out, record)
                        except OSError:
                            pass
                        if speaker is not None:
                            speaker.cancel()
                            speaker.say(reply)
                        subtitle.update(f"听:{keyword}", f"答:{reply}")
                        print(f"[WAKE-DIRECT] {json.dumps(record, ensure_ascii=False)}", flush=True)
                        continue
                    print(f"[WAKE] {event}", flush=True)
                    _cancel_active_chat()
                    subtitle.update(f"听:{keyword}", f"答:{args.wake_reply}" if args.wake_reply else "")
                    if speaker is not None and args.wake_reply:
                        speaker.cancel()
                        speaker.say(args.wake_reply)
                elif etype == "partial":
                    ptext = (event.get("text") or "").strip()
                    if ptext and ptext != last_partial:
                        last_partial = ptext
                        print(f"[PARTIAL] {ptext}", flush=True)
                        subtitle.update(f"听:{ptext}", "")
                elif etype == "final":
                    last_partial = ""
                    text = (event.get("text") or "").strip()
                    if not text or not _EMPTY_PUNCT_RE.sub("", text):
                        continue
                    decode_ms = getattr(asr, "last_decode_ms", 0.0)
                    audio_s = getattr(asr, "last_audio_sec", 0.0)
                    end_reason = getattr(pipeline, "last_finalize_reason", "")
                    if decode_ms > 0.0:
                        details = f"{decode_ms:.0f} ms"
                        if audio_s > 0.0:
                            details += f", audio={audio_s:.2f}s"
                        if end_reason:
                            details += f", end={end_reason}"
                        print(f"[ASR] '{text}' ({details})", flush=True)
                    else:
                        print(f"[ASR] '{text}'", flush=True)

                    shortcut = match_bridge_shortcut(text)
                    if shortcut and shortcut["kind"] == "demo":
                        res = execute_demo_shortcut(shortcut["action"], work_dir, task=shortcut.get("task"))
                        reply = shortcut["reply"] if res.get("ok") else (res.get("error") or "示教操作失败")
                        subtitle.update(f"听:{text}", f"答:{reply}")
                        print(f"[DEMO] {res}", flush=True)
                        if speaker is not None:
                            speaker.say(reply)
                        continue

                    if shortcut and shortcut["kind"] == "command":
                        tid = shortcut["task_id"]
                        executor_alive = (work_dir / "arm_status.json").is_file()
                        if tid in STOP_INTERRUPT_COMMANDS or tid == "arm_relax":
                            _cancel_active_chat()
                        record = {
                            "timestamp": time.time(),
                            "text": text,
                            "ok": True,
                            "source": shortcut["source"],
                            "task_id": tid,
                            "params": shortcut["params"],
                            "reply": shortcut["reply"],
                        }
                        try:
                            write_command_record(command_out, record)
                        except OSError:
                            pass
                        suppress_tts = tid == "query_battery" and executor_alive
                        subtitle.update(f"听:{text}", "查询电量中…" if suppress_tts else f"答:{shortcut['reply']}")
                        print(f"[FINAL] {json.dumps(record, ensure_ascii=False)}", flush=True)
                        if speaker is not None and not suppress_tts:
                            if tid in STOP_INTERRUPT_COMMANDS or tid == "arm_relax":
                                speaker.cancel()
                            speaker.say(shortcut["reply"])
                        continue

                    if not args.enable_llm_intent:
                        fast_outcome = _match_fast_outcome(text)
                        if fast_outcome.ok:
                            _dispatch_matched_outcome(text, fast_outcome)
                            continue
                        subtitle.update(f"听:{text}", "思考中…")
                        llm_pool.submit(_handle_route_and_chat_async, text, fast_outcome)
                    else:
                        subtitle.update(f"听:{text}", "思考中…")
                        llm_pool.submit(_handle_route_and_chat_async, text)
    finally:
        _cancel_active_chat()
        llm_pool.shutdown(wait=False)
        mic_sock.close()
        subtitle.close()
        if speaker is not None:
            speaker.close()


if __name__ == "__main__":
    main()
