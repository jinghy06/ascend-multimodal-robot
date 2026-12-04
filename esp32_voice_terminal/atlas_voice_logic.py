"""Modular voice routing, local Qwen intent parsing, and state-event speech logic."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from atlas_demo_recorder import DemoCommandManager, is_valid_episode_dir, read_json, write_json

STOP_INTERRUPT_COMMANDS = frozenset({"stop_all", "follow_stop", "nav_cancel", "pause"})

_PUNCT_RE = re.compile(r"[\s，。！？；：、,.!?;:~～·…\"'“”‘’（）()\[\]【】]+")

_BARE_OBJECTS = {
    "橘子": ("orange", "orange", "橘子"),
    "橙子": ("orange", "orange", "橙子"),
    "桔子": ("orange", "orange", "桔子"),
    "杯子": ("", "cup", "杯子"),
    "纸杯": ("", "cup", "纸杯"),
    "瓶子": ("", "bottle", "瓶子"),
    "海绵": ("", "sponge", "海绵"),
    "海绵块": ("", "sponge", "海绵块"),
    "盒子": ("", "box", "盒子"),
    "小盒子": ("", "box", "小盒子"),
    "积木": ("", "block", "积木"),
    "方块": ("", "block", "方块"),
    "玩偶": ("", "doll", "玩偶"),
    "苹果": ("", "apple", "苹果"),
    "固体胶": ("", "gluestick", "固体胶"),
    "胶棒": ("", "gluestick", "胶棒"),
    "胶水": ("", "gluestick", "胶水"),
    "胶水棒": ("", "gluestick", "胶水棒"),
}

_GRASP_PATTERNS = tuple(
    re.compile(tpl)
    for tpl in (
        r"^(?:请|帮我)?(?:抓起|抓|拿起|抓取)(.+)$",
        r"^(?:请|帮我)?把(.+?)(?:拿起来|抓起来)$",
    )
)


def _norm(text: str) -> str:
    return _PUNCT_RE.sub("", text or "").lower()


def match_bridge_shortcut(text: str) -> dict[str, Any] | None:
    """Handle bridge-level shortcuts without altering the frozen 20-command catalog."""
    norm = _norm(text)
    if not norm:
        return None

    if norm in {"开始示教", "开始录制示教", "录制示教"}:
        return {"kind": "demo", "action": "start", "task": "pick up the orange", "reply": "好的，开始录制示教。"}
    if norm in {"结束示教", "停止示教", "保存示教"}:
        return {"kind": "demo", "action": "stop", "reply": "好的，正在保存示教。"}
    if norm in {"放弃示教", "取消示教", "丢弃示教"}:
        return {"kind": "demo", "action": "discard", "reply": "好的，已取消本次示教。"}

    for pat in _GRASP_PATTERNS:
        m = pat.match(norm)
        if not m:
            continue
        obj_phrase = m.group(1)
        if obj_phrase in _BARE_OBJECTS:
            color, obj_code, label = _BARE_OBJECTS[obj_phrase]
            params = {"color": color, "object": obj_code} if color else {"object": obj_code}
            return {
                "kind": "command",
                "task_id": "grasp",
                "params": params,
                "source": "shortcut",
                "ok": True,
                "reply": f"好的，去抓{label}。",
            }
    return None


def execute_demo_shortcut(action: str, work_dir: str | Path, task: str = "pick up the orange") -> dict[str, Any]:
    """Trigger local demo recorder actions from voice commands."""
    work_dir = Path(work_dir)
    cmd_path = work_dir / "demo_command.json"
    status_path = work_dir / "demo_status.json"
    status = read_json(status_path, {"recording": False})

    if action == "start":
        if status.get("recording"):
            return {"ok": True, "status": "already_recording"}
        base_id = time.strftime("%Y%m%d_%H%M%S")
        ep_id = base_id
        root = work_dir / "demonstrations" / ep_id
        suffix = 1
        while root.exists():
            ep_id = f"{base_id}_{suffix:02d}"
            root = work_dir / "demonstrations" / ep_id
            suffix += 1
        write_json(
            status_path,
            {"recording": False, "status": "starting", "episode_id": ep_id, "root": str(root), "frames": 0, "task": task, "error": None},
        )
        write_json(cmd_path, {"active": True, "episode_id": ep_id, "root": str(root), "task": task})
        return {"ok": True, "status": "starting", "episode_id": ep_id}

    if action == "stop":
        write_json(cmd_path, {"active": False})
        return {"ok": True, "status": "stopping"}

    if action == "discard":
        if status.get("recording"):
            write_json(cmd_path, {"active": False, "discard": True})
            return {"ok": True, "status": "canceling"}
        mgr = DemoCommandManager(gamepad_manager=None, directory=work_dir)
        return mgr.discard_last()

    return {"ok": False, "error": f"unknown demo action: {action}"}


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class LocalLlamaIntentClient:
    """Implements Router LlmParseClient protocol against local llama-server (127.0.0.1:8080)."""

    def __init__(self, catalog, url: str = "http://127.0.0.1:8080/v1/chat/completions", timeout: float = 2.5):
        self.catalog = catalog
        self.url = url
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}))
        self._catalog_text = catalog.llm_catalog_text()

    def parse(self, text: str) -> dict[str, Any]:
        prompt = (
            "你是机器车指令解析器。仅从下列白名单选择 task_id 与 params，无法匹配则填 unknown。"
            '严格输出一行 JSON：{"task_id":"...","params":{},"reply":"简短确认语"}\n'
            f"{self._catalog_text}\n用户：{text}"
        )
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 48,
            "cache_prompt": True,
            "stream": False,
        }
        req = Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                data = json.load(resp)
            content = data["choices"][0]["message"]["content"]
        except (URLError, OSError, TimeoutError, KeyError, IndexError, ValueError, TypeError) as exc:
            return {"ok": False, "error": f"llama intent error: {exc}"}

        parsed = _extract_json_object(content)
        if not parsed:
            return {"ok": False, "error": "invalid intent json"}
        task_id = str(parsed.get("task_id") or "unknown").strip()
        if task_id == "unknown":
            return {"ok": False, "error": "unknown intent"}
        params = parsed.get("params") or {}
        if not isinstance(params, dict):
            return {"ok": False, "error": "invalid params"}
        return {
            "ok": True,
            "task_id": task_id,
            "params": {str(k): str(v) for k, v in params.items()},
            "reply": str(parsed.get("reply") or ""),
        }


class StateEventWatcher:
    """Watches status JSON files and emits closed-vocabulary spoken feedback via feedback_policy."""

    def __init__(
        self,
        work_dir: str | Path,
        style_select: Callable[[dict], str] | None = None,
    ):
        self.work_dir = Path(work_dir)
        self.style_select = style_select
        self._last_variant: dict[str, str] = {}

        follow0 = read_json(self.work_dir / "visual_follow_status.json", {})
        self._prev_follow_active = bool(follow0.get("active", False))
        self._prev_follow_mode = str(follow0.get("mode") or "idle")
        self._prev_follow_found = bool(follow0.get("target_found", True))

        vla0 = read_json(self.work_dir / "vla_status.json", {})
        self._prev_vla_ts = float(vla0.get("timestamp", 0.0))

        demo0 = read_json(self.work_dir / "demo_status.json", {})
        self._prev_demo_key = (demo0.get("status"), demo0.get("episode_id"))

    def _speak_event(self, event: str) -> str:
        from voice_control.feedback_policy import render_feedback

        fb = render_feedback(
            event,
            self.style_select,
            tone="natural",
            previous=self._last_variant.get(event),
        )
        if fb.variant:
            self._last_variant[event] = fb.variant
        return fb.text

    def poll(self) -> list[tuple[str, str]]:
        from voice_control.feedback_policy import PHRASES

        out: list[tuple[str, str]] = []

        # 1. Visual follow transitions
        follow = read_json(self.work_dir / "visual_follow_status.json", {})
        if isinstance(follow, dict) and follow:
            active = bool(follow.get("active", False))
            mode = str(follow.get("mode") or "idle")
            found = bool(follow.get("target_found", self._prev_follow_found))
            if not self._prev_follow_active and active and mode == "person":
                out.append(("follow_started", self._speak_event("follow_started")))
            elif self._prev_follow_active and not active:
                if follow.get("error") or not self._prev_follow_found:
                    out.append(("follow_target_lost_stopped", self._speak_event("follow_target_lost_stopped")))
            self._prev_follow_active = active
            self._prev_follow_mode = mode
            self._prev_follow_found = found

        # 2. Resident VLA grasp events
        vla = read_json(self.work_dir / "vla_status.json", {})
        if isinstance(vla, dict) and vla:
            ts = float(vla.get("timestamp", 0.0))
            ev = vla.get("event")
            if ts > self._prev_vla_ts:
                self._prev_vla_ts = ts
                if isinstance(ev, str) and ev in PHRASES:
                    out.append((ev, self._speak_event(ev)))

        # 3. Demo recording saved / discarded
        demo = read_json(self.work_dir / "demo_status.json", {})
        if isinstance(demo, dict) and demo:
            key = (demo.get("status"), demo.get("episode_id"))
            if key != self._prev_demo_key:
                self._prev_demo_key = key
                if demo.get("status") == "saved":
                    demos_dir = self.work_dir / "demonstrations"
                    count = sum(1 for d in demos_dir.iterdir() if d.is_dir() and is_valid_episode_dir(d)) if demos_dir.is_dir() else 1
                    out.append(("demo_saved", f"示教已保存，共{max(1, count)}条"))
                elif demo.get("status") == "discarded":
                    out.append(("demo_discarded", "已丢弃一条示教"))

        return out
