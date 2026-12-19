"""Modular voice routing, local Qwen intent parsing, and state-event speech logic."""

from __future__ import annotations

from difflib import SequenceMatcher
import http.client
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from atlas_demo_recorder import DemoCommandManager, is_valid_episode_dir, read_json, write_json

STOP_INTERRUPT_COMMANDS = frozenset({"stop_all", "follow_stop", "nav_cancel", "pause", "laser_stop"})

DIRECT_WAKE_COMMANDS = {
    "小车停下": "stop_all",
    "小车急停": "stop_all",
    "小车卸力": "arm_relax",
}

UNSUPPORTED_NAV_REPLIES = {
    "where_am_i": "当前未启用建图定位，无法查询房间位置。",
    "nav_to": "当前未开启自主导航，可以说跟我走或激光笔模式。",
    "go_home": "当前未开启自主导航，可以说跟我走或激光笔模式。",
    "nav_cancel": "当前没有进行中的导航任务。",
}

_RELAX_PHRASES = frozenset({
    "卸力",
    "泄力",
    "械力",
    "松力",
    "解力",
    "机械臂卸力",
    "机械臂泄力",
    "机械臂械力",
    "机械预械力",
    "手臂卸力",
    "手臂泄力",
    "手臂械力",
    "给机械臂卸力",
    "帮机械臂卸力",
    "放松手臂",
    "放松机械臂",
    "机械臂放松",
    "手臂放松",
    "关闭力矩",
    "关闭舵机力矩",
    "松开舵机",
    "解除力矩",
    "小车卸力",
    "舵机卸力",
})

_ENABLE_PHRASES = frozenset({
    "上力",
    "机械臂上力",
    "机械必上力",
    "机械臂上利",
    "机械必上利",
    "机械臂上面",
    "手臂上力",
    "手臂上利",
    "给机械臂上力",
    "锁紧机械臂",
    "锁定机械臂",
    "机械臂锁紧",
    "机械臂锁上",
    "锁住机械臂",
    "锁住手臂",
    "锁臂",
    "锁定手臂",
    "开启力矩",
    "保持姿态",
    "恢复力矩",
})

_RESET_SHORTCUT_PHRASES = frozenset({
    "归位",
    "复位",
    "回原点",
    "回初始位置",
})

_STOP_SHORTCUT_PHRASES = frozenset({
    "停",
    "先停",
    "停一下",
    "等一下",
    "暂停一下",
    "别跟",
    "别跟了",
    "别跟着了",
    "急停",
    "紧急停止",
    "别动",
    "停住",
    "马上停",
    "立刻停",
    "小车停下",
    "小车急停",
})

_BATTERY_SHORTCUT_PHRASES = frozenset({
    "电量",
    "查电",
    "电量多少",
    "还有电吗",
    "多少电",
    "电池电压",
    "查电量",
    "查一下电量",
    "看看电量",
    "看看电压",
    "电压多少",
    "还有多少电",
})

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
        r"^(?:请|帮我)?(?:抓起|抓|拿起|抓取)(?:一下|那个|这个|那根|这根)?(.+?)(?:吧)?$",
        r"^(?:请|帮我)?把(?:那个|这个|那根|这根)?(.+?)(?:拿起来|抓起来)(?:吧)?$",
    )
)


def _norm(text: str) -> str:
    return _PUNCT_RE.sub("", text or "").lower()


def match_bridge_shortcut(text: str) -> dict[str, Any] | None:
    """Handle bridge-level shortcuts without altering the frozen 20-command catalog."""
    norm = _norm(text)
    if not norm:
        return None

    stripped = re.sub(r"^(?:请|帮我|麻烦你|麻烦|能不能|给我|快点|赶紧)+", "", norm)
    stripped = re.sub(r"(?:一下|吧|呀|啊|好吗|行吗)+$", "", stripped)
    if norm in _STOP_SHORTCUT_PHRASES or stripped in _STOP_SHORTCUT_PHRASES:
        return {
            "kind": "command",
            "task_id": "stop_all",
            "params": {},
            "source": "shortcut",
            "ok": True,
            "reply": "停好了。",
        }
    if norm in _BATTERY_SHORTCUT_PHRASES or stripped in _BATTERY_SHORTCUT_PHRASES:
        return {
            "kind": "command",
            "task_id": "query_battery",
            "params": {},
            "source": "shortcut",
            "ok": True,
            "reply": "正在查询电量。",
        }
    if norm in _RELAX_PHRASES or stripped in _RELAX_PHRASES:
        return {
            "kind": "command",
            "task_id": "arm_relax",
            "params": {},
            "source": "shortcut",
            "ok": True,
            "reply": "好的，正在给机械臂卸力。",
        }
    if norm in _ENABLE_PHRASES or stripped in _ENABLE_PHRASES:
        return {
            "kind": "command",
            "task_id": "arm_enable",
            "params": {},
            "source": "shortcut",
            "ok": True,
            "reply": "好的，正在给机械臂上力。",
        }
    if norm in _RESET_SHORTCUT_PHRASES or stripped in _RESET_SHORTCUT_PHRASES:
        return {
            "kind": "command",
            "task_id": "arm_reset",
            "params": {},
            "source": "shortcut",
            "ok": True,
            "reply": "好的，机械臂归位。",
        }

    if norm in {"开始示教", "开始录制示教", "录制示教"}:
        return {"kind": "demo", "action": "start", "reply": "好的，开始录制示教。"}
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


# Fallback toneless pinyin table for core robot command characters (used if pypinyin is absent).
_FALLBACK_PINYIN_MAP: dict[str, str] = {
    "机": "ji", "械": "xie", "界": "jie", "臂": "bi", "碧": "bi", "必": "bi", "闭": "bi",
    "卸": "xie", "泄": "xie", "谢": "xie", "血": "xue", "力": "li", "丽": "li", "利": "li",
    "礼": "li", "上": "shang", "手": "shou", "收": "shou", "起": "qi", "洗": "xi",
    "归": "gui", "位": "wei", "为": "wei", "微": "wei", "复": "fu", "折": "zhe", "叠": "die",
    "放": "fang", "下": "xia", "松": "song", "停": "ting", "止": "zhi", "急": "ji",
    "电": "dian", "量": "liang", "多": "duo", "少": "shao", "压": "ya", "查": "cha",
    "跟": "gen", "等": "deng", "我": "wo", "走": "zou", "着": "zhe", "别": "bie", "来": "lai",
    "激": "ji", "光": "guang", "笔": "bi", "模": "mo", "式": "shi", "红": "hong", "点": "dian",
    "抓": "zhua", "取": "qu", "固": "gu", "体": "ti", "胶": "jiao", "棒": "bang",
    "重": "chong", "新": "xin", "再": "zai", "次": "ci", "状": "zhuang", "态": "tai",
    "汇": "hui", "报": "bao", "锁": "suo", "定": "ding", "紧": "jin", "住": "zhu",
    "小": "xiao", "车": "che", "开": "kai", "始": "shi", "结": "jie", "束": "shu",
}


def _to_pinyin_str(text: str) -> str:
    try:
        from pypinyin import Style, lazy_pinyin

        return "".join(lazy_pinyin(text, style=Style.NORMAL)).lower()
    except Exception:
        return "".join(_FALLBACK_PINYIN_MAP.get(ch, ch) for ch in text).lower()


# (canonical_phrase, task_id, params, reply)
_PHONETIC_COMMANDS: tuple[tuple[str, str, dict[str, Any], str], ...] = (
    ("机械臂卸力", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("手臂卸力", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("小车卸力", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("放松机械臂", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("放松手臂", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("关闭力矩", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("卸载力矩", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("卸力", "arm_relax", {}, "好的，正在给机械臂卸力。"),
    ("机械臂上力", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("手臂上力", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("锁定机械臂", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("锁住机械臂", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("锁紧机械臂", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("锁定手臂", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("锁住手臂", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("开启力矩", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("上力", "arm_enable", {}, "好的，正在给机械臂上力。"),
    ("机械臂归位", "arm_reset", {}, "好的，机械臂归位。"),
    ("手臂归位", "arm_reset", {}, "好的，机械臂归位。"),
    ("机械臂复位", "arm_reset", {}, "好的，机械臂归位。"),
    ("手臂复位", "arm_reset", {}, "好的，机械臂归位。"),
    ("归位", "arm_reset", {}, "好的，机械臂归位。"),
    ("复位", "arm_reset", {}, "好的，机械臂归位。"),
    ("收起手臂", "arm_fold", {}, "好的，收起手臂。"),
    ("收起机械臂", "arm_fold", {}, "好的，收起手臂。"),
    ("折叠手臂", "arm_fold", {}, "好的，收起手臂。"),
    ("折叠机械臂", "arm_fold", {}, "好的，收起手臂。"),
    ("收臂", "arm_fold", {}, "好的，收起手臂。"),
    ("张开夹爪", "place", {}, "好的，放下。"),
    ("松开夹爪", "place", {}, "好的，放下。"),
    ("放下", "place", {}, "好的，放下。"),
    ("松手", "place", {}, "好的，放下。"),
    ("小车停下", "stop_all", {}, "停好了。"),
    ("小车急停", "stop_all", {}, "停好了。"),
    ("紧急停止", "stop_all", {}, "停好了。"),
    ("停止", "stop_all", {}, "停好了。"),
    ("急停", "stop_all", {}, "停好了。"),
    ("电量多少", "query_battery", {}, "正在查询电量。"),
    ("电压多少", "query_battery", {}, "正在查询电量。"),
    ("还有多少电", "query_battery", {}, "正在查询电量。"),
    ("查电量", "query_battery", {}, "正在查询电量。"),
    ("跟着我", "follow_start", {}, "好，我跟着你。"),
    ("跟着我走", "follow_start", {}, "好，我跟着你。"),
    ("跟我走", "follow_start", {}, "好，我跟着你。"),
    ("跟我来", "follow_start", {}, "好，我跟着你。"),
    ("跟上我", "follow_start", {}, "好，我跟着你。"),
    ("跟上", "follow_start", {}, "好，我跟着你。"),
    ("跟住我", "follow_start", {}, "好，我跟着你。"),
    ("开始跟随", "follow_start", {}, "好，我跟着你。"),
    ("跟随我", "follow_start", {}, "好，我跟着你。"),
    ("停止跟随", "follow_stop", {}, "好的，我停止跟随。"),
    ("别跟了", "follow_stop", {}, "好的，我停止跟随。"),
    ("激光笔模式", "laser_start", {}, "好的，开启激光笔模式。"),
    ("红点模式", "laser_start", {}, "好的，开启激光笔模式。"),
    ("跟踪激光", "laser_start", {}, "好的，开启激光笔模式。"),
    ("关闭激光", "laser_stop", {}, "好的，关闭激光笔模式。"),
    ("停止激光", "laser_stop", {}, "好的，关闭激光笔模式。"),
    ("抓起固体胶", "grasp", {"object": "gluestick"}, "好的，去抓固体胶。"),
    ("抓取固体胶", "grasp", {"object": "gluestick"}, "好的，去抓固体胶。"),
    ("拿起固体胶", "grasp", {"object": "gluestick"}, "好的，去抓固体胶。"),
    ("抓固体胶", "grasp", {"object": "gluestick"}, "好的，去抓固体胶。"),
    ("抓胶棒", "grasp", {"object": "gluestick"}, "好的，去抓固体胶。"),
    ("抓取", "grasp", {}, "好的，开始抓取。"),
    ("重新抓取", "grasp_retry", {}, "好的，重新抓取。"),
    ("再抓一次", "grasp_retry", {}, "好的，重新抓取。"),
    ("汇报状态", "report_status", {}, ""),
    ("当前状态", "report_status", {}, ""),
)

_PHONETIC_NEGATIONS = ("不要", "不想", "不用", "先别", "暂时不", "不是", "别")
_PHONETIC_CACHE: list[tuple[str, str, str, dict[str, Any], str]] | None = None


def _get_phonetic_entries() -> list[tuple[str, str, str, dict[str, Any], str]]:
    global _PHONETIC_CACHE
    if _PHONETIC_CACHE is None:
        _PHONETIC_CACHE = [
            (phrase, _to_pinyin_str(phrase), tid, params, reply)
            for phrase, tid, params, reply in _PHONETIC_COMMANDS
        ]
    return _PHONETIC_CACHE


def match_phonetic_command(text: str) -> dict[str, Any] | None:
    """Match noisy Chinese ASR transcripts to robot commands via toneless pinyin."""
    norm = _norm(text)
    if not norm:
        return None
    stripped = re.sub(r"^(?:请|帮我|麻烦你|麻烦|能不能|给我|快点|赶紧)+", "", norm)
    stripped = re.sub(r"(?:一下|吧|呀|啊|好吗|行吗)+$", "", stripped)
    if not stripped or len(stripped) > 10:
        return None

    # Guard against negations (allow exact "别动"/"别跟了").
    if stripped not in {"别动", "别跟了"} and any(neg in stripped for neg in _PHONETIC_NEGATIONS):
        return None

    py = _to_pinyin_str(stripped)
    if not py:
        return None

    entries = _get_phonetic_entries()

    # Pass 1: exact toneless pinyin match.
    for _phrase, cand_py, tid, params, reply in entries:
        if py == cand_py:
            return {
                "kind": "command",
                "task_id": tid,
                "params": dict(params),
                "source": "phonetic",
                "ok": True,
                "reply": reply,
            }

    # Pass 2: exact pinyin substring match for >= 4-char canonical phrases.
    for phrase, cand_py, tid, params, reply in entries:
        if len(phrase) >= 4 and cand_py in py:
            return {
                "kind": "command",
                "task_id": tid,
                "params": dict(params),
                "source": "phonetic",
                "ok": True,
                "reply": reply,
            }

    # Pass 3: fuzzy pinyin similarity (requires >= 3 chars, ratio >= 0.80, margin >= 0.05).
    if len(stripped) >= 3:
        best_score = 0.0
        best_entry = None
        second_diff_tid_score = 0.0
        scores_by_tid: dict[str, float] = {}
        for phrase, cand_py, tid, params, reply in entries:
            if len(phrase) < 3 or abs(len(stripped) - len(phrase)) > 2:
                continue
            ratio = SequenceMatcher(None, py, cand_py).ratio()
            if ratio > scores_by_tid.get(tid, 0.0):
                scores_by_tid[tid] = ratio
            if ratio > best_score:
                best_score = ratio
                best_entry = (tid, params, reply)
        if best_entry is not None and best_score >= 0.80:
            best_tid = best_entry[0]
            for tid, sc in scores_by_tid.items():
                if tid != best_tid and sc > second_diff_tid_score:
                    second_diff_tid_score = sc
            if best_score - second_diff_tid_score >= 0.05:
                tid, params, reply = best_entry
                return {
                    "kind": "command",
                    "task_id": tid,
                    "params": dict(params),
                    "source": "phonetic",
                    "ok": True,
                    "reply": reply,
                }
    return None


def _has_active_demo_recorder() -> bool:
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return True
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_text(errors="ignore")
        except OSError:
            continue
        if "so101_lekiwi_gamepad.py" in cmdline or "atlas_leader_host.py" in cmdline:
            return True
    return False


def _resolve_demo_task(work_dir: Path, explicit_task: str | None, status: dict[str, Any]) -> str:
    if explicit_task and str(explicit_task).strip():
        return str(explicit_task).strip()
    task_file = work_dir / "last_demo_task.txt"
    try:
        saved = task_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    except OSError:
        pass
    st_task = str(status.get("task") or "").strip() if isinstance(status, dict) else ""
    return st_task or "pick up the orange"


def execute_demo_shortcut(
    action: str,
    work_dir: str | Path,
    task: str | None = None,
    check_recorder: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Trigger local demo recorder actions from voice commands."""
    work_dir = Path(work_dir)
    cmd_path = work_dir / "demo_command.json"
    status_path = work_dir / "demo_status.json"
    status = read_json(status_path, {"recording": False})

    if action == "start":
        if status.get("recording"):
            return {"ok": True, "status": "already_recording"}
        recorder_ok = check_recorder() if check_recorder is not None else _has_active_demo_recorder()
        if not recorder_ok:
            return {"ok": False, "error": "请先开启手柄或主臂遥控，再开始示教"}
        resolved_task = _resolve_demo_task(work_dir, task, status)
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
            {"recording": False, "status": "starting", "episode_id": ep_id, "root": str(root), "frames": 0, "task": resolved_task, "error": None},
        )
        write_json(cmd_path, {"active": True, "episode_id": ep_id, "root": str(root), "task": resolved_task})
        return {"ok": True, "status": "starting", "episode_id": ep_id, "task": resolved_task}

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


class _MtimeJsonCache:
    """Only re-reads and parses a JSON file when its (mtime_ns, size) changes."""

    def __init__(self, path: str | Path, default: Any = None):
        self.path = Path(path)
        self.default = default
        self._sig: tuple[int, int] | None = None
        self._value: Any = default

    def read(self) -> Any:
        try:
            st = self.path.stat()
        except OSError:
            self._sig = None
            return self.default
        sig = (st.st_mtime_ns, st.st_size)
        if sig == self._sig:
            return self._value
        val = read_json(self.path, self.default)
        self._sig = sig
        self._value = val
        return val


class LocalLlamaIntentClient:
    """Implements Router LlmParseClient protocol against local llama-server (127.0.0.1:8080)."""

    def __init__(self, catalog, url: str = "http://127.0.0.1:8080/v1/chat/completions", timeout: float = 6.0):
        self.catalog = catalog
        self.url = url
        self.timeout = timeout
        parsed = urlparse(url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or 8080
        self._path = parsed.path or "/v1/chat/completions"
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._catalog_text = catalog.llm_catalog_text()

    def _post_json(self, body: bytes) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for attempt in range(2):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
            try:
                self._conn.request("POST", self._path, body=body, headers=headers)
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise OSError(f"HTTP {resp.status}")
                return json.loads(raw.decode("utf-8"))
            except (http.client.HTTPException, OSError, ValueError):
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                if attempt == 1:
                    raise
        raise OSError("llama intent request failed")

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
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            with self._lock:
                data = self._post_json(body)
            content = data["choices"][0]["message"]["content"]
        except (http.client.HTTPException, OSError, TimeoutError, KeyError, IndexError, ValueError, TypeError) as exc:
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


def _read_mem_avail_mib(meminfo_path: str | Path = "/proc/meminfo") -> int | None:
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def build_status_report(work_dir: str | Path) -> str:
    """Synthesize a concise Chinese spoken summary from real status files."""
    work_dir = Path(work_dir)
    follow = read_json(work_dir / "visual_follow_status.json", {})
    vla = read_json(work_dir / "vla_status.json", {})
    yolo = read_json(work_dir / "yolo_grasp_status.json", {})
    arm = read_json(work_dir / "arm_status.json", {})
    demo = read_json(work_dir / "demo_status.json", {})

    if isinstance(demo, dict) and demo.get("recording"):
        activity = "正在录制示教"
    elif isinstance(yolo, dict) and yolo.get("state") in ("SEARCH", "APPROACH", "PREGRASP", "GRASP", "CLOSE", "LIFT") and not yolo.get("finished"):
        activity = "正在视觉抓取"
    elif isinstance(vla, dict) and vla.get("state") == "running":
        activity = "正在执行抓取任务"
    elif isinstance(vla, dict) and vla.get("state") == "loading":
        activity = "正在加载抓取模型"
    elif isinstance(follow, dict) and follow.get("active"):
        mode = follow.get("mode")
        activity = "正在激光指引跟随" if mode == "laser" else "正在人体跟随"
    else:
        activity = "当前待命中"

    parts = [activity]
    arm_state_map = {
        "home": "机械臂已归位",
        "fold": "机械臂已收起",
        "relaxed": "机械臂已卸力",
        "holding": "机械臂已上力",
        "placed": "夹爪已松开",
        "moving": "机械臂移动中",
        "no_hardware": "未连接机械臂",
    }
    if isinstance(arm, dict) and arm.get("state") in arm_state_map:
        parts.append(arm_state_map[arm["state"]])
    if isinstance(arm, dict) and isinstance(arm.get("voltage_v"), (int, float)):
        parts.append(f"电压{float(arm['voltage_v']):.1f}伏")
    mem_mib = _read_mem_avail_mib()
    if mem_mib is not None:
        parts.append(f"可用内存{mem_mib}兆")
    return "，".join(parts) + "。"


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

        self._follow_cache = _MtimeJsonCache(self.work_dir / "visual_follow_status.json", {})
        self._vla_cache = _MtimeJsonCache(self.work_dir / "vla_status.json", {})
        self._demo_cache = _MtimeJsonCache(self.work_dir / "demo_status.json", {})
        self._arm_cache = _MtimeJsonCache(self.work_dir / "arm_status.json", {})
        self._yolo_cache = _MtimeJsonCache(self.work_dir / "yolo_grasp_status.json", {})

        follow0 = self._follow_cache.read()
        self._prev_follow_active = bool(follow0.get("active", False))
        self._prev_follow_mode = str(follow0.get("mode") or "idle")
        self._prev_follow_found = bool(follow0.get("target_found", True))

        vla0 = self._vla_cache.read()
        self._prev_vla_ts = float(vla0.get("timestamp", 0.0))

        demo0 = self._demo_cache.read()
        self._prev_demo_key = (demo0.get("status"), demo0.get("episode_id"))

        arm0 = self._arm_cache.read()
        self._prev_arm_ts = float(arm0.get("timestamp", 0.0))

        yolo0 = self._yolo_cache.read()
        self._prev_yolo_ts = float(yolo0.get("timestamp", 0.0))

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
        follow = self._follow_cache.read()
        if isinstance(follow, dict) and follow:
            active = bool(follow.get("active", False))
            mode = str(follow.get("mode") or "idle")
            found = bool(follow.get("target_found", self._prev_follow_found))
            if not self._prev_follow_active and active:
                if mode == "person":
                    out.append(("follow_started", self._speak_event("follow_started")))
                elif mode == "laser":
                    out.append(("laser_started", "激光指引已启动。"))
            elif self._prev_follow_active and not active:
                if follow.get("error") or not self._prev_follow_found:
                    out.append(("follow_target_lost_stopped", self._speak_event("follow_target_lost_stopped")))
            self._prev_follow_active = active
            self._prev_follow_mode = mode
            self._prev_follow_found = found

        # 2. Resident VLA grasp events
        vla = self._vla_cache.read()
        if isinstance(vla, dict) and vla:
            ts = float(vla.get("timestamp", 0.0))
            ev = vla.get("event")
            if ts > self._prev_vla_ts:
                self._prev_vla_ts = ts
                if isinstance(ev, str) and ev in PHRASES:
                    out.append((ev, self._speak_event(ev)))

        # 3. Demo recording saved / discarded
        demo = self._demo_cache.read()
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

        # 4. Arm / voice executor status transitions
        arm = self._arm_cache.read()
        if isinstance(arm, dict) and arm:
            ts = float(arm.get("timestamp", 0.0))
            if ts > self._prev_arm_ts:
                self._prev_arm_ts = ts
                ev = str(arm.get("event") or "arm_event")
                speech = str(arm.get("speech") or "").strip()
                if speech:
                    out.append((ev, speech))
                elif ev in PHRASES:
                    out.append((ev, self._speak_event(ev)))

        # 5. YOLO grasp status completion
        yolo = self._yolo_cache.read()
        if isinstance(yolo, dict) and yolo:
            ts = float(yolo.get("timestamp", 0.0))
            if ts > self._prev_yolo_ts:
                self._prev_yolo_ts = ts
                if yolo.get("finished") and not yolo.get("user_stopped"):
                    if yolo.get("state") == "DONE":
                        out.append(("grasp_confirmed_held", self._speak_event("grasp_confirmed_held")))
                    elif yolo.get("state") == "ABORT":
                        msg = str(yolo.get("message") or "").strip()
                        out.append(("yolo_grasp_aborted", msg or self._speak_event("grasp_failed_not_held_stopped")))

        return out
