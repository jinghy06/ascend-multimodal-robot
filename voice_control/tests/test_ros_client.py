"""ROS LLM 客户端超时状态清理，不需要安装 ROS。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_control.nodes.parser_node import RosLlmClient


class FakePublisher:
    def publish(self, _payload):
        pass


def test_timeout_forgets_request_and_ignores_late_result():
    node = SimpleNamespace(pub_llm_request=FakePublisher())
    client = RosLlmClient(node, timeout_sec=0.001)
    result = client.parse("test")
    assert not result["ok"]
    assert "timeout" in result["error"]
    assert not client._pending and not client._results

    request = {"request_id": "expired", "ok": True, "task_id": "pause", "params": {}}
    client.on_result(SimpleNamespace(data=json.dumps(request)))
    assert not client._pending and not client._results
