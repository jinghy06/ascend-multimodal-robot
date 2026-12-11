"""将 /voice/reply 的完整回复合成为中文语音。"""

from __future__ import annotations

import json


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    from ..tts_engine import TTSConfig, TTSEngine

    rclpy.init(args=args)

    class TtsNode(Node):
        def __init__(self):
            super().__init__("tts_node")
            config_path = self.declare_parameter("tts_yaml", "").value
            self.engine = TTSEngine(
                TTSConfig.from_yaml(config_path) if config_path else TTSConfig.from_yaml()
            )
            self._chunks = {}
            self.create_subscription(String, "/voice/reply", self.on_reply, 10)
            self.get_logger().info("TTS 节点已启动，模型将在首条回复时加载")

        def on_reply(self, msg):
            try:
                data = json.loads(msg.data)
            except json.JSONDecodeError:
                self.get_logger().warning("忽略非 JSON 回复")
                return
            request_id = str(data.get("request_id") or "")
            chunk = str(data.get("chunk") or "")
            if chunk:
                self._chunks.setdefault(request_id, []).append(chunk)
            if not data.get("done"):
                return
            text = "".join(self._chunks.pop(request_id, [])).strip()
            if not text:
                return
            try:
                path = self.engine.speak(text)
                self.get_logger().info(f"语音已生成: {path}")
            except Exception as exc:
                self.get_logger().error(f"TTS 生成失败: {exc}")

    node = TtsNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
