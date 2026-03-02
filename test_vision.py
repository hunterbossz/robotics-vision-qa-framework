import pytest


# ==========================================
# 模拟大模型业务代码保持不变
# ==========================================
def llm_intent_parser(voice_command):
    if "红色的" in voice_command and "马克杯" in voice_command:
        return {
            "action": "grasp",
            "target": "mug",
            "attributes": {"color": "red", "condition": "broken"}
        }
    else:
        return {"error": "unrecognized command"}


# ==========================================
# QA 主场：高维度的“数据驱动测试”
# ==========================================
# 把你的四五个用例全部写进这个列表里：(输入的语音指令, 预期应该输出的完整 JSON)
@pytest.mark.parametrize("command, expected_payload", [
    # 用例 1：完全标准的指令 (正向用例)
    ("请把桌子上那个红色的、带有缺口的马克杯递给我", {
        "action": "grasp", "target": "mug", "attributes": {"color": "red", "condition": "broken"}
    }),

    # 用例 2：换一种语序的指令 (正向泛化用例)
    ("帮我拿一下红色的破马克杯", {
        "action": "grasp", "target": "mug", "attributes": {"color": "blue", "condition": "broken"}
    }),

    # 用例 3：完全无关的指令 (反向异常用例)
    ("给我拿个蓝色的水壶", {
        "error": "unrecognized command"
    }),

    # 用例 4：模糊的废话指令 (反向异常边界)
    ("随便给我拿点什么吧", {
        "error": "unrecognized command"
    })
])
def test_llm_payload_batch(command, expected_payload):
    """
    测试用例：批量验证大语言模型对各种语音指令的解析鲁棒性
    """
    # 1. 传入当前循环的 command，获取实际大模型的解析结果
    actual_payload = llm_intent_parser(command)

    # 2. 终极断言：直接比对两个 JSON 字典是否完全一致！
    assert actual_payload == expected_payload, f"🚨 解析失败！指令【{command}】的输出不符合预期。"

# ==========================================
# 下一阶段新需求准备
# ==========================================
def test_yolov11_detection():
    print("🚨 正在开发中：准备接入 YOLOv11 盘点检测与条码识别相关的自动化测试！")