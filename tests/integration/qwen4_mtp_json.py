"""Run the TP2 MTP probe and validate the JSON matched by every verification width."""
import json
import os
import subprocess
import sys

PROMPTS = (
    '将下面的库存清单转换为紧凑的JSON数组，每项只能有sku、name、qty、available四个字段。qty为整数，available表示库存是否大于零。保持原顺序，只输出JSON，不要代码块。A7 鼠标 18；C2 键盘 0；K9 耳机 36；Z5 摄像头 7；B3 音箱 0；F6 麦克风 12；T8 显示器 4；P4 支架 21。',
    '只输出合法的JSON对象，不要解释和代码块。把下面的订单按客户合并，格式为{"customers":[{"name":"客户名","orders":[{"id":"订单号","amount":金额}],"total":总金额}]}。客户和订单均按首次出现的顺序排列。林雪 R34 125；宋雨 X87 90；林雪 M42 75；周明 A19 36；宋雨 P72 62；周明 W58 84。',
    '只输出一个合法的JSON数组，不要解释和代码块。为一个网上书店设计六条不同的API端点，每条包含method、path、description、auth_required四个字段。method为GET或POST，path以/api/开头，description用简短中文，auth_required为布尔值。',
)
STOCK = [
    ("A7", "鼠标", 18), ("C2", "键盘", 0), ("K9", "耳机", 36), ("Z5", "摄像头", 7),
    ("B3", "音箱", 0), ("F6", "麦克风", 12), ("T8", "显示器", 4), ("P4", "支架", 21),
]
ORDERS = [
    ("林雪", [("R34", 125), ("M42", 75)]),
    ("宋雨", [("X87", 90), ("P72", 62)]),
    ("周明", [("A19", 36), ("W58", 84)]),
]


def unique_fields(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate JSON field")
    return obj


def validate(data):
    stock, orders, endpoints = [json.loads(record, object_pairs_hook=unique_fields)
                                for record in data.removesuffix(b"\0").split(b"\0")]
    expected = [dict(sku=k, name=name, qty=q, available=q > 0) for k, name, q in STOCK]
    if stock != expected or any(type(x["qty"]) is not int or type(x["available"]) is not bool
                                for x in stock):
        raise ValueError("inventory values or types differ")
    customers = [dict(name=name, orders=[dict(id=k, amount=a) for k, a in items],
                      total=sum(a for _, a in items)) for name, items in ORDERS]
    if orders != {"customers": customers}:
        raise ValueError("incorrect grouping, amounts or totals")
    if not isinstance(endpoints, list) or len(endpoints) != 6:
        raise ValueError("expected six endpoints")
    seen = set()
    for item in endpoints:
        if (not isinstance(item, dict) or set(item) != {"method", "path", "description", "auth_required"}
                or item["method"] not in ("GET", "POST") or not isinstance(item["path"], str)
                or not item["path"].startswith("/api/") or type(item["auth_required"]) is not bool
                or not isinstance(item["description"], str)
                or not any("\u4e00" <= c <= "\u9fff" for c in item["description"])):
            raise ValueError(f"invalid endpoint {item!r}")
        seen.add((item["method"], item["path"]))
    if len(seen) != 6:
        raise ValueError("duplicate endpoint")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: qwen4_mtp_json.py PROBE MODEL PLE")
    env = dict(os.environ, MINFER_MTP_OUTPUT="1")
    env.setdefault("MINFER_MTP_ROWS", "all")
    result = subprocess.run([*sys.argv[1:], "320", *PROMPTS], env=env, check=True,
                            stdout=subprocess.PIPE)
    validate(result.stdout)
    print("JSON inventory, grouped orders and API endpoints passed")
