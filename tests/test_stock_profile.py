"""正股行情解析回归：代码必须保持 6 位，市值单位换算与字段映射正确。"""
from cbquant.data.providers import stock_profile
from cbquant.data.providers.stock_profile import StockProfileProvider


class FakeResp:
    def __init__(self, text="", payload=None):
        self.text = text
        self._payload = payload or {}
        self.encoding = None

    def json(self):
        return self._payload


def _tencent_line(code: str, name: str) -> str:
    arr = [""] * 47
    arr[1] = name
    arr[2] = code
    arr[3] = "47.34"
    arr[39] = "206.51"
    arr[44] = "141.3"
    arr[45] = "142.02"
    arr[46] = "6.28"
    return f'v_sh{code}="{"~".join(arr)}";'


def test_tencent_quotes_keep_six_digit_code(monkeypatch):
    lines = _tencent_line("605488", "福莱新材") + _tencent_line("000422", "湖北宜化")

    def fake_get(url, **kwargs):
        return FakeResp(text=lines)

    monkeypatch.setattr(stock_profile.requests, "get", fake_get)
    provider = StockProfileProvider()
    out = provider._tencent_quotes(["605488", "000422"], pause=0)

    assert set(out) == {"605488", "000422"}  # 回归：旧实现会截成 5488/0422
    assert out["605488"]["price"] == 47.34
    assert out["605488"]["total_mv"] == 142.02
    assert out["000422"]["float_mv"] == 141.3


def test_em_quotes_convert_yuan_to_yi(monkeypatch):
    payload = {
        "data": {
            "diff": [
                {
                    "f12": "605488", "f14": "福莱新材", "f2": 47.34,
                    "f9": 189.9, "f23": 6.28,
                    "f20": 14_202_000_000, "f21": 14_130_000_000,
                }
            ]
        }
    }

    def fake_get(url, **kwargs):
        return FakeResp(payload=payload)

    monkeypatch.setattr(stock_profile.requests, "get", fake_get)
    out = StockProfileProvider()._em_quotes(["605488"])

    assert out["605488"]["total_mv"] == 142.02
    assert out["605488"]["float_mv"] == 141.3
    assert out["605488"]["pe_ttm"] == 189.9
    assert out["605488"]["pb"] == 6.28


def test_batch_quotes_em_first_tencent_fallback(monkeypatch):
    em_payload = {"data": {"diff": [
        {"f12": "605488", "f14": "福莱新材", "f2": 47.34, "f9": 189.9,
         "f23": 6.28, "f20": 1.42e10, "f21": 1.413e10}
    ]}}

    def fake_get(url, **kwargs):
        if "push2.eastmoney.com" in url:
            return FakeResp(payload=em_payload)
        return FakeResp(text=_tencent_line("000422", "湖北宜化"))

    monkeypatch.setattr(stock_profile.requests, "get", fake_get)
    out = StockProfileProvider()._batch_quotes(
        ["605488", "000422"], chunk_size=2, pause=0
    )

    assert set(out) == {"605488", "000422"}
    assert out["605488"]["price"] == 47.34
    assert out["000422"]["price"] == 47.34  # 腾讯假数据
