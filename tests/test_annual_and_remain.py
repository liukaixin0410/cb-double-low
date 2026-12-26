"""年度财务（ROE/净利润）与转债剩余规模抓取的解析与兜底回归。"""
import requests

from cbquant.data.providers import stock_profile
from cbquant.data.providers.stock_profile import StockProfileProvider
from cbquant.data.providers.eastmoney import EastmoneyProvider, PUSH2_URL


class FakeResp:
    def __init__(self, payload=None):
        self._payload = payload or {}

    def json(self):
        return self._payload


def _annual_rows(years):
    return [
        {"REPORT_DATE": f"{y}-12-31 00:00:00", "ROEJQ": float(y - 2016 + 1)}
        for y in years
    ]


def test_annual_financials_chunks_dates_and_keeps_strict_fields(monkeypatch):
    income_dates = []

    def fake_get(url, **kwargs):
        params = kwargs.get("params") or {}
        if url == stock_profile.EM_FIN_URL:
            # 接口按报告期倒序返回
            return FakeResp({"result": {"data": _annual_rows(range(2025, 2015, -1))}})
        if url == stock_profile.EM_INCOME_URL:
            dates = params["dates"].split(",")
            income_dates.append(dates)
            rows = [
                {"REPORT_DATE": f"{d[:4]}-12-31 00:00:00",
                 "NETPROFIT": float(int(d[:4]) - 2000) * 1e8}
                for d in dates
            ]
            return FakeResp({"data": rows})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(stock_profile.requests, "get", fake_get)
    out = StockProfileProvider().annual_financials("600745", 10)

    assert [x["year"] for x in out] == list(range(2016, 2026))  # 升序
    # 利润表接口单次最多约 5 期，10 年必须分两批
    assert sorted(d for batch in income_dates for d in batch) == [
        f"{y}-12-31" for y in range(2016, 2026)
    ]
    assert all(len(batch) <= 5 for batch in income_dates)
    assert out[0]["roe"] == 1.0
    assert out[-1]["roe"] == 10.0
    # NETPROFIT 元 -> 亿元
    assert out[0]["net_profit_yi"] == 16.0
    assert out[-1]["net_profit_yi"] == 25.0


def test_annual_financials_missing_profit_is_none_not_zero(monkeypatch):
    def fake_get(url, **kwargs):
        if url == stock_profile.EM_FIN_URL:
            return FakeResp({"result": {"data": _annual_rows([2024, 2023])}})
        # 利润表接口整体失败：保留 ROE，净利润如实留空
        raise requests.ConnectionError("boom")

    monkeypatch.setattr(stock_profile.requests, "get", fake_get)
    out = StockProfileProvider().annual_financials("000422", 10)

    assert [x["year"] for x in out] == [2023, 2024]
    assert out[0]["roe"] == 8.0
    assert all(x["net_profit_yi"] is None for x in out)


def test_remaining_sizes_clist_main_path(monkeypatch):
    def fake_get(url, **kwargs):
        if url.endswith("/clist/get"):
            return FakeResp({"data": {"total": 2, "diff": [
                {"f12": "110081", "f2": 100.0, "f20": 7_150_000_000},
                {"f12": "113042", "f2": 110.0, "f20": 7_371_100_000},
            ]}})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    out = EastmoneyProvider().fetch_remaining_sizes(["110081", "113042"])

    assert out["110081"] == 71.5
    assert out["113042"] == 67.01  # 73.711 亿 / 1.10 元


def test_remaining_sizes_clist_paginates_at_100(monkeypatch):
    pages = {"n": 0}

    def fake_get(url, **kwargs):
        params = kwargs.get("params") or {}
        if url.endswith("/clist/get"):
            page = params["pn"]
            if page == 1:
                diff = [{"f12": f"{i:06d}", "f2": 100.0, "f20": 1e10}
                        for i in range(100)]
            else:
                diff = [{"f12": f"{i:06d}", "f2": 100.0, "f20": 1e10}
                        for i in range(100, 150)]
            pages["n"] = max(pages["n"], page)
            return FakeResp({"data": {"total": 150, "diff": diff}})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    codes = [f"{i:06d}" for i in range(150)]
    out = EastmoneyProvider().fetch_remaining_sizes(codes)

    assert pages["n"] == 2  # 服务端单页 100 条，必须翻页
    assert len(out) == 150


def test_remaining_sizes_ulist_f84_fallback(monkeypatch):
    seen_secids = []

    def fake_get(url, **kwargs):
        params = kwargs.get("params") or {}
        if url.endswith("/clist/get"):
            return FakeResp({"data": {"total": 0, "diff": []}})
        if url == PUSH2_URL:
            seen_secids.append(params["secids"])
            return FakeResp({"data": {"diff": [
                {"f12": "127087", "f2": 105.2, "f84": 50_000_000},
            ]}})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    out = EastmoneyProvider().fetch_remaining_sizes(["127087"])

    # 深市转债前缀 0.；f84 单位张，/1e6 得亿元
    assert seen_secids == ["0.127087"]
    assert out["127087"] == 50.0


def test_remaining_sizes_stock_get_fallback_when_ulist_down(monkeypatch):
    seen = []

    def fake_get(url, **kwargs):
        params = kwargs.get("params") or {}
        if url.endswith("/clist/get"):
            return FakeResp({"data": {"total": 0, "diff": []}})
        if url.endswith("/ulist.np/get"):
            raise requests.ConnectionError("reset")
        if url.endswith("/stock/get"):
            seen.append(params["secid"])
            if params["secid"] == "1.113698":
                return FakeResp({"data": {"f57": "113698", "f84": 3_083_310}})
            # 退市券 f84 为 "-" 字符串
            return FakeResp({"data": {"f57": "404002", "f84": "-"}})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    out = EastmoneyProvider().fetch_remaining_sizes(
        ["113698", "404002"], retries=1
    )

    assert "1.113698" in seen and "0.404002" in seen
    assert out["113698"] == 3.08
    assert "404002" not in out  # 退市券不产生错误规模
