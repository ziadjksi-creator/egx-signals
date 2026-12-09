"""Daily history from TradingView's public chart feed (no login), for EGX stocks Yahoo doesn't carry.

Yahoo has no data for ~30 listed EGX stocks (QNB Egypt, Valu, TAQA Arabia, ...). TradingView's charts do, over
its websocket protocol: messages are framed as ~m~<len>~m~<json>, heartbeats (~h~N) must be echoed back.
Used only as a fallback; any failure returns None and the stock is skipped as before.
"""
import json
import random
import re
import string

import pandas as pd

WS = "wss://data.tradingview.com/socket.io/websocket"


def _frame(func, params):
    m = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return f"~m~{len(m)}~m~{m}"


def history(symbol, bars=2600, timeout=20):
    """symbol like 'QNBE.CA' -> DataFrame(open, high, low, close, volume) indexed by date, or None."""
    try:
        from websocket import create_connection  # pip install websocket-client
    except ImportError:
        return None
    tick = "EGX:" + symbol.replace(".CA", "")
    cs = "cs_" + "".join(random.choices(string.ascii_lowercase, k=12))
    ws = None
    try:
        ws = create_connection(WS, header={"Origin": "https://data.tradingview.com"}, timeout=timeout)
        for f, p in (("set_auth_token", ["unauthorized_user_token"]), ("chart_create_session", [cs, ""]),
                     ("resolve_symbol", [cs, "sym_1", '={"symbol":"%s","adjustment":"splits"}' % tick]),
                     ("create_series", [cs, "s1", "s1", "sym_1", "1D", bars])):
            ws.send(_frame(f, p))
        raw = ""
        for _ in range(200):
            msg = ws.recv()
            for hb in re.findall(r"~m~\d+~m~(~h~\d+)", msg):  # keep-alive
                ws.send(f"~m~{len(hb)}~m~{hb}")
            raw += msg
            if "series_completed" in msg or "symbol_error" in msg or "series_error" in msg:
                break
        rows = re.findall(r'"v":\[([^\]]+)\]', raw)
        data = []
        for r in rows:
            v = [float(x) for x in r.split(",")[:6]]
            if len(v) >= 5:
                data.append(v + [0.0] * (6 - len(v)))
        if len(data) < 60:
            return None
        df = pd.DataFrame(data, columns=["t", "open", "high", "low", "close", "volume"])
        df.index = pd.to_datetime(df.pop("t"), unit="s").dt.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df[df["close"] > 0]
    except Exception:  # noqa: BLE001 - fallback only
        return None
    finally:
        try:
            ws and ws.close()
        except Exception:  # noqa: BLE001
            pass
