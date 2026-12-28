package app.egxsignals;

import org.json.JSONArray;
import org.json.JSONObject;

import java.time.ZonedDateTime;
import java.util.Locale;

/** 2.82.0 / APK 2.4.0: what a home-screen widget says, from the same file the page reads. Pure: no Android classes; tests/test_widget_282.py runs it.
 *  cfg = {"k":"me|mf|mkt|stk","s":"COMI"}, d = signals.json, mf = myfield.json `today`, book = my_day. */
final class WidgetText {
    private WidgetText() {
    }

    /** {t: title, b: big line, s: small line, u: when, c: -1 / 0 / 1} */
    static JSONObject of(JSONObject cfg, JSONObject d, JSONObject mf, JSONObject book) throws Exception {
        String k = cfg == null ? "mkt" : cfg.optString("k", "mkt");
        JSONObject q = d == null ? null : d.optJSONObject("quotes");
        JSONObject o = new JSONObject().put("c", 0).put("u", when(d));
        if (d == null) return o.put("t", "إشارات البورصة").put("b", "—").put("s", "افتح التطبيق مرة عشان يجيب الأرقام");
        if ("me".equals(k)) {
            String day = DayResult.lastDay(q);
            JSONObject r = DayResult.of(book, q, d.optJSONObject("corp_actions"), d.optJSONObject("dividends"), day);
            o.put("t", "💼 صفقاتي");
            if (r == null || r.optInt("priced") == 0) return o.put("b", "مفيش مفتوح").put("s", "سجّل صفقتك وهتظهر هنا");
            double v = r.optDouble("v", 0);
            return o.put("b", (v < 0 ? "−" : "+") + DayResult.egp(v)).put("c", DayResult.flat(v) ? 0 : v > 0 ? 1 : -1)
                    .put("s", pct(r.optDouble("pct", 0), 1) + " في جلسة " + Integer.parseInt(day.substring(8, 10)) + "/" + Integer.parseInt(day.substring(5, 7)));
        }
        if ("mf".equals(k)) {
            JSONObject m = mf == null ? null : mf.optJSONObject("main");
            o.put("t", "⭐ فيلدي الليلة");
            if (m == null) return o.put("b", "—").put("s", "لسه ما اختارش");
            JSONObject th = m.optJSONObject("think");
            String rk = th == null ? "" : th.optString("risk", "");
            String s = Notifier.fmt(m.optDouble("px", 0)) + ("high".equals(rk) ? " • خطر عالي" : "mid".equals(rk) ? " • خطر متوسط" : "low".equals(rk) ? " • خطر قليل" : "");
            JSONArray con = m.optJSONArray("con");
            boolean down = false;
            for (int i = 0; con != null && i < con.length(); i++) down |= con.optString(i).contains("السوق كله تحت");
            return o.put("b", m.optString("s").replace(".CA", "")).put("s", s + (down ? " • للمتابعة بس" : "")).put("u", mf.optString("date", ""));
        }
        if ("stk".equals(k)) {
            String sym = cfg.optString("s", "").replace(".CA", "");
            JSONObject x = q == null ? null : q.optJSONObject(sym + ".CA");
            o.put("t", "📈 " + sym);
            double px = x == null ? 0 : x.optDouble("price", 0), pr = x == null ? 0 : x.optDouble("prev_close", 0);
            if (!(px > 0)) return o.put("b", "—").put("s", "مفيش سعر ليه دلوقتي");
            double ch = pr > 0 ? (px / pr - 1) * 100 : 0;
            return o.put("b", Notifier.fmt(px)).put("s", pct(ch, 2) + " عن إقفال امبارح").put("c", Math.abs(ch) < 0.005 ? 0 : ch > 0 ? 1 : -1);
        }
        JSONObject m = d.optJSONObject("market");
        double ch = m == null ? 0 : m.optDouble("index_change_pct", 0);
        o.put("t", "📊 السوق");
        if (m == null) return o.put("b", "—").put("s", "");
        return o.put("b", pct(ch, 2)).put("c", Math.abs(ch) < 0.005 ? 0 : ch > 0 ? 1 : -1).put("s", m.optInt("advancers") + " طالع و" + m.optInt("decliners") + " نازل");
    }

    /** A number keeps its own direction inside an Arabic line, so its sign and its % stay on their sides. */
    static String iso(String s) {
        return "\u2066" + s + "\u2069";
    }

    static String pct(double v, int k) {
        return iso(String.format(Locale.US, "%s%." + k + "f%%", v < 0 ? "−" : "+", Math.abs(v)));
    }

    private static String when(JSONObject d) {
        try {
            ZonedDateTime z = java.time.OffsetDateTime.parse(d.optString("generated_at").replace("Z", "+00:00")).atZoneSameInstant(DayResult.CAIRO);
            return String.format(Locale.US, "%d/%d %02d:%02d", z.getDayOfMonth(), z.getMonthValue(), z.getHour(), z.getMinute());
        } catch (Exception e) {
            return "";
        }
    }
}
