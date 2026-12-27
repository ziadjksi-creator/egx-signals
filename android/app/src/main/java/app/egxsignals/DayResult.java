package app.egxsignals;

import org.json.JSONArray;
import org.json.JSONObject;

import java.time.LocalDate;
import java.time.LocalTime;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** 2.72.0 / APK 2.2.0 نتيجة اليوم: what the trades you hold made or lost in the session that just ended.
 *  Worked out on the phone: your trades never leave it. The page shows the same numbers (dayResult() in index.html);
 *  tests/test_day_result.py runs both on the same cases. Pure: no Android classes. */
final class DayResult {
    static final double DIV_TAX = 0.05;
    static final ZoneId CAIRO = ZoneId.of("Africa/Cairo");
    /** Minutes after the close to look: the server has the final prices about 30 minutes after it (15-min delayed feed). */
    static final int[] SLOTS = {36, 45, 55, 70, 100};
    static final int LATE_H = 18;          // a phone that was off still hears it before the next session, not after

    private DayResult() {
    }

    static double cost(double v, JSONObject f) {
        if (!(v > 0) || f == null) return 0;
        return f.optDouble("fixed", 0) + v * f.optDouble("varPct", 0) / 100
                + Math.min(Math.max(v * f.optDouble("fraPct", 0) / 100, f.optDouble("fraMin", 0)), f.optDouble("fraMax", 0));
    }

    /** The last session the quotes are about: the latest day any of them carries. */
    static String lastDay(JSONObject quotes) {
        String d = "";
        JSONArray k = quotes == null ? null : quotes.names();
        for (int i = 0; k != null && i < k.length(); i++) {
            JSONObject q = quotes.optJSONObject(k.optString(i));
            String x = q == null ? "" : q.optString("day", "");
            if (x.compareTo(d) > 0) d = x;
        }
        return d;
    }

    /** book = {"fee":{...},"t":[{sym,q,buy,start,sell,sold,adj}]}. Null when nothing was held in that session. */
    static JSONObject of(JSONObject book, JSONObject quotes, JSONObject corp, JSONObject divs, String day) throws Exception {
        JSONArray t = book == null ? null : book.optJSONArray("t");
        if (t == null || quotes == null || day == null || day.isEmpty()) return null;
        JSONObject fee = book.optJSONObject("fee");
        double v = 0, base = 0, tot = 0;
        int open = 0, priced = 0;
        List<JSONObject> rows = new ArrayList<>();
        for (int i = 0; i < t.length(); i++) {
            JSONObject x = t.optJSONObject(i);
            if (x == null) continue;
            String sym = x.optString("sym"), start = x.optString("start", ""), sold = x.optString("sold", "");
            double q = x.optDouble("q", 0), buy = x.optDouble("buy", 0), sell = x.optDouble("sell", 0);
            boolean out = sell > 0;
            if (!(q > 0) || !(buy > 0) || start.compareTo(day) > 0 || (out && !day.equals(sold))) continue;
            if (!out) {      // a split or bonus issue the page has not applied yet
                double f = Notifier.corpFactor(corp, sym, start, x.optJSONArray("adj"));
                if (f != 1.0) {
                    q = Math.round(q / f);
                    buy = buy * f;
                }
            }
            JSONObject r = new JSONObject().put("sym", sym), qt = quotes.optJSONObject(sym + ".CA");
            rows.add(r);
            // bought in this session: counted from your price. A price the stock never had that day means an old holding you
            // only wrote down today: it is counted from yesterday's close, like any other
            double low = qt == null ? 0 : qt.optDouble("low", 0), high = qt == null ? 0 : qt.optDouble("high", 0);
            boolean fresh = start.equals(day) && !(low > 0 && high > 0 && (buy < low * 0.995 || buy > high * 1.005));
            double last = qt == null ? 0 : qt.optDouble("price", 0), px = out ? sell : last, prev = qt == null ? 0 : qt.optDouble("prev_close", 0);
            boolean traded = qt != null && day.equals(qt.optString("day", ""));
            if (!traded && !out) prev = last;                       // no trade in it today: worth what it was worth yesterday
            double from = fresh ? buy : prev;
            if (!(px > 0) || !(from > 0)) {
                r.put("st", "none");
                continue;
            }
            double dv = 0, da = 0;
            JSONArray D = divs == null ? null : divs.optJSONArray(sym + ".CA");
            for (int k = 0; D != null && k < D.length(); k++) {
                JSONArray a = D.optJSONArray(k);
                if (a == null) continue;
                String when = a.optString(0, "");
                double cash = a.optDouble(1, 0) * q * (1 - DIV_TAX);
                if (when.compareTo(start) <= 0 || when.compareTo(day) > 0) continue;
                da += cash;
                if (when.equals(day)) dv += cash;                   // the price fell by it this morning: it is in your cash
            }
            double g = q * (px - from) + dv - (fresh ? cost(q * buy, fee) : 0) - (out ? cost(q * sell, fee) : 0);
            v += g;
            base += q * from;
            priced++;
            if (!out) {
                open++;
                tot += q * (px - buy) - cost(q * buy, fee) - cost(q * px, fee) + da;
            }
            r.put("st", out ? "sold" : fresh ? "new" : traded ? "held" : "quiet").put("v", g).put("pct", g / (q * from) * 100);
        }
        if (rows.isEmpty()) return null;
        java.util.Collections.sort(rows, (a, b) -> Double.compare(Math.abs(b.optDouble("v", 0)), Math.abs(a.optDouble("v", 0))));
        JSONArray R = new JSONArray();
        for (JSONObject r : rows) R.put(r);
        return new JSONObject().put("v", v).put("pct", base > 0 ? v / base * 100 : 0).put("tot", tot).put("open", open)
                .put("priced", priced).put("rows", R);
    }

    static String egp(double v) {
        double a = Math.abs(v);
        return String.format(Locale.US, a >= 100 ? "%,.0f" : a >= 10 ? "%.1f" : "%.2f", a) + " ج";
    }

    static boolean flat(double v) {
        return Math.abs(v) < 0.005;
    }

    private static String amount(double v, double pct) {
        return egp(v) + " (" + String.format(Locale.US, Math.abs(pct) < 0.1 ? "%.2f%%" : "%.1f%%", Math.abs(pct)) + ")";
    }

    /** {title, body} */
    static String[] text(JSONObject r, String day, String today) {
        String when = day.equals(today) ? "النهارده" : "جلسة " + Integer.parseInt(day.substring(8, 10)) + "/" + Integer.parseInt(day.substring(5, 7));
        double v = r.optDouble("v", 0);
        String title = r.optInt("priced") == 0 ? "نتيجة " + when + ": لسه مفيش أسعار لأسهمك"
                : flat(v) ? "➖ " + when + ": لا مكسب ولا خسارة"
                : (v > 0 ? "📈 " + when + " كسبت " : "📉 " + when + " خسرت ") + amount(v, r.optDouble("pct", 0));
        StringBuilder b = new StringBuilder();
        JSONArray R = r.optJSONArray("rows");
        int n = R == null ? 0 : R.length();
        for (int i = 0; i < n && i < 6; i++) {
            JSONObject x = R.optJSONObject(i);
            String st = x.optString("st");
            double g = x.optDouble("v", 0);
            b.append(x.optString("sym")).append(": ");
            if ("none".equals(st)) b.append("مفيش سعر ليه دلوقتي");
            else if ("quiet".equals(st)) b.append("ما اتداولش");
            else b.append(flat(g) ? "زي ما هو" : (g > 0 ? "كسب " : "خسر ") + amount(g, x.optDouble("pct", 0)))
                        .append("sold".equals(st) ? "، بعته" : "new".equals(st) ? "، لسه شاريه" : "");
            b.append('\n');
        }
        if (n > 6) b.append("و").append(n - 6).append(" كمان جوه التطبيق\n");
        if (r.optInt("open") > 0) {
            double t = r.optDouble("tot", 0);
            b.append(flat(t) ? "من ساعة ما اشتريت: متعادل بعد العمولة" : "من ساعة ما اشتريت: " + (t > 0 ? "كسبان " : "خسران ") + egp(t) + " بعد العمولة");
        }
        return new String[]{title, b.toString().trim()};
    }

    static boolean tradingDay(LocalDate d, JSONObject cal) {
        int w = d.getDayOfWeek().getValue();                        // Mon=1 .. Sun=7; EGX trades Sun-Thu
        if (w == 5 || w == 6) return false;
        JSONObject h = cal == null ? null : cal.optJSONObject("holidays");
        return h == null || !h.has(d.toString());
    }

    /** Minutes after midnight: 14:30, or 13:30 in Ramadan (the server's calendar). */
    static int closeMin(LocalDate d, JSONObject cal) {
        JSONArray R = cal == null ? null : cal.optJSONArray("ramadan");
        String s = d.toString();
        for (int i = 0; R != null && i < R.length(); i++) {
            JSONArray a = R.optJSONArray(i);
            if (a != null && s.compareTo(a.optString(0, "9")) >= 0 && s.compareTo(a.optString(1, "")) <= 0) return 13 * 60 + 30;
        }
        return 14 * 60 + 30;
    }

    static long at(LocalDate d, int minutes) {
        return ZonedDateTime.of(d, LocalTime.of(minutes / 60, minutes % 60), CAIRO).toInstant().toEpochMilli();
    }

    /** May the result of session `day` be told now? After the server closed it, and before the next one is near. */
    static boolean due(String session, String day, long now, JSONObject cal) {
        if (!"closed".equals(session) || day == null || day.length() != 10) return false;
        long close = at(LocalDate.parse(day), closeMin(LocalDate.parse(day), cal));
        return now >= close && now - close <= LATE_H * 3600_000L;
    }

    /** The whole decision: {session day, title, body}, or null when there is nothing to tell now.
     *  d = signals.json, book = what the page saved, told = the last session already told. */
    static String[] message(JSONObject d, JSONObject book, String told, long now) throws Exception {
        JSONObject quotes = d.optJSONObject("quotes");
        String day = lastDay(quotes);
        if (day.equals(told) || !due(d.optString("session"), day, now, d.optJSONObject("calendar"))) return null;
        JSONObject r = of(book, quotes, d.optJSONObject("corp_actions"), d.optJSONObject("dividends"), day);
        if (r == null || r.optInt("priced") == 0) return null;      // nothing held, or no price yet: look again at the next check
        String[] t = text(r, day, java.time.Instant.ofEpochMilli(now).atZone(CAIRO).toLocalDate().toString());
        return new String[]{day, t[0], t[1]};
    }

    /** When to look next (epoch ms). `told` = the last session already told. */
    static long next(long now, JSONObject cal, String told) {
        LocalDate d = java.time.Instant.ofEpochMilli(now).atZone(CAIRO).toLocalDate();
        for (int i = 0; i < 20; i++, d = d.plusDays(1)) {
            if (!tradingDay(d, cal) || d.toString().equals(told)) continue;
            for (int m : SLOTS) {
                long t = at(d, closeMin(d, cal) + m);
                if (t > now + 30_000L) return t;
            }
        }
        return 0;
    }
}
