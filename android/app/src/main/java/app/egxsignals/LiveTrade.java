package app.egxsignals;

import org.json.JSONArray;
import org.json.JSONObject;

import java.time.Instant;
import java.time.LocalDate;
import java.time.ZonedDateTime;
import java.util.Locale;

/** 2.81.0 / APK 2.3.0 متابعة لايف: one quiet notification that stays while the session runs, with what your open trades are doing right
 *  now and how far the closest one is from its stop and its target. Worked out on the phone, like DayResult: your trades never leave it.
 *  Pure: no Android classes. tests/test_live_trade.py runs it. */
final class LiveTrade {
    static final int EVERY = 15, FIRST = 10 * 60 + 17, AFTER = 20;      // the feed is 15 minutes late, so the last look is after the close

    private LiveTrade() {
    }

    /** {title, body, tip, bar, v} or null when there is nothing to follow now. d = signals.json, day = my_day, plans = my_trades. */
    static JSONObject of(JSONObject d, JSONObject day, JSONArray plans, long now) throws Exception {
        ZonedDateTime z = Instant.ofEpochMilli(now).atZone(DayResult.CAIRO);
        LocalDate today = z.toLocalDate();
        JSONObject cal = d.optJSONObject("calendar"), quotes = d.optJSONObject("quotes");
        int m = z.getHour() * 60 + z.getMinute();
        if (!DayResult.tradingDay(today, cal) || m < 10 * 60 || m > DayResult.closeMin(today, cal) + AFTER) return null;
        if (!"open".equals(d.optString("session")) || !today.toString().equals(DayResult.lastDay(quotes))) return null;
        JSONObject r = DayResult.of(day, quotes, d.optJSONObject("corp_actions"), d.optJSONObject("dividends"), today.toString());
        if (r == null || r.optInt("priced") == 0 || r.optInt("open") == 0) return null;
        double v = r.optDouble("v", 0), pct = r.optDouble("pct", 0);
        String title = DayResult.flat(v) ? "➖ صفقاتك دلوقتي: زي ما هي من امبارح"
                : (v > 0 ? "📈 النهارده لحد دلوقتي: كسبان " : "📉 النهارده لحد دلوقتي: خسران ") + DayResult.egp(v)
                + " (" + String.format(Locale.US, "%.1f%%", Math.abs(pct)) + ")";
        StringBuilder b = new StringBuilder();
        JSONArray rows = r.optJSONArray("rows");
        double near = Double.MAX_VALUE;
        JSONArray three = new JSONArray().put(new JSONArray().put("النهارده").put(String.format(Locale.US, "%+.1f%%", pct)));   // Android 17: up to three numbers, labels of 10 letters at most, and little room for each: the money is in the title
        String toT = null, toS = null;
        int bar = -1, lines = 0;
        String who = "";
        for (int i = 0; rows != null && i < rows.length(); i++) {
            JSONObject x = rows.optJSONObject(i);
            String sym = x.optString("sym"), st = x.optString("st");
            JSONObject q = quotes.optJSONObject(sym + ".CA");
            double px = q == null ? 0 : q.optDouble("price", 0);
            if ("sold".equals(st) || "none".equals(st) || !(px > 0)) continue;
            String line = "\u200F" + iso(sym + " " + Notifier.fmt(px)) + " (" + iso(String.format(Locale.US, "%+.1f%%", x.optDouble("pct", 0))) + ")";
            JSONObject p = plan(plans, sym);
            if (p != null) {
                double cf = Notifier.corpFactor(d.optJSONObject("corp_actions"), sym, p.optString("date", ""), p.optJSONArray("adj"));
                double stop = p.optDouble("stop", 0) * cf, tgt = p.optDouble("target", 0) * cf;
                if (stop > 0 && tgt > stop) {
                    line += px >= tgt ? " • 🎯 وصل الهدف" : px <= stop ? " • 🛑 ضرب الوقف"
                            : " • للهدف " + iso(String.format(Locale.US, "%.1f%%", (tgt / px - 1) * 100)) + " • للوقف " + iso(String.format(Locale.US, "%.1f%%", (1 - stop / px) * 100));
                    double gap = Math.min(Math.abs(tgt / px - 1), Math.abs(1 - stop / px));
                    if (gap < near) {
                        near = gap;
                        who = sym;
                        toT = String.format(Locale.US, "%.1f%%", (tgt / px - 1) * 100);
                        toS = String.format(Locale.US, "%.1f%%", (1 - stop / px) * 100);
                        bar = (int) Math.max(0, Math.min(100, Math.round((px - stop) / (tgt - stop) * 100)));
                    }
                }
            }
            if (lines++ < 5) b.append(line).append('\n');
        }
        if (lines > 5) b.append("و").append(lines - 5).append(" كمان جوه التطبيق\n");
        if (toT != null) three.put(new JSONArray().put("للهدف").put(toT)).put(new JSONArray().put("للوقف").put(toS));
        if (bar >= 0) b.append("الشريط: ").append(who).append(" من الوقف للهدف\n");
        b.append("الأسعار متأخرة ربع ساعة. آخر تحديث ").append(String.format(Locale.US, "%02d:%02d", z.getHour(), z.getMinute())).append(" بتوقيت مصر");
        return new JSONObject().put("title", title).put("body", b.toString()).put("tip", String.format(Locale.US, "%+.1f%%", pct)).put("bar", bar).put("v", v).put("m", three);
    }

    static String iso(String s) {      // a number keeps its own direction inside an Arabic line
        return "\u2066" + s + "\u2069";
    }

    private static JSONObject plan(JSONArray plans, String sym) {
        for (int i = 0; plans != null && i < plans.length(); i++) {
            JSONObject p = plans.optJSONObject(i);
            if (p != null && sym.equals(p.optString("sym"))) return p;
        }
        return null;
    }

    /** The next look (epoch ms): every 15 minutes from 10:17 until just after the close, then 10:17 of the next session. */
    static long next(long now, JSONObject cal) {
        LocalDate d = Instant.ofEpochMilli(now).atZone(DayResult.CAIRO).toLocalDate();
        for (int i = 0; i < 20; i++, d = d.plusDays(1)) {
            if (!DayResult.tradingDay(d, cal)) continue;
            for (int m = FIRST, end = DayResult.closeMin(d, cal) + AFTER; m <= end + EVERY; m += EVERY) {   // one look past the end takes it down
                long t = DayResult.at(d, m);
                if (t > now + 30_000L) return t;
            }
        }
        return 0;
    }
}
