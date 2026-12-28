package app.egxsignals;

import android.app.AlarmManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.media.AudioAttributes;
import android.media.RingtoneManager;
import android.net.Uri;
import android.os.Build;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.TreeSet;

/** Fetches signals.json, applies the same decision rule as the web page, and notifies once per stock per day. */
final class Notifier {
    static final String TAG = "EGX";
    static final String PREFS = "egx";
    static final String CHANNEL = "signals";
    static final String ALARM_CHANNEL = "trade_alarm_v1";
    static final int MAX_POSITIONS = 2;

    private Notifier() {
    }

    static void ensureChannel(Context c) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (nm == null) return;
        NotificationChannel ch = new NotificationChannel(CHANNEL, c.getString(R.string.channel_name),
                NotificationManager.IMPORTANCE_HIGH);
        ch.setDescription(c.getString(R.string.channel_desc));
        nm.createNotificationChannel(ch);
    }

    /** Alarm-style channel: alarm sound on the alarm stream, strong vibration, heads-up. */
    static void ensureAlarmChannel(Context c) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (nm == null) return;
        NotificationChannel ch = new NotificationChannel(ALARM_CHANNEL, c.getString(R.string.alarm_channel_name),
                NotificationManager.IMPORTANCE_HIGH);
        ch.setDescription(c.getString(R.string.alarm_channel_desc));
        Uri sound = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM);
        if (sound == null) sound = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION);
        ch.setSound(sound, new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build());
        ch.enableVibration(true);
        ch.setVibrationPattern(new long[]{0, 800, 400, 800, 400, 800});
        ch.setBypassDnd(true);
        nm.createNotificationChannel(ch);
    }

    static boolean alarmOn(Context c) {
        return "alarm".equals(mode(c));
    }

    // ---- 2.34.0 / APK 2.1.0: how notifications reach you, chosen in the page's settings ----
    static final String VIBE_CHANNEL = "vibe_only_v1", QUIET_CHANNEL = "quiet_v1";
    static final String[] MODES = {"alarm", "sound", "vibe", "off"};

    /** alarm | sound | vibe | off. Old installs only had the "loud" switch: on = alarm, off = sound. */
    static String mode(Context c) {
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        String m = sp.getString("nmode", null);
        if (m == null) return sp.getBoolean("loud", false) ? "alarm" : "sound";
        return java.util.Arrays.asList(MODES).contains(m) ? m : "sound";
    }

    /** Which family an alert belongs to, from its id: your trades, your price levels, the system's calls, messages. */
    static String kind(String id) {
        if (id == null) return "msg";
        if (id.startsWith("mine:")) return "mine";
        if (id.startsWith("day:")) return "day";
        if (id.startsWith("px:")) return "px";
        if (id.startsWith("exit:") || id.startsWith("strong:") || id.startsWith("decision:") || id.startsWith("pause:")) return "sys";
        if (id.startsWith("test:") || id.startsWith("selftest:") || id.startsWith("stale:") || id.startsWith("app:")) return "always";  // a new app version is always told
        return "msg";
    }

    static JSONObject prefs(Context c) {
        try {
            return new JSONObject(c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString("nprefs", "{}"));
        } catch (Exception e) {
            return new JSONObject();
        }
    }

    /** Minutes after midnight, Cairo time (the market's clock, same as the page). */
    static int cairoMinutes(long ms) {
        java.util.Calendar k = java.util.Calendar.getInstance(java.util.TimeZone.getTimeZone("Africa/Cairo"));
        k.setTimeInMillis(ms);
        return k.get(java.util.Calendar.HOUR_OF_DAY) * 60 + k.get(java.util.Calendar.MINUTE);
    }

    /** Quiet hours [from,to) in Cairo minutes; a window may cross midnight (22:00 to 07:00). from == to: none. */
    static boolean inQuiet(int from, int to, int now) {
        if (from == to || from < 0 || to < 0) return false;
        return from < to ? (now >= from && now < to) : (now >= from || now < to);
    }

    /** What to do with one alert: "skip", "quiet" (shows with no sound), or the mode's own channel. Pure, for tests. */
    static String route(String mode, JSONObject p, String kind, int nowCairo) {
        if ("always".equals(kind)) return "off".equals(mode) ? "sound" : mode;   // a test or a "data stopped" warning always shows
        if ("off".equals(mode)) return "skip";
        if (!p.optBoolean("k_" + kind, true)) return "skip";
        boolean quiet = inQuiet(p.optInt("q_from", -1), p.optInt("q_to", -1), nowCairo);
        if (quiet && !("mine".equals(kind) && p.optBoolean("q_mine", true))) return "quiet";
        if ("day".equals(kind) && "alarm".equals(mode)) return "sound";   // news, not an emergency: it never rings on and on
        return mode;
    }

    static void ensureVibeChannel(Context c) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (nm == null) return;
        NotificationChannel ch = new NotificationChannel(VIBE_CHANNEL, "اهتزاز بس", NotificationManager.IMPORTANCE_HIGH);
        ch.setDescription("إشعار من غير صوت، بيهتز بس");
        ch.setSound(null, null);
        ch.enableVibration(true);
        ch.setVibrationPattern(new long[]{0, 400, 250, 400});
        nm.createNotificationChannel(ch);
    }

    static void ensureQuietChannel(Context c) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (nm == null) return;
        NotificationChannel ch = new NotificationChannel(QUIET_CHANNEL, "وقت الهدوء", NotificationManager.IMPORTANCE_LOW);
        ch.setDescription("إشعارات وقت الهدوء: بتظهر في الشريط من غير صوت ولا اهتزاز");
        ch.setSound(null, null);
        ch.enableVibration(false);
        nm.createNotificationChannel(ch);
    }

    /** Ring once per id: keeps sounding (insistent) until the user opens or swipes it. */
    static synchronized void ringOnce(Context c, String id, String title, String body) {
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        // rung ids with the time they rang; ids older than 30 days are dropped so the list can't grow forever
        // (server alerts live 6-24 hours, so an id never comes back after that)
        JSONObject rung;
        try {
            rung = new JSONObject(sp.getString("rung_ids", "{}"));
        } catch (Exception e) {
            rung = new JSONObject();
        }
        Set<String> legacy = sp.getStringSet("seen", null);
        String key = "alert:" + id;
        if (rung.has(key) || (legacy != null && legacy.contains(key))) return;
        long now = System.currentTimeMillis();
        try {
            rung.put(key, now);
            java.util.Iterator<String> it = rung.keys();
            java.util.List<String> old = new java.util.ArrayList<>();
            while (it.hasNext()) {
                String k = it.next();
                if (now - rung.optLong(k, now) > 30L * 86_400_000L) old.add(k);
            }
            for (String k : old) rung.remove(k);
        } catch (Exception ignored) {
        }
        sp.edit().putString("rung_ids", rung.toString()).apply();
        String how = route(mode(c), prefs(c), kind(id), cairoMinutes(now));
        if ("skip".equals(how)) {
            Log.i(TAG, "alarm " + id + " skipped by settings");
            return;
        }
        boolean loud = "alarm".equals(how);
        String chId = loud ? ALARM_CHANNEL : "vibe".equals(how) ? VIBE_CHANNEL : "quiet".equals(how) ? QUIET_CHANNEL : CHANNEL;
        if (loud) ensureAlarmChannel(c);
        else if ("vibe".equals(how)) ensureVibeChannel(c);
        else if ("quiet".equals(how)) ensureQuietChannel(c);
        else ensureChannel(c);
        PendingIntent pi = PendingIntent.getActivity(c, 2, new Intent(c, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification n = new Notification.Builder(c, chId)
                .setSmallIcon(R.drawable.ic_stat)
                .setContentTitle(title)
                .setContentText(body)
                .setStyle(new Notification.BigTextStyle().bigText(body))
                .setCategory(id.startsWith("day:") ? Notification.CATEGORY_STATUS : Notification.CATEGORY_ALARM)
                .setContentIntent(pi)
                .setAutoCancel(true)
                .build();
        if (loud) n.flags |= Notification.FLAG_INSISTENT;
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (nm != null) nm.notify(key.hashCode(), n);
        Log.i(TAG, "alarm " + id + " how=" + how);
    }

    /** Ring due alerts now; (re)schedule future ones with AlarmManager (idempotent, survives app restarts).
     *  A scheduled alarm whose event disappeared (trade cancelled, holiday moved it) is cancelled. */
    static int processAlerts(Context c, JSONArray alerts) throws Exception {
        long now = System.currentTimeMillis();
        AlarmManager am = c.getSystemService(AlarmManager.class);
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        java.util.Set<String> before = new java.util.HashSet<>(sp.getStringSet("scheduled", new java.util.HashSet<>()));
        java.util.Set<String> future = new java.util.HashSet<>();
        int rung = 0;
        for (int i = 0; i < alerts.length(); i++) {
            JSONObject a = alerts.getJSONObject(i);
            String id = a.optString("id"), title = a.optString("title"), body = a.optString("body");
            long at = a.optLong("at", 0);
            if (at > now + 60_000L) {
                if (am != null) schedule(am, at, alarmIntent(c, id, title, body, PendingIntent.FLAG_UPDATE_CURRENT));
                future.add(id);
            } else if (at == 0 || now - at < 4 * 3600_000L) {  // missed a scheduled time by < 4h: still ring
                ringOnce(c, id, title, body);
                rung++;
            }
        }
        for (String id : before) {
            if (future.contains(id) || am == null) continue;
            PendingIntent old = alarmIntent(c, id, "", "", PendingIntent.FLAG_NO_CREATE);
            if (old != null) { am.cancel(old); old.cancel(); }
        }
        sp.edit().putStringSet("scheduled", future).apply();
        return rung;
    }

    /** 2.2.0 نتيجة اليوم: once the session is closed, one message with what your trades made or lost in it. */
    static void day(Context c, JSONObject d) throws Exception {
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        JSONObject cal = d.optJSONObject("calendar");
        if (cal != null) sp.edit().putString("cal", cal.toString()).apply();
        String[] m = DayResult.message(d, new JSONObject(sp.getString("my_day", "{}")), sp.getString("day_told", ""), System.currentTimeMillis());
        if (m == null) return;
        ringOnce(c, "day:" + m[0], m[1], m[2]);
        sp.edit().putString("day_told", m[0]).apply();
    }

    // ---- 2.81.0 / APK 2.3.0 متابعة لايف ----
    static final String LIVE_CHANNEL = "live_v1";
    static final int LIVE_ID = 7373;

    static void live(Context c, JSONObject d) throws Exception {
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        JSONObject x = liveOn(c) ? LiveTrade.of(d, new JSONObject(sp.getString("my_day", "{}")), new JSONArray(sp.getString("my_trades", "[]")),
                System.currentTimeMillis()) : null;
        showLive(c, x);
    }

    static boolean liveOn(Context c) {
        return !"off".equals(mode(c)) && prefs(c).optBoolean("k_live", true);
    }

    /** Silent, always the same one, gone by itself if the phone stops hearing prices for 40 minutes: an old price must not stand there. */
    static void showLive(Context c, JSONObject x) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        if (nm == null) return;
        if (x == null) {
            nm.cancel(LIVE_ID);
            return;
        }
        NotificationChannel ch = new NotificationChannel(LIVE_CHANNEL, "متابعة لايف", NotificationManager.IMPORTANCE_LOW);
        ch.setDescription("والجلسة شغالة: إشعار ثابت من غير صوت بحالة صفقاتك");
        ch.setSound(null, null);
        ch.enableVibration(false);
        ch.setShowBadge(false);
        nm.createNotificationChannel(ch);
        String body = x.optString("body");
        android.os.Bundle ex = new android.os.Bundle();      // Android 16 shows it beside the clock; older ones ignore both
        ex.putBoolean("android.requestPromotedOngoing", true);
        ex.putString("android.shortCriticalText", x.optString("tip"));
        Notification.Builder b = new Notification.Builder(c, LIVE_CHANNEL)
                .setSmallIcon(R.drawable.ic_stat)
                .setContentTitle(x.optString("title"))
                .setContentText(body.contains("\n") ? body.substring(0, body.indexOf('\n')) : body)
                .setStyle(new Notification.BigTextStyle().bigText(body))
                .setContentIntent(PendingIntent.getActivity(c, 3, new Intent(c, MainActivity.class), PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT))
                .setCategory(Notification.CATEGORY_STATUS)
                .setVisibility(Notification.VISIBILITY_PRIVATE)
                .setColor(x.optDouble("v", 0) < 0 ? 0xFFFF6B61 : 0xFF35D07F)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setTimeoutAfter(40 * 60_000L)
                .addExtras(ex);
        if (x.optInt("bar", -1) >= 0) b.setProgress(100, x.optInt("bar"), false);
        metrics(b, x.optJSONArray("m"));
        nm.notify(LIVE_ID, b.build());
    }

    /** Android 17's own look for a live number (Notification.MetricStyle, API 37), asked for by name because this app is built against an
     *  older kit. Any surprise and the notification keeps the look it already has. */
    static boolean metrics(Notification.Builder b, JSONArray m) {
        if (Build.VERSION.SDK_INT < 37 || m == null || m.length() == 0) return false;
        try {
            Class<?> style = Class.forName("android.app.Notification$MetricStyle"), metric = Class.forName("android.app.Notification$Metric"),
                    value = Class.forName("android.app.Notification$Metric$MetricValue"), text = Class.forName("android.app.Notification$Metric$FixedText");
            Object s = style.getConstructor().newInstance();
            for (int i = 0; i < m.length() && i < 3; i++) {
                JSONArray a = m.getJSONArray(i);
                Object v = text.getConstructor(CharSequence.class).newInstance(a.getString(1));
                style.getMethod("addMetric", metric).invoke(s, metric.getConstructor(value, CharSequence.class).newInstance(v, a.getString(0)));
            }
            b.setStyle((Notification.Style) s);
            Log.i(TAG, "metric style on");
            return true;
        } catch (Throwable e) {
            Log.w(TAG, "metric style: " + e);
            return false;
        }
    }

    static PendingIntent liveIntent(Context c, int flag) {
        return PendingIntent.getBroadcast(c, 7373, new Intent(c, AlarmReceiver.class).setAction("app.egxsignals.LIVE"), PendingIntent.FLAG_IMMUTABLE | flag);
    }

    /** A look every 15 minutes while the session runs, only while something is held and the setting is on. */
    static void armLive(Context c) {
        try {
            SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
            AlarmManager am = c.getSystemService(AlarmManager.class);
            if (am == null) return;
            JSONArray t = new JSONObject(sp.getString("my_day", "{}")).optJSONArray("t");
            boolean held = false;
            for (int i = 0; t != null && i < t.length(); i++) held |= !(t.getJSONObject(i).optDouble("sell", 0) > 0);
            long at = held && liveOn(c) ? LiveTrade.next(System.currentTimeMillis(), new JSONObject(sp.getString("cal", "{}"))) : 0;
            if (at > 0) {
                schedule(am, at, liveIntent(c, PendingIntent.FLAG_UPDATE_CURRENT));
                return;
            }
            PendingIntent old = liveIntent(c, PendingIntent.FLAG_NO_CREATE);
            if (old != null) { am.cancel(old); old.cancel(); }
            showLive(c, null);
        } catch (Exception e) {
            Log.w(TAG, "live alarm: " + e);
        }
    }

    static PendingIntent dayIntent(Context c, int flag) {
        return PendingIntent.getBroadcast(c, 7272, new Intent(c, AlarmReceiver.class).setAction("app.egxsignals.DAY"), PendingIntent.FLAG_IMMUTABLE | flag);
    }

    /** Wake shortly after the close instead of waiting for the 15-minute job, which Android delays while the phone sleeps. */
    static void armDay(Context c) {
        try {
            SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
            AlarmManager am = c.getSystemService(AlarmManager.class);
            if (am == null) return;
            JSONArray t = new JSONObject(sp.getString("my_day", "{}")).optJSONArray("t");
            boolean on = t != null && t.length() > 0 && !"off".equals(mode(c)) && prefs(c).optBoolean("k_day", true);
            long at = on ? DayResult.next(System.currentTimeMillis(), new JSONObject(sp.getString("cal", "{}")), sp.getString("day_told", "")) : 0;
            if (at > 0) {
                schedule(am, at, dayIntent(c, PendingIntent.FLAG_UPDATE_CURRENT));
                return;
            }
            PendingIntent old = dayIntent(c, PendingIntent.FLAG_NO_CREATE);
            if (old != null) { am.cancel(old); old.cancel(); }
        } catch (Exception e) {
            Log.w(TAG, "day alarm: " + e);
        }
    }

    /** Trades the user started from the page ("نبدأ"): stop / target hit (from the server's 15-min-delayed quotes)
     *  and the last-day reminder, added to the server's alarms so one processAlerts call schedules them all. */
    static void mine(Context c, JSONArray alerts, JSONObject quotes) throws Exception {
        mine(c, alerts, quotes, null);
    }

    /** Price factor for bonus issues / splits after the trade started that the page hasn't applied yet
     *  (the page re-scales the trade when it opens; until then the alarm must not see a fake stop hit). */
    static double corpFactor(JSONObject corp, String sym, String since, JSONArray applied) {
        if (corp == null || since == null || since.isEmpty()) return 1.0;
        JSONArray acts = corp.optJSONArray(sym + ".CA");
        double f = 1.0;
        for (int k = 0; acts != null && k < acts.length(); k++) {
            JSONObject a = acts.optJSONObject(k);
            if (a == null) continue;
            String day = a.optString("date");
            double r = a.optDouble("ratio", 0);
            boolean done = false;
            for (int j = 0; applied != null && j < applied.length(); j++) if (day.equals(applied.optString(j))) done = true;
            if (r > 0 && !done && day.compareTo(since) > 0) f *= r;
        }
        return f;
    }

    static void mine(Context c, JSONArray alerts, JSONObject quotes, JSONObject corp) throws Exception {
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        JSONArray t = new JSONArray(sp.getString("my_trades", "[]"));
        for (int i = 0; i < t.length(); i++) {
            JSONObject x = t.getJSONObject(i);
            String id = x.optString("id"), sym = x.optString("sym");
            double cf = corpFactor(corp, sym, x.optString("date", ""), x.optJSONArray("adj"));
            double stop = x.optDouble("stop", 0) * cf, tgt = x.optDouble("target", 0) * cf, buy = x.optDouble("buy", 0) * cf;
            long due = x.optLong("due_ms", 0);
            if (due > 0) alerts.put(new JSONObject().put("id", "mine:due:" + id).put("at", due)
                    .put("title", "آخر يوم لصفقتك: " + sym).put("body", "بيع قبل نهاية جلسة النهارده، حسب الخطة. فاضل حوالي نص ساعة."));
            JSONObject q = quotes == null ? null : quotes.optJSONObject(sym + ".CA");
            if (q == null) continue;
            double px = q.optDouble("price", 0);
            if (px <= 0) continue;
            String res = buy > 0 ? String.format(Locale.US, " (%+.2f%%)", (px - buy) / buy * 100) : "";
            // best price seen while the trade was open (for the "gave back half the gain" warning)
            String pk = "peak_" + id;
            double peak = Math.max(sp.getFloat(pk, 0f), (float) px);
            sp.edit().putFloat(pk, (float) peak).apply();
            String day = java.time.LocalDate.now(java.time.ZoneId.of("Africa/Cairo")).toString();
            if (stop > 0 && px <= stop) alerts.put(new JSONObject().put("id", "mine:stop:" + id).put("at", 0)
                    .put("title", "اخرج من " + sym + ": ضرب الوقف").put("body", "السعر " + fmt(px) + res + " وصل وقف الخسارة " + fmt(stop) + ". بيع دلوقتي عشان الخسارة ما تكبرش."));
            else if (tgt > 0 && px >= tgt) alerts.put(new JSONObject().put("id", "mine:tgt:" + id).put("at", 0)
                    .put("title", "🎯 " + sym + " وصل الهدف").put("body", "السعر " + fmt(px) + res + " وصل الهدف " + fmt(tgt) + ". بيع وخد مكسبك."));
            else {
                String w = guard(buy, stop, tgt, px, peak);
                if (w != null) {
                    String kind = w.substring(0, w.indexOf('|'));
                    alerts.put(new JSONObject().put("id", "mine:" + kind + ":" + id + ":" + day).put("at", 0)
                            .put("title", (kind.equals("near") ? "⚠️ " : kind.equals("tnear") ? "🎯 " : "↩️ ") + sym + ": " + w.substring(w.indexOf('|') + 1))
                            .put("body", "السعر " + fmt(px) + res + ". افتح التطبيق وشوف \"عايز أبيع؟\" عشان تعرف صفقات زي دي خلصت إزاي."));
                }
            }
        }
        priceAlerts(c, alerts, quotes);
    }

    /** One early warning per trade per day: close to the stop, close to the target, or half the gain given back.
     *  Returns "kind|text" or null. */
    static String guard(double buy, double stop, double tgt, double px, double peak) {
        if (buy <= 0 || px <= 0) return null;
        if (stop > 0 && stop < buy && px > stop && (px - stop) / (buy - stop) < 0.3) return "near|قرب من الوقف";
        if (tgt > buy && px < tgt && (tgt - px) / (tgt - buy) < 0.25) return "tnear|قرب من الهدف";
        if (peak >= buy * 1.03 && px > buy && px <= buy + (peak - buy) / 2) return "give|رجّع نص المكسب";
        return null;
    }

    /** Price alerts the user set on any stock: rings once when the price crosses the level. */
    static void priceAlerts(Context c, JSONArray alerts, JSONObject quotes) throws Exception {
        if (quotes == null) return;
        JSONArray a = new JSONArray(c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString("price_alerts", "[]"));
        for (int i = 0; i < a.length(); i++) {
            JSONObject x = a.getJSONObject(i);
            String sym = x.optString("sym");
            double lv = x.optDouble("price", 0);
            boolean up = x.optBoolean("up", true);
            JSONObject q = quotes.optJSONObject(sym + ".CA");
            if (q == null || lv <= 0) continue;
            double px = q.optDouble("price", 0);
            if (px <= 0) continue;
            if (up ? px >= lv : px <= lv) alerts.put(new JSONObject().put("id", "px:" + sym + ":" + fmt(lv) + ":" + (up ? "u" : "d")).put("at", 0)
                    .put("title", "🔔 " + sym + (up ? " طلع لـ " : " نزل لـ ") + fmt(lv)).put("body", "السعر دلوقتي " + fmt(px) + ". ده التنبيه اللي انت حاطه."));
        }
    }

    /** Emulator self-test of the alarm machinery (launched by the CI smoke test): rings one alarm now,
     *  fires one through AlarmManager -> AlarmReceiver in 20 s, and checks that an alarm whose event
     *  disappeared is cancelled. Uses its own ids; real alarms are re-scheduled by the next check. */
    static String selfTest(Context c) throws Exception {
        long now = System.currentTimeMillis();
        AlarmManager am = c.getSystemService(AlarmManager.class);
        String later = "selftest:later:" + now;
        JSONArray a = new JSONArray()
                .put(new JSONObject().put("id", "selftest:now:" + now).put("title", "اختبار المنبه").put("body", "منبه فوري").put("at", 0))
                .put(new JSONObject().put("id", later).put("title", "اختبار المنبه").put("body", "منبه متأجل").put("at", now + 600_000L));
        int rung = processAlerts(c, a);
        boolean scheduled = alarmIntent(c, later, "", "", PendingIntent.FLAG_NO_CREATE) != null;
        processAlerts(c, new JSONArray());
        boolean cancelled = alarmIntent(c, later, "", "", PendingIntent.FLAG_NO_CREATE) == null;
        boolean exact = am != null && schedule(am, now + 20_000L,
                alarmIntent(c, "selftest:fire:" + now, "اختبار المنبه", "المنبه المتأجل اشتغل في ميعاده", PendingIntent.FLAG_UPDATE_CURRENT));
        String st = staleCheck();
        boolean g = "near|قرب من الوقف".equals(guard(100, 95, 110, 96, 100)) && "tnear|قرب من الهدف".equals(guard(100, 95, 110, 108, 108))
                && "give|رجّع نص المكسب".equals(guard(100, 95, 110, 101.5, 104)) && guard(100, 95, 110, 102, 102) == null;
        st = st + " guard=" + (g ? "ok" : "FAIL");
        JSONObject corp = new JSONObject().put("ETEL.CA", new JSONArray().put(new JSONObject().put("date", "2026-12-09").put("ratio", 0.5)));
        boolean cfOk = Math.abs(corpFactor(corp, "ETEL", "2026-12-07", new JSONArray()) - 0.5) < 1e-9
                && corpFactor(corp, "ETEL", "2026-12-07", new JSONArray().put("2026-12-09")) == 1.0
                && corpFactor(corp, "ETEL", "2026-12-10", new JSONArray()) == 1.0;
        st = st + " corp=" + (cfOk ? "ok" : "FAIL");
        // 100 shares held since the 20th, 50 -> 51 today: +100, told in one message through the same channel your own alerts use
        JSONObject dr = DayResult.of(new JSONObject("{\"fee\":{},\"t\":[{\"sym\":\"COMI\",\"q\":100,\"buy\":49,\"start\":\"2026-12-20\"}]}"),
                new JSONObject("{\"COMI.CA\":{\"price\":51,\"prev_close\":50,\"day\":\"2026-12-27\"}}"), null, null, "2026-12-27");
        String[] dt = DayResult.text(dr, "2026-12-27", "2026-12-27");
        boolean dOk = "📈 النهارده كسبت 100 ج (2.0%)".equals(dt[0]) && dt[1].contains("من ساعة ما اشتريت: كسبان 200 ج");
        ringOnce(c, "selftest:day:" + now, dt[0], dt[1]);
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        String mine = sp.getString("my_day", "{}");
        sp.edit().putString("my_day", "{\"t\":[{\"sym\":\"COMI\"}]}").apply();
        armDay(c);
        boolean armed = dayIntent(c, PendingIntent.FLAG_NO_CREATE) != null;
        sp.edit().putString("my_day", "{}").apply();
        armDay(c);
        boolean off = dayIntent(c, PendingIntent.FLAG_NO_CREATE) == null;   // nothing held: no wake-up is kept
        sp.edit().putString("my_day", mine).apply();
        armDay(c);
        st = st + " day=" + (dOk && armed && off ? "ok" : "FAIL text=" + dOk + " armed=" + armed + " off=" + off);
        // the live one: 100 COMI, 50 -> 51, stop 48, target 54: half way. It stays on the screen, for the smoke test's picture
        JSONObject lv = LiveTrade.of(new JSONObject("{\"session\":\"open\",\"quotes\":{\"COMI.CA\":{\"price\":51,\"prev_close\":50,\"day\":\"2026-12-27\"}}}"),
                new JSONObject("{\"fee\":{},\"t\":[{\"sym\":\"COMI\",\"q\":100,\"buy\":49,\"start\":\"2026-12-20\"}]}"),
                new JSONArray("[{\"sym\":\"COMI\",\"stop\":48,\"target\":54}]"), DayResult.at(java.time.LocalDate.parse("2026-12-27"), 12 * 60));
        showLive(c, lv);
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        boolean seen = false;
        for (int i = 0; nm != null && i < 10 && !seen; i++) {
            Thread.sleep(200);
            for (android.service.notification.StatusBarNotification n : nm.getActiveNotifications()) seen |= n.getId() == LIVE_ID && n.isOngoing();
        }
        boolean lOk = lv != null && lv.optInt("bar") == 50 && lv.optString("title").contains("كسبان 100 ج") && seen;
        st = st + " live=" + (lOk ? "ok" : "FAIL shown=" + seen);
        st = st + " widget=" + widgetTest(c);
        boolean ok = rung == 1 && scheduled && cancelled && st.contains("stale=ok") && st.contains("guard=ok") && st.contains("corp=ok") && st.contains("day=ok") && st.contains("live=ok") && st.endsWith("widget=ok");
        return "selftest rung=" + rung + " scheduled=" + scheduled + " cancelled=" + cancelled + " exact=" + exact + " " + st + (ok ? " ok" : " FAIL");
    }

    static PendingIntent alarmIntent(Context c, String id, String title, String body, int flag) {
        Intent it = new Intent(c, AlarmReceiver.class).putExtra("id", id).putExtra("title", title).putExtra("body", body);
        return PendingIntent.getBroadcast(c, id.hashCode(), it, PendingIntent.FLAG_IMMUTABLE | flag);
    }

    /** Exact when allowed (the 09:55 alarm must not drift into the session), inexact otherwise. */
    static boolean schedule(AlarmManager am, long at, PendingIntent pi) {
        try {
            if (Build.VERSION.SDK_INT < 31 || am.canScheduleExactAlarms()) {
                am.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, pi);
                return true;
            }
        } catch (SecurityException e) {
            Log.w("EGX", "exact alarm refused, using inexact", e);
        }
        am.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, pi);
        return false;
    }

    static boolean exactAllowed(Context c) {
        AlarmManager am = c.getSystemService(AlarmManager.class);
        return am != null && (Build.VERSION.SDK_INT < 31 || am.canScheduleExactAlarms());
    }

    static final int MAX_BYTES = 4 * 1024 * 1024;

    static String fetch(String url) throws Exception {
        HttpURLConnection con = (HttpURLConnection) new URL(url).openConnection();
        con.setConnectTimeout(15000);
        con.setReadTimeout(20000);
        con.setUseCaches(false);
        int code = con.getResponseCode();
        if (code != 200) {
            con.disconnect();
            throw new Exception("HTTP " + code);
        }
        try (InputStream in = con.getInputStream()) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                if (out.size() > MAX_BYTES) throw new Exception("response too big");
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        } finally {
            con.disconnect();
        }
    }

    static String fmt(double v) {
        return String.format(Locale.US, v < 2 ? "%.3f" : "%.2f", v);
    }

    /** Walk the ranked watchlist and take up to 2 affordable positions (same rule as plan() in index.html). */
    static List<JSONObject> plan(JSONArray watch, double capital) throws Exception {
        List<JSONObject> out = new ArrayList<>();
        if (watch == null || watch.length() == 0) return out;
        int slots = Math.max(1, Math.min(MAX_POSITIONS, watch.length()));
        double left = capital;
        for (int i = 0; i < watch.length() && out.size() < MAX_POSITIONS; i++) {
            JSONObject p = watch.getJSONObject(i);
            double entry = p.optDouble("entry", 0);
            if (!(entry > 0)) continue;
            int shares = (int) Math.floor(Math.min(capital / slots, left) / entry);
            if (shares < 1) continue;
            left -= shares * entry;
            p.put("_shares", shares);
            out.add(p);
        }
        return out;
    }

    /** True on a trading day (Sun-Thu) between 11:00 and 16:00 Cairo when the last update is > 3 h old:
     *  the server stopped, so the user must not rely on silence. */
    /** Data older than STALE_MIN minutes while the server should be refreshing it every 15 (Sun-Thu, Cairo
     *  10:15-15:00, which covers the session and the after-close decision) means the alarms can't be trusted. */
    static final int STALE_MIN = 45;

    static boolean stale(String generatedAt, long nowMs) {
        if (generatedAt == null || generatedAt.isEmpty()) return true;   // no timestamp at all: treat as broken
        long gen;
        try {
            gen = java.time.Instant.parse(generatedAt).toEpochMilli();
        } catch (Exception e) {
            return true;
        }
        java.time.ZonedDateTime t = java.time.Instant.ofEpochMilli(nowMs).atZone(java.time.ZoneId.of("Africa/Cairo"));
        int dow = t.getDayOfWeek().getValue();  // Mon=1 .. Sun=7; EGX trades Sun-Thu
        boolean tradingDay = dow == 7 || dow <= 4;
        int hm = t.getHour() * 60 + t.getMinute();
        boolean window = hm >= 10 * 60 + 15 && hm <= 15 * 60;
        return tradingDay && window && nowMs - gen > STALE_MIN * 60_000L;
    }

    /** Unit checks for stale(), run by the emulator self-test. */
    static String staleCheck() {
        java.time.ZoneId cai = java.time.ZoneId.of("Africa/Cairo");
        long sunNoon = java.time.ZonedDateTime.of(2026, 12, 6, 12, 0, 0, 0, cai).toInstant().toEpochMilli();
        long friNoon = java.time.ZonedDateTime.of(2026, 12, 11, 12, 0, 0, 0, cai).toInstant().toEpochMilli();
        long sunNight = java.time.ZonedDateTime.of(2026, 12, 6, 20, 0, 0, 0, cai).toInstant().toEpochMilli();
        String fresh = java.time.Instant.ofEpochMilli(sunNoon - 10 * 60_000L).toString();
        String old = java.time.Instant.ofEpochMilli(sunNoon - 60 * 60_000L).toString();
        boolean ok = !stale(fresh, sunNoon) && stale(old, sunNoon)
                && !stale(java.time.Instant.ofEpochMilli(friNoon - 6 * 3600_000L).toString(), friNoon)
                && !stale(java.time.Instant.ofEpochMilli(sunNight - 5 * 3600_000L).toString(), sunNight)
                && stale("", sunNoon) && stale("garbage", sunNoon);
        return "stale=" + (ok ? "ok" : "FAIL");
    }

    /** A newer app was published: say so once, so the user does not have to go looking. */
    static void appUpdate(Context c, JSONObject app) {
        if (app == null) return;
        int published = app.optInt("code", 0);
        if (published <= 0) return;
        int mine = 0;
        try {
            mine = c.getPackageManager().getPackageInfo(c.getPackageName(), 0).versionCode;
        } catch (Exception ignored) {
        }
        if (mine <= 0 || published <= mine) return;
        ringOnce(c, "app:" + published, "📲 فيه نسخة جديدة من التطبيق (" + app.optString("name", "") + ")",
                "افتح التطبيق ومن الإعدادات نزّل النسخة الجديدة. صفقاتك وإعداداتك هتفضل زي ما هي.");
    }

    /** Remember how the last background check went (shown on the page's app check). */
    static void recordCheck(Context c, boolean ok, String err) {
        SharedPreferences.Editor e = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit();
        long now = System.currentTimeMillis();
        if (ok) e.putLong("last_ok_ms", now).putInt("fail_streak", 0);
        else e.putLong("last_fail_ms", now).putString("last_error", err == null ? "" : err.substring(0, Math.min(err.length(), 160)))
                .putInt("fail_streak", c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getInt("fail_streak", 0) + 1);
        e.apply();
    }

    /** synchronized: the 15-minute job and the page's check-now button can't run two checks at once. */
    /** Draws a widget off screen, reads its words back and keeps its picture for the smoke test. */
    private static String widgetTest(Context c) throws Exception {
        JSONObject x = WidgetText.of(new JSONObject("{\"k\":\"stk\",\"s\":\"COMI\"}"),
                new JSONObject("{\"generated_at\":\"2026-12-28T12:45:00Z\",\"quotes\":{\"COMI.CA\":{\"price\":127.5,\"prev_close\":125,\"day\":\"2026-12-28\"}}}"), null, new JSONObject());
        final String[] out = {"FAIL not drawn"};
        final java.util.concurrent.CountDownLatch done = new java.util.concurrent.CountDownLatch(1);
        new android.os.Handler(android.os.Looper.getMainLooper()).post(() -> {
            try {
                android.view.View v = Widget.view(c, x).apply(c, new android.widget.FrameLayout(c));
                float k = c.getResources().getDisplayMetrics().density;
                int w = Math.round(260 * k), h = Math.round(120 * k);
                v.measure(android.view.View.MeasureSpec.makeMeasureSpec(w, android.view.View.MeasureSpec.EXACTLY), android.view.View.MeasureSpec.makeMeasureSpec(h, android.view.View.MeasureSpec.EXACTLY));
                v.layout(0, 0, w, h);
                android.graphics.Bitmap p = android.graphics.Bitmap.createBitmap(w, h, android.graphics.Bitmap.Config.ARGB_8888);
                v.draw(new android.graphics.Canvas(p));
                try (java.io.FileOutputStream f = new java.io.FileOutputStream(new java.io.File(c.getExternalFilesDir(null), "widget.png"))) {
                    p.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, f);
                }
                String b = ((android.widget.TextView) v.findViewById(R.id.w_b)).getText().toString(), s = ((android.widget.TextView) v.findViewById(R.id.w_s)).getText().toString();
                out[0] = "127.50".equals(b) && s.startsWith("+2.00%") ? "ok" : "FAIL " + b + "/" + s;
            } catch (Throwable e) {
                out[0] = "FAIL " + e;
            }
            done.countDown();
        });
        done.await(10, java.util.concurrent.TimeUnit.SECONDS);
        return out[0];
    }

    static synchronized void checkAndNotify(Context c) throws Exception {
        try {
            check(c);
        } finally {
            armDay(c);   // also after a failed check: the next look is set from the saved calendar
            armLive(c);
        }
    }

    private static void check(Context c) throws Exception {
        JSONObject d = new JSONObject(fetch(MainActivity.SITE + "signals.json?t=" + System.currentTimeMillis()));
        if (!d.has("generated_at") || !d.has("version")) throw new Exception("signals.json: missing generated_at/version");
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        double capital;
        try {
            capital = Double.parseDouble(sp.getString("capital", "100"));
        } catch (Exception e) {
            capital = 100;
        }
        JSONArray alerts = d.optJSONArray("alerts");
        try {
            day(c, d);
        } catch (Exception e) {
            Log.w(TAG, "day result: " + e);
        }
        Widget.push(c, d);
        try {
            live(c, d);
        } catch (Exception e) {
            Log.w(TAG, "live: " + e);
        }
        if (alerts != null) {
            try {
                mine(c, alerts, d.optJSONObject("quotes"), d.optJSONObject("corp_actions"));
            } catch (Exception e) {
                Log.w(TAG, "my trades: " + e);
            }
        }
        if (alerts != null) {  // v0.5.1+: the server sends ready-made alarm events
            int rung = processAlerts(c, alerts);
            if (stale(d.optString("generated_at"), System.currentTimeMillis())) {
                String day = new java.text.SimpleDateFormat("yyyy-MM-dd", java.util.Locale.US).format(new java.util.Date());
                ringOnce(c, "stale:" + day, "البيانات واقفة",
                        "آخر تحديث للإشارات من أكتر من " + STALE_MIN + " دقيقة والسوق شغال. متعتمدش على المنبه لحد ما يرجع.");
            }
            sp.edit().putString("last_check", d.optString("generated_at")).apply();
            appUpdate(c, d.optJSONObject("app"));
            Log.i(TAG, "checked v" + d.optString("version") + " alerts=" + alerts.length() + " rung=" + rung
                    + " alarm=" + alarmOn(c));
            return;
        }
        boolean validated = d.optBoolean("validated", false);
        JSONArray watch = d.optJSONArray("watchlist");
        List<JSONObject> picks = plan(watch, capital);
        String gen = d.optString("generated_at", "");
        // the final decision is carried through the next session, so de-duplicate by its decision date
        String day = d.optString("decision_date", gen.length() >= 10 ? gen.substring(0, 10) : "");
        Set<String> seen = new HashSet<>(sp.getStringSet("seen", new HashSet<String>()));
        ensureChannel(c);
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        int sent = 0;
        for (JSONObject p : picks) {
            String sym = p.optString("symbol");
            String key = day + ":" + sym;
            if (seen.contains(key)) continue;
            seen.add(key);
            String body = c.getString(R.string.notif_body, fmt(p.optDouble("entry_max", p.optDouble("entry"))), fmt(p.optDouble("target")),
                    fmt(p.optDouble("stop")), p.optInt("_shares"));
            PendingIntent pi = PendingIntent.getActivity(c, 0, new Intent(c, MainActivity.class),
                    PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
            Notification n = new Notification.Builder(c, CHANNEL)
                    .setSmallIcon(R.drawable.ic_stat)
                    .setContentTitle(c.getString(validated ? R.string.notif_title : R.string.notif_title_trial, sym.replace(".CA", "")))
                    .setContentText(body)
                    .setStyle(new Notification.BigTextStyle().bigText(body))
                    .setContentIntent(pi)
                    .setAutoCancel(true)
                    .build();
            if (nm != null) nm.notify(key.hashCode(), n);
            sent++;
        }
        JSONArray exits = d.optJSONArray("exits");
        for (int i = 0; exits != null && i < exits.length(); i++) {
            JSONObject x = exits.getJSONObject(i);
            String key = "exit:" + x.optString("id");
            if (seen.contains(key)) continue;
            seen.add(key);
            String sym = x.optString("symbol").replace(".CA", "");
            boolean cancelled = "skipped".equals(x.optString("status"));
            StringBuilder body = new StringBuilder(x.optString("reason_ar"));
            if (x.optDouble("price", 0) > 0) body.append(" • ").append(fmt(x.optDouble("price")));
            if (!x.isNull("ret") && x.has("ret")) body.append(" • ").append(String.format(Locale.US, "%+.2f%%", x.optDouble("ret")));
            PendingIntent pi = PendingIntent.getActivity(c, 1, new Intent(c, MainActivity.class),
                    PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
            Notification n = new Notification.Builder(c, CHANNEL)
                    .setSmallIcon(R.drawable.ic_stat)
                    .setContentTitle(c.getString(cancelled ? R.string.notif_cancel_title : R.string.notif_exit_title, sym))
                    .setContentText(body.toString())
                    .setStyle(new Notification.BigTextStyle().bigText(body.toString()))
                    .setContentIntent(pi)
                    .setAutoCancel(true)
                    .build();
            if (nm != null) nm.notify(key.hashCode(), n);
            sent++;
        }
        if (seen.size() > 300) {
            TreeSet<String> sorted = new TreeSet<>(seen);
            while (sorted.size() > 200) sorted.pollFirst();
            seen = new HashSet<>(sorted);
        }
        sp.edit().putStringSet("seen", seen).putString("last_check", gen).apply();
        Log.i(TAG, "checked v" + d.optString("version") + " watch=" + (watch == null ? 0 : watch.length())
                + " planned=" + picks.size() + " notified=" + sent + " capital=" + capital + " validated=" + validated);
    }
}
