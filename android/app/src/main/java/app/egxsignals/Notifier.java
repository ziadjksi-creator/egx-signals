package app.egxsignals;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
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

    static String fetch(String url) throws Exception {
        HttpURLConnection con = (HttpURLConnection) new URL(url).openConnection();
        con.setConnectTimeout(15000);
        con.setReadTimeout(20000);
        con.setUseCaches(false);
        try (InputStream in = con.getInputStream()) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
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

    static void checkAndNotify(Context c) throws Exception {
        JSONObject d = new JSONObject(fetch(MainActivity.SITE + "signals.json?t=" + System.currentTimeMillis()));
        SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        double capital;
        try {
            capital = Double.parseDouble(sp.getString("capital", "100"));
        } catch (Exception e) {
            capital = 100;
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
