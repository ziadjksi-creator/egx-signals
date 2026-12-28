package app.egxsignals;

import android.app.PendingIntent;
import android.appwidget.AppWidgetManager;
import android.appwidget.AppWidgetProvider;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.util.Log;
import android.widget.RemoteViews;

import org.json.JSONObject;

/** 2.82.0 / APK 2.4.0: the home-screen widget you put together in the page (settings, «اعمل ويدجت»). Each one remembers what it shows; all are
 *  drawn again whenever the 15-minute check has read the prices. Nothing here goes to the network by itself. */
public class Widget extends AppWidgetProvider {
    static final String PINNED = "app.egxsignals.PINNED";

    @Override
    public void onUpdate(Context c, AppWidgetManager m, int[] ids) {
        draw(c, m, ids);
    }

    @Override
    public void onDeleted(Context c, int[] ids) {
        SharedPreferences.Editor e = c.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit();
        for (int id : ids) e.remove("w_" + id);
        e.apply();
    }

    @Override
    public void onReceive(Context c, Intent in) {
        super.onReceive(c, in);
        if (!PINNED.equals(in.getAction())) return;
        int id = in.getIntExtra(AppWidgetManager.EXTRA_APPWIDGET_ID, -1);
        String cfg = c.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).getString("w_next", null);
        if (id < 0 || cfg == null) return;
        c.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("w_" + id, cfg).apply();
        draw(c, AppWidgetManager.getInstance(c), new int[]{id});
    }

    /** Asks the launcher to put one on the screen; the phone shows its own question first. False where the launcher cannot. */
    static boolean pin(Context c, String cfg) {
        AppWidgetManager m = AppWidgetManager.getInstance(c);
        if (m == null || !m.isRequestPinAppWidgetSupported()) return false;
        c.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("w_next", cfg).apply();
        // mutable: the launcher writes the new widget's id into it. Explicit and to ourselves only
        PendingIntent done = PendingIntent.getBroadcast(c, 7474, new Intent(c, Widget.class).setAction(PINNED),
                PendingIntent.FLAG_UPDATE_CURRENT | (android.os.Build.VERSION.SDK_INT >= 31 ? PendingIntent.FLAG_MUTABLE : 0));
        return m.requestPinAppWidget(new ComponentName(c, Widget.class), null, done);
    }

    static int[] ids(Context c) {
        AppWidgetManager m = AppWidgetManager.getInstance(c);
        return m == null ? new int[0] : m.getAppWidgetIds(new ComponentName(c, Widget.class));
    }

    /** After a check: keep the little that widgets need, and draw them. */
    static void push(Context c, JSONObject d) {
        try {
            int[] ids = ids(c);
            SharedPreferences sp = c.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE);
            JSONObject keep = new JSONObject();
            for (String k : new String[]{"generated_at", "quotes", "market", "corp_actions", "dividends"}) if (d.has(k)) keep.put(k, d.get(k));
            sp.edit().putString("w_data", keep.toString()).apply();
            if (ids.length == 0) return;
            boolean field = false;
            for (int id : ids) field |= "mf".equals(cfg(sp, id).optString("k"));
            String bar = d.optString("bar_date", "");
            if (field && !bar.isEmpty() && !bar.equals(new JSONObject(sp.getString("w_mf", "{}")).optString("date"))) {
                JSONObject t = new JSONObject(Notifier.fetch(MainActivity.SITE + "myfield.json?t=" + System.currentTimeMillis())).optJSONObject("today");
                if (t != null) sp.edit().putString("w_mf", t.toString()).apply();
            }
            draw(c, AppWidgetManager.getInstance(c), ids);
        } catch (Exception e) {
            Log.w(Notifier.TAG, "widget: " + e);
        }
    }

    static JSONObject cfg(SharedPreferences sp, int id) {
        try {
            return new JSONObject(sp.getString("w_" + id, "{\"k\":\"mkt\"}"));
        } catch (Exception e) {
            return new JSONObject();
        }
    }

    static void draw(Context c, AppWidgetManager m, int[] ids) {
        if (m == null) return;
        SharedPreferences sp = c.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE);
        for (int id : ids) {
            try {
                String d = sp.getString("w_data", null), f = sp.getString("w_mf", null);
                m.updateAppWidget(id, view(c, WidgetText.of(cfg(sp, id), d == null ? null : new JSONObject(d), f == null ? null : new JSONObject(f),
                        new JSONObject(sp.getString("my_day", "{}")))));
            } catch (Exception e) {
                Log.w(Notifier.TAG, "widget " + id + ": " + e);
            }
        }
    }

    static RemoteViews view(Context c, JSONObject x) {
        RemoteViews v = new RemoteViews(c.getPackageName(), R.layout.widget);
        v.setTextViewText(R.id.w_t, x.optString("t"));
        v.setTextViewText(R.id.w_b, x.optString("b"));
        v.setTextViewText(R.id.w_s, x.optString("s"));
        v.setTextViewText(R.id.w_u, x.optString("u"));
        int s = x.optInt("c");
        v.setTextColor(R.id.w_b, s > 0 ? 0xFF35D07F : s < 0 ? 0xFFFF6B61 : 0xFFEAF4F2);
        v.setOnClickPendingIntent(R.id.w_box, PendingIntent.getActivity(c, 4, new Intent(c, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT));
        return v;
    }
}
