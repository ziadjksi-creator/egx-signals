package app.egxsignals;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.SharedPreferences;
import android.app.job.JobInfo;
import android.app.job.JobScheduler;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.os.PowerManager;
import android.net.Uri;
import android.provider.Settings;
import android.util.Log;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.PrintWriter;
import java.io.StringWriter;

/** Thin native shell: shows the GitHub Pages app (so UI updates need no reinstall) and schedules the background check. */
public class MainActivity extends Activity {
    static final String SITE = "https://ziadjksi-creator.github.io/egx-signals/";
    private WebView web;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        installCrashLog(getApplicationContext());
        // nothing optional may take the app down: each setup step fails on its own and is logged
        try {
            Notifier.ensureChannel(this);
        } catch (Exception e) {
            Log.w(Notifier.TAG, "channel", e);
        }
        try {
            scheduleJob(this);
        } catch (Exception e) {
            Log.w(Notifier.TAG, "job not scheduled", e);
        }
        try {
            if (Build.VERSION.SDK_INT >= 33
                    && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 1);
            }
        } catch (Exception e) {
            Log.w(Notifier.TAG, "permission request", e);
        }
        try {
            web = new WebView(this);
        } catch (Exception e) {  // no/broken "Android System WebView" on the phone
            showText("الصفحة مش راضية تفتح على موبايلك.\n\nحدّث تطبيق Android System WebView من Google Play وافتح التطبيق تاني.\n\n" + e);
            return;
        }
        web.setBackgroundColor(0xFF0B1416);   // the page's own dark background, before it has drawn
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        web.addJavascriptInterface(new Bridge(getApplicationContext()), "AndroidApp");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageStarted(WebView view, String url, android.graphics.Bitmap favicon) {
                Bridge.onSite = url != null && url.startsWith(SITE);
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                tellInsets();
            }

            @Override
            public boolean onRenderProcessGone(WebView view, android.webkit.RenderProcessGoneDetail d) {
                // the page's renderer died (low memory): rebuild instead of leaving a white screen
                Log.w(Notifier.TAG, "renderer gone");
                try {
                    ((android.view.ViewGroup) view.getParent()).removeView(view);
                    view.destroy();
                } catch (Exception ignored) {
                }
                web = null;
                recreate();
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest req, android.webkit.WebResourceError err) {
                if (req == null || !req.isForMainFrame()) return;
                // no connection or the site didn't answer: say so, with a retry, instead of a white page
                String msg = "<html dir=rtl><body style='background:#0b1020;color:#e8ecf1;font-family:sans-serif;padding:32px;line-height:1.9'>"
                        + "<h3>الصفحة ما فتحتش</h3><p>غالبًا النت فصل أو الموقع بيتحدث دلوقتي.</p>"
                        + "<button onclick=\"location.href='" + SITE + "'\" style='font-size:18px;padding:12px 22px;border-radius:12px;border:0;background:#e3b04b'>جرّب تاني</button>"
                        + "<p style='color:#8a96a3;font-size:13px'>" + (err != null ? String.valueOf(err.getDescription()) : "") + "</p></body></html>";
                view.loadDataWithBaseURL(SITE, msg, "text/html", "utf-8", null);
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                String url = req.getUrl().toString();
                if (url.startsWith(SITE) && !url.endsWith(".apk")) return false;
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, req.getUrl()));
                } catch (Exception e) {
                    Log.w(Notifier.TAG, "no app for " + url);
                }
                return true;
            }
        });
        self = new java.lang.ref.WeakReference<>(this);
        edgeToEdge();
        // always load the page fresh: restoreState() after Android freed the app in the background brings back
        // the history but not the page, which showed a blank white screen
        web.loadUrl(SITE);
        maybeSelfTest(getIntent());
        showLastCrash();
    }

    /** APK 2.3.0: the page draws under the status bar and the gesture bar. How much they cover is told to the page (CSS --sat / --sab), so
     *  nothing that can be tapped sits under them; the keyboard still pushes the page up. A page that does not know this is never shown by
     *  this version: it always loads the latest one. */
    static volatile String insets = "{\"t\":0,\"b\":0}";

    private void edgeToEdge() {
        android.widget.FrameLayout box = new android.widget.FrameLayout(this);
        box.setBackgroundColor(0xFF061819);
        box.addView(web, new android.widget.FrameLayout.LayoutParams(-1, -1));
        setContentView(box);
        try {
            android.view.Window w = getWindow();
            w.setStatusBarColor(0);
            w.setNavigationBarColor(0);
            if (Build.VERSION.SDK_INT >= 28) {
                android.view.WindowManager.LayoutParams lp = w.getAttributes();
                lp.layoutInDisplayCutoutMode = android.view.WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
                w.setAttributes(lp);
            }
            if (Build.VERSION.SDK_INT >= 29) {
                w.setStatusBarContrastEnforced(false);
                w.setNavigationBarContrastEnforced(false);
            }
            if (Build.VERSION.SDK_INT >= 30) w.setDecorFitsSystemWindows(false);
            else w.getDecorView().setSystemUiVisibility(android.view.View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                    | android.view.View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | android.view.View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
            box.setOnApplyWindowInsetsListener((v, in) -> {
                int t, b, l, r, kb;
                if (Build.VERSION.SDK_INT >= 30) {
                    android.graphics.Insets s = in.getInsets(android.view.WindowInsets.Type.systemBars() | android.view.WindowInsets.Type.displayCutout());
                    t = s.top;
                    b = s.bottom;
                    l = s.left;
                    r = s.right;
                    kb = in.isVisible(android.view.WindowInsets.Type.ime()) ? in.getInsets(android.view.WindowInsets.Type.ime()).bottom : 0;
                } else {
                    t = in.getSystemWindowInsetTop();
                    b = in.getStableInsetBottom();
                    l = in.getSystemWindowInsetLeft();
                    r = in.getSystemWindowInsetRight();
                    kb = in.getSystemWindowInsetBottom() > b ? in.getSystemWindowInsetBottom() : 0;
                }
                v.setPadding(l, 0, r, kb);
                float k = getResources().getDisplayMetrics().density;
                insets = "{\"t\":" + Math.round(t / k) + ",\"b\":" + (kb > 0 ? 0 : Math.round(b / k)) + "}";
                tellInsets();
                return Build.VERSION.SDK_INT >= 30 ? android.view.WindowInsets.CONSUMED : in.consumeSystemWindowInsets();
            });
            box.requestApplyInsets();
        } catch (Exception e) {
            Log.w(Notifier.TAG, "edge to edge", e);
        }
    }

    private void tellInsets() {
        if (web != null) web.evaluateJavascript("window.egxInsets&&egxInsets(" + insets + ")", null);
    }

    /** Keeps the stack trace of any crash so the next start can show it (and the user can send it). */
    static void installCrashLog(final Context app) {
        final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
        if (prev != null && prev.getClass().getName().startsWith(MainActivity.class.getName())) return;
        Thread.setDefaultUncaughtExceptionHandler(new Thread.UncaughtExceptionHandler() {
            @Override
            public void uncaughtException(Thread t, Throwable e) {
                try {
                    StringWriter sw = new StringWriter();
                    e.printStackTrace(new PrintWriter(sw));
                    String head = "v" + new Bridge(app).version() + " • Android " + Build.VERSION.RELEASE
                            + " (API " + Build.VERSION.SDK_INT + ") • " + Build.MANUFACTURER + " " + Build.MODEL + "\n";
                    app.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit()
                            .putString("last_crash", head + sw).commit();
                } catch (Throwable ignored) {
                }
                if (prev != null) prev.uncaughtException(t, e);
            }
        });
    }

    private void showLastCrash() {
        final SharedPreferences sp = getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE);
        final String crash = sp.getString("last_crash", null);
        if (crash == null) return;
        sp.edit().remove("last_crash").apply();
        try {
            new AlertDialog.Builder(this)
                    .setTitle("التطبيق وقف المرة اللي فاتت")
                    .setMessage("ابعت التقرير ده لـ Claude عشان يصلّحه:\n\n" + crash.substring(0, Math.min(crash.length(), 1500)))
                    .setPositiveButton("انسخ التقرير", (d, w) -> {
                        ClipboardManager cm = getSystemService(ClipboardManager.class);
                        if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("EGX crash", crash));
                    })
                    .setNegativeButton("تمام", null)
                    .show();
        } catch (Exception e) {
            Log.w(Notifier.TAG, "crash dialog", e);
        }
    }

    private void showText(String msg) {
        TextView tv = new TextView(this);
        tv.setText(msg);
        tv.setTextSize(17);
        tv.setPadding(48, 96, 48, 48);
        tv.setTextIsSelectable(true);
        ScrollView sv = new ScrollView(this);
        sv.addView(tv);
        setContentView(sv);
    }

    @Override
    protected void onNewIntent(Intent intent) {  // `am start` reuses the running instance
        super.onNewIntent(intent);
        setIntent(intent);
        maybeSelfTest(intent);
    }

    private void maybeSelfTest(Intent intent) {
        if (intent == null || !intent.getBooleanExtra("egx_selftest", false)) return;
        final Context app = getApplicationContext();
        new Thread(() -> {
            try {
                Log.i(Notifier.TAG, Notifier.selfTest(app));
            } catch (Exception e) {
                Log.e(Notifier.TAG, "selftest FAIL", e);
            }
        }).start();
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (web != null) web.saveState(out);
    }

    @Override
    public void onBackPressed() {      // Android 12 and older
        back();
    }

    // ---- APK 2.4.0: predictive back. The page says whether it has somewhere to go back to (a sheet, an earlier tab); only then does the app
    // take the gesture, so with nothing left Android shows its own preview of the home screen. While the finger moves, the page follows it.
    static java.lang.ref.WeakReference<MainActivity> self = new java.lang.ref.WeakReference<>(null);
    private Object backCb;

    private void page(String js) {
        if (web != null) web.evaluateJavascript(js, null);
    }

    /** A sheet closes first (the page answers 1), then the earlier tab, then the app. */
    private void back() {
        if (web == null) {
            finish();
            return;
        }
        web.evaluateJavascript("window.egxBack?egxBack('done',1):0", v -> {
            if ("1".equals(v)) return;
            if (web != null && web.canGoBack()) web.goBack();
            else moveTaskToBack(true);
        });
    }

    void setBack(boolean on) {
        if (Build.VERSION.SDK_INT < 33) return;
        try {
            android.window.OnBackInvokedDispatcher d = getOnBackInvokedDispatcher();
            if (on && backCb == null) {
                android.window.OnBackInvokedCallback cb = Build.VERSION.SDK_INT >= 34 ? new android.window.OnBackAnimationCallback() {
                    @Override
                    public void onBackProgressed(android.window.BackEvent e) {
                        page("window.egxBack&&egxBack('go'," + e.getProgress() + ")");
                    }

                    @Override
                    public void onBackCancelled() {
                        page("window.egxBack&&egxBack('no',0)");
                    }

                    @Override
                    public void onBackInvoked() {
                        back();
                    }
                } : this::back;
                d.registerOnBackInvokedCallback(android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, cb);
                backCb = cb;
            } else if (!on && backCb != null) {
                d.unregisterOnBackInvokedCallback((android.window.OnBackInvokedCallback) backCb);
                backCb = null;
            }
        } catch (Exception e) {
            Log.w(Notifier.TAG, "back", e);
        }
    }

    // ---- APK 2.4.0: say it instead of typing it. Google's own voice screen turns speech into text (offline when the phone has the language);
    // this app never records and needs no microphone permission. The words go to the page, which works out what was meant.
    static final int HEAR = 71;

    void listen() {
        try {
            Intent i = new Intent(android.speech.RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                    .putExtra(android.speech.RecognizerIntent.EXTRA_LANGUAGE_MODEL, android.speech.RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    .putExtra(android.speech.RecognizerIntent.EXTRA_LANGUAGE, "ar-EG")
                    .putExtra(android.speech.RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
                    .putExtra(android.speech.RecognizerIntent.EXTRA_PROMPT, "قول مثلًا: اشتريت 20 سهم كومي بـ 125");
            startActivityForResult(i, HEAR);
        } catch (Exception e) {
            page("window.egxHeard&&egxHeard('','none')");
        }
    }

    @Override
    protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (code != HEAR) return;
        java.util.ArrayList<String> r = data == null ? null : data.getStringArrayListExtra(android.speech.RecognizerIntent.EXTRA_RESULTS);
        page("window.egxHeard&&egxHeard(" + org.json.JSONObject.quote(r == null || r.isEmpty() ? "" : r.get(0)) + ",'')");
    }

    static void scheduleJob(Context c) {
        JobScheduler js = c.getSystemService(JobScheduler.class);
        if (js == null || js.getPendingJob(SignalJobService.JOB_ID) != null) return;
        JobInfo job = new JobInfo.Builder(SignalJobService.JOB_ID, new ComponentName(c, SignalJobService.class))
                .setPeriodic(15 * 60 * 1000L)
                .setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY)
                .setPersisted(true)
                .build();
        Log.i(Notifier.TAG, "job scheduled: " + js.schedule(job));
    }

    /** Exposed to the page as window.AndroidApp. */
    public static final class Bridge {
        private final Context ctx;
        static volatile boolean onSite = true;   // false while the WebView shows anything but our own pages

        Bridge(Context c) {
            ctx = c;
        }

        /** Everything the page's "app check" shows: permissions, battery, exact alarm, background checks. */
        @JavascriptInterface
        public String status() {
            try {
                SharedPreferences sp = ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE);
                boolean notif = Build.VERSION.SDK_INT < 33
                        || ctx.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED;
                android.app.NotificationManager nm = ctx.getSystemService(android.app.NotificationManager.class);
                JobScheduler js = ctx.getSystemService(JobScheduler.class);
                boolean job = js != null && js.getPendingJob(SignalJobService.JOB_ID) != null;
                return new org.json.JSONObject()
                        .put("notifications", notif && (nm == null || nm.areNotificationsEnabled()))
                        .put("battery_free", batteryFree()).put("exact_alarm", exactAlarm()).put("alarm_on", alarmEnabled())
                        .put("job_scheduled", job)
                        .put("last_ok_ms", sp.getLong("last_ok_ms", 0)).put("last_fail_ms", sp.getLong("last_fail_ms", 0))
                        .put("last_error", sp.getString("last_error", "")).put("fail_streak", sp.getInt("fail_streak", 0))
                        .put("last_data", sp.getString("last_check", ""))
                        .put("android", Build.VERSION.RELEASE).put("device", Build.MANUFACTURER + " " + Build.MODEL)
                        .put("stale_test", Notifier.staleCheck()).toString();
            } catch (Exception e) {
                return "{\"error\":\"" + e.getClass().getSimpleName() + "\"}";
            }
        }

        /** "Check now": the same background check, run immediately (result lands in status()). */
        @JavascriptInterface
        public void checkNow() {
            if (!onSite) return;
            final Context app = ctx;
            new Thread(() -> {
                try {
                    Notifier.checkAndNotify(app);
                    Notifier.recordCheck(app, true, null);
                } catch (Exception e) {
                    Notifier.recordCheck(app, false, String.valueOf(e));
                }
            }).start();
        }

        @JavascriptInterface
        public void openNotificationSettings() {
            if (!onSite) return;
            try {
                ctx.startActivity(new Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                        .putExtra(Settings.EXTRA_APP_PACKAGE, ctx.getPackageName()).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            } catch (Exception e) {
                Log.w("EGX", "notification settings", e);
            }
        }

        /** Has the page somewhere to go back to? */
        @JavascriptInterface
        public void setBack(boolean on) {
            MainActivity a = self.get();
            if (onSite && a != null) a.runOnUiThread(() -> a.setBack(on));
        }

        @JavascriptInterface
        public void listen() {
            MainActivity a = self.get();
            if (onSite && a != null) a.runOnUiThread(a::listen);
        }

        /** cfg = {"k":"me|mf|mkt|stk","s":"COMI"}: the phone asks before it puts the widget on the screen. */
        @JavascriptInterface
        public boolean pinWidget(String cfg) {
            if (!onSite || cfg == null || cfg.length() > 80) return false;
            try {
                String k = new org.json.JSONObject(cfg).optString("k");
                return java.util.Arrays.asList("me", "mf", "mkt", "stk").contains(k) && Widget.pin(ctx, cfg);
            } catch (Exception e) {
                return false;
            }
        }

        /** {"t":..,"b":..} CSS pixels under the status bar and the gesture bar. */
        @JavascriptInterface
        public String insets() {
            return MainActivity.insets;
        }

        @JavascriptInterface
        public int versionCode() {
            try {
                return ctx.getPackageManager().getPackageInfo(ctx.getPackageName(), 0).versionCode;
            } catch (Exception e) {
                return 0;
            }
        }

        @JavascriptInterface
        public String version() {
            try {
                return ctx.getPackageManager().getPackageInfo(ctx.getPackageName(), 0).versionName;
            } catch (Exception e) {
                return "?";
            }
        }

        @JavascriptInterface
        public void setAlarm(boolean on) {
            if (!onSite) return;
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putBoolean("loud", on)
                    .putString("nmode", on ? "alarm" : "sound").apply();
        }

        /** 2.1.0: how notifications reach you. mode = alarm|sound|vibe|off; prefs = {"k_mine","k_px","k_sys","k_msg":bool,
         *  "q_from","q_to": Cairo minutes (equal = no quiet hours), "q_mine": your trades still ring in quiet hours}. */
        @JavascriptInterface
        public void setNotify(String mode, String prefsJson) {
            if (!onSite) return;
            if (!java.util.Arrays.asList(Notifier.MODES).contains(mode)) return;
            String p;
            try {
                p = new org.json.JSONObject(prefsJson == null ? "{}" : prefsJson).toString();
            } catch (Exception e) {
                p = "{}";
            }
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("nmode", mode)
                    .putBoolean("loud", "alarm".equals(mode)).putString("nprefs", p).apply();
            Notifier.armLive(ctx);
        }

        @JavascriptInterface
        public String notifyMode() {
            return Notifier.mode(ctx);
        }

        @JavascriptInterface
        public String notifyPrefs() {
            return Notifier.prefs(ctx).toString();
        }

        @JavascriptInterface
        public boolean alarmEnabled() {
            return Notifier.alarmOn(ctx);
        }

        @JavascriptInterface
        public boolean exactAlarm() {
            return Notifier.exactAllowed(ctx);
        }

        /** True when Android won't hold back the 15-minute checks while the phone sleeps. */
        @JavascriptInterface
        public boolean batteryFree() {
            PowerManager pm = ctx.getSystemService(PowerManager.class);
            return pm == null || pm.isIgnoringBatteryOptimizations(ctx.getPackageName());
        }

        @JavascriptInterface
        public void askBatteryFree() {
            if (!onSite) return;
            try {
                Intent i = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        Uri.parse("package:" + ctx.getPackageName())).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                ctx.startActivity(i);
            } catch (Exception e) {
                Log.w("EGX", "battery settings", e);
            }
        }

        @JavascriptInterface
        public void testAlarm() {
            if (!onSite) return;
            String m = Notifier.mode(ctx);
            Notifier.ringOnce(ctx, "test:" + System.currentTimeMillis(), "تجربة الإشعار",
                    "alarm".equals(m) ? "ده صوت المنبه اللي هيرن مع كل صفقة." : "vibe".equals(m) ? "كده هيهتز بس من غير صوت." : "off".equals(m) ? "الإشعارات مقفولة، دي تجربة بس." : "كده هيجيلك إشعار بنغمة عادية.");
        }

        /** The trades the user started from the page, so the background check can alarm on them. */
        /** Writes a backup file the user keeps even if the app is uninstalled (Downloads on API 29+,
         *  the app's own folder before that). Returns a short Arabic message for the page. */
        @JavascriptInterface
        public String saveBackup(String json) {
            if (!onSite || json == null || json.length() < 2) return "";
            String name = "egx-signals-backup-" + new java.text.SimpleDateFormat("yyyy-MM-dd-HHmm", Locale.US)
                    .format(new java.util.Date()) + ".json";
            try {
                if (Build.VERSION.SDK_INT >= 29) {
                    android.content.ContentValues v = new android.content.ContentValues();
                    v.put(android.provider.MediaStore.Downloads.DISPLAY_NAME, name);
                    v.put(android.provider.MediaStore.Downloads.MIME_TYPE, "application/json");
                    v.put(android.provider.MediaStore.Downloads.RELATIVE_PATH, android.os.Environment.DIRECTORY_DOWNLOADS);
                    android.net.Uri u = ctx.getContentResolver().insert(
                            android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
                    if (u == null) return "";
                    try (java.io.OutputStream o = ctx.getContentResolver().openOutputStream(u)) {
                        o.write(json.getBytes(StandardCharsets.UTF_8));
                    }
                    rememberBackup(name);
                    return "اتحفظت في مجلد التنزيلات: " + name;
                }
                java.io.File f = new java.io.File(ctx.getExternalFilesDir(null), name);
                try (java.io.FileOutputStream o = new java.io.FileOutputStream(f)) {
                    o.write(json.getBytes(StandardCharsets.UTF_8));
                }
                rememberBackup(name);
                return "اتحفظت في: " + f.getAbsolutePath();
            } catch (Exception e) {
                Log.w(Notifier.TAG, "backup: " + e);
                return "";
            }
        }

        private void rememberBackup(String name) {
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit()
                    .putLong("backup_ms", System.currentTimeMillis()).putString("backup_name", name).apply();
        }

        /** The newest backup this app wrote, so the page can restore without the user hunting for a file. */
        @JavascriptInterface
        public String lastBackup() {
            if (!onSite) return "";
            try {
                if (Build.VERSION.SDK_INT >= 29) {
                    String n = ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).getString("backup_name", "");
                    if (n.isEmpty()) return "";
                    android.database.Cursor c = ctx.getContentResolver().query(
                            android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                            new String[]{android.provider.MediaStore.Downloads._ID},
                            android.provider.MediaStore.Downloads.DISPLAY_NAME + "=?", new String[]{n}, null);
                    if (c == null) return "";
                    try {
                        if (!c.moveToFirst()) return "";
                        android.net.Uri u = android.content.ContentUris.withAppendedId(
                                android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, c.getLong(0));
                        try (java.io.InputStream in = ctx.getContentResolver().openInputStream(u)) {
                            return readAll(in);
                        }
                    } finally {
                        c.close();
                    }
                }
                java.io.File dir = ctx.getExternalFilesDir(null);
                java.io.File[] fs = dir == null ? null : dir.listFiles();
                java.io.File best = null;
                for (java.io.File f : fs == null ? new java.io.File[0] : fs) {
                    if (f.getName().startsWith("egx-signals-backup") && (best == null || f.lastModified() > best.lastModified())) best = f;
                }
                if (best == null) return "";
                try (java.io.InputStream in = new java.io.FileInputStream(best)) {
                    return readAll(in);
                }
            } catch (Exception e) {
                Log.w(Notifier.TAG, "read backup: " + e);
                return "";
            }
        }

        private static String readAll(java.io.InputStream in) throws java.io.IOException {
            java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
            byte[] b = new byte[8192];
            int n;
            while ((n = in.read(b)) > 0) {
                o.write(b, 0, n);
                if (o.size() > 8 * 1024 * 1024) break;
            }
            return new String(o.toByteArray(), StandardCharsets.UTF_8);
        }

        /** When the last backup was written (ms), 0 if never. */
        @JavascriptInterface
        public double backupAge() {
            long t = ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).getLong("backup_ms", 0);
            return t == 0 ? 0 : System.currentTimeMillis() - t;
        }

        @JavascriptInterface
        public void setTrades(String json) {
            if (!onSite) return;
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("my_trades", json).apply();
        }

        /** 2.2.0: every trade you hold (with or without a stop) and the ones you closed lately, for نتيجة اليوم. */
        @JavascriptInterface
        public void setDay(String json) {
            if (!onSite) return;
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("my_day", json).apply();
            Notifier.armLive(ctx);
            Widget.draw(ctx, android.appwidget.AppWidgetManager.getInstance(ctx), Widget.ids(ctx));
            Notifier.armDay(ctx);
        }

        @JavascriptInterface
        public void setPriceAlerts(String json) {
            if (!onSite) return;
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("price_alerts", json).apply();
        }

        @JavascriptInterface
        public void setFavs(String json) {
            if (!onSite) return;
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("favs", json).apply();
        }

        @JavascriptInterface
        public void setCapital(String v) {
            if (!onSite) return;
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("capital", v).apply();
        }
    }
}
