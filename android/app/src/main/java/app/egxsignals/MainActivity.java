package app.egxsignals;

import android.Manifest;
import android.app.Activity;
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
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

/** Thin native shell: shows the GitHub Pages app (so UI updates need no reinstall) and schedules the background check. */
public class MainActivity extends Activity {
    static final String SITE = "https://ziadjksi-creator.github.io/egx-signals/";
    private WebView web;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        Notifier.ensureChannel(this);
        scheduleJob(this);
        if (Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 1);
        }
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        web.addJavascriptInterface(new Bridge(getApplicationContext()), "AndroidApp");
        web.setWebViewClient(new WebViewClient() {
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
        setContentView(web);
        if (state != null) web.restoreState(state);
        else web.loadUrl(SITE);
        maybeSelfTest(getIntent());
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
        web.saveState(out);
    }

    @Override
    public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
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

        Bridge(Context c) {
            ctx = c;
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
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putBoolean("alarm", on).apply();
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
            Notifier.ringOnce(ctx, "test:" + System.currentTimeMillis(), "تجربة المنبه", "ده صوت المنبه اللي هيرن مع كل صفقة.");
        }

        @JavascriptInterface
        public void setCapital(String v) {
            ctx.getSharedPreferences(Notifier.PREFS, Context.MODE_PRIVATE).edit().putString("capital", v).apply();
        }
    }
}
