package app.egxsignals;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.util.Log;

/** After a restart or an app update: run one check right away, which re-schedules every future alarm (the 15-minute
 *  job is persisted, but would otherwise wait up to 15 minutes before it re-arms the 09:55 alarm). */
public class BootReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context context, Intent intent) {
        String a = intent == null ? null : intent.getAction();
        if (!Intent.ACTION_BOOT_COMPLETED.equals(a) && !Intent.ACTION_MY_PACKAGE_REPLACED.equals(a)) return;
        final Context app = context.getApplicationContext();
        final PendingResult pr = goAsync();
        new Thread(() -> {
            try {
                Notifier.checkAndNotify(app);
                Notifier.recordCheck(app, true, null);
            } catch (Exception e) {
                Log.w(Notifier.TAG, "boot check failed: " + e);
                Notifier.recordCheck(app, false, String.valueOf(e));
            } finally {
                pr.finish();
            }
        }).start();
    }
}
