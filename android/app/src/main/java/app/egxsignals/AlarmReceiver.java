package app.egxsignals;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** Fires at a scheduled time (e.g. 09:55 before the open) and rings the trade alarm. */
public class AlarmReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context context, Intent intent) {
        if ("app.egxsignals.DAY".equals(intent.getAction()) || "app.egxsignals.LIVE".equals(intent.getAction())) {   // 2.2.0 the day's result, 2.3.0 the live look: fetch the prices
            final Context app = context.getApplicationContext();
            final PendingResult pr = goAsync();
            new Thread(() -> {
                try {
                    Notifier.checkAndNotify(app);
                    Notifier.recordCheck(app, true, null);
                } catch (Exception e) {
                    Notifier.recordCheck(app, false, String.valueOf(e));
                } finally {
                    pr.finish();
                }
            }).start();
            return;
        }
        String id = intent.getStringExtra("id");
        if (id == null) return;
        Notifier.ringOnce(context.getApplicationContext(), id, intent.getStringExtra("title"), intent.getStringExtra("body"));
    }
}
