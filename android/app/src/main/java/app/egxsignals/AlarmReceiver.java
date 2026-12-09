package app.egxsignals;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** Fires at a scheduled time (e.g. 09:55 before the open) and rings the trade alarm. */
public class AlarmReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context context, Intent intent) {
        String id = intent.getStringExtra("id");
        if (id == null) return;
        Notifier.ringOnce(context.getApplicationContext(), id, intent.getStringExtra("title"), intent.getStringExtra("body"));
    }
}
