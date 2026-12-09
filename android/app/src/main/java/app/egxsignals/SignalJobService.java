package app.egxsignals;

import android.app.job.JobParameters;
import android.app.job.JobService;
import android.util.Log;

/** Runs every ~15 minutes (Android's minimum), even when the app is closed. */
public class SignalJobService extends JobService {
    static final int JOB_ID = 4242;

    @Override
    public boolean onStartJob(final JobParameters params) {
        new Thread(() -> {
            try {
                Notifier.checkAndNotify(getApplicationContext());
                Notifier.recordCheck(getApplicationContext(), true, null);
            } catch (Exception e) {
                Log.w(Notifier.TAG, "check failed: " + e);
                Notifier.recordCheck(getApplicationContext(), false, String.valueOf(e));
            }
            jobFinished(params, false);
        }).start();
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        return true;
    }
}
