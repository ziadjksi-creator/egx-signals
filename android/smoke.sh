#!/usr/bin/env bash
# Runs inside the emulator job: install, launch, force the background job, collect evidence in smoke/.
# Never fails the step; the verdict is written to smoke/summary.txt.
APK="${1:-app-release.apk}"
OUT=smoke
PKG=app.egxsignals
mkdir -p "$OUT"
adb wait-for-device
adb install -r -g "$APK" > "$OUT/install.txt" 2>&1
adb logcat -c
adb shell am start -W -n "$PKG/.MainActivity" > "$OUT/start.txt" 2>&1
sleep 35
adb exec-out screencap -p > "$OUT/screen.png"
adb shell cmd jobscheduler run -f "$PKG" 4242 > "$OUT/job.txt" 2>&1
sleep 25
# a plain `am start` only brings the running app to front; --activity-single-top delivers the extra (onNewIntent)
adb shell am start --activity-single-top -n "$PKG/.MainActivity" --ez egx_selftest true >> "$OUT/start.txt" 2>&1
sleep 8
if ! adb logcat -d | grep -q "selftest"; then   # fallback: cold start (onCreate)
  adb shell am start -S -n "$PKG/.MainActivity" --ez egx_selftest true >> "$OUT/start.txt" 2>&1
fi
sleep 35   # the self-test schedules an alarm 20 s ahead: wait for AlarmReceiver to ring it
adb shell dumpsys notification --noredact > "$OUT/notif_all.txt" 2>&1
grep -A6 "pkg=$PKG" "$OUT/notif_all.txt" > "$OUT/notifications.txt" || true
rm -f "$OUT/notif_all.txt"
adb shell cmd statusbar expand-notifications
sleep 3
adb exec-out screencap -p > "$OUT/screen_notifications.png"
adb shell cmd statusbar collapse
adb logcat -d > "$OUT/logcat_all.txt"
grep -E " EGX|AndroidRuntime|FATAL EXCEPTION|Process: $PKG" "$OUT/logcat_all.txt" | tail -160 > "$OUT/logcat.txt" || true
grep -A3 "FATAL EXCEPTION" "$OUT/logcat_all.txt" | grep -q "Process: $PKG" && CRASH=yes || CRASH=no
rm -f "$OUT/logcat_all.txt"
PID=$(adb shell pidof "$PKG" | tr -d '\r')
{
  grep -q "Success" "$OUT/install.txt" && echo "install=ok" || echo "install=fail"
  echo "running_pid=${PID:-none}"
  echo "crash=$CRASH"
  grep -q "job scheduled: 1" "$OUT/logcat.txt" && echo "job_scheduled=yes" || echo "job_scheduled=not-seen"
  grep -q "checked v" "$OUT/logcat.txt" && echo "background_check=ran" || echo "background_check=not-seen"
  grep "checked v" "$OUT/logcat.txt" | tail -1
  grep -q "selftest" "$OUT/logcat.txt" && grep -o "selftest.*" "$OUT/logcat.txt" | head -2 || echo "selftest=not-seen"
  grep -q "alarm selftest:fire" "$OUT/logcat.txt" && echo "alarm_receiver=fired" || echo "alarm_receiver=not-seen"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
exit 0
