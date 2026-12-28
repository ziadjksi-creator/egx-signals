#!/usr/bin/env bash
# Runs inside the emulator job: install, launch, force the background job, collect evidence in smoke/.
# The verdict is written to smoke/summary.txt. It fails the step (exit 3) only when the app never answered at all
# (on 2026-12-22 the API 34 emulator vanished mid-run: "device not found"), so the workflow's retry gets its turn.
APK="${1:-app-release.apk}"
OUT=smoke
PKG=app.egxsignals
mkdir -p "$OUT"
# 2.40.8: every adb call has a time limit. On 2026-12-21 the API 33/34 runs hung inside this script until the
# 35-minute job limit killed them, so the retry never ran and the old results stayed in test-results/.
A() { timeout "${ADB_T:-90}" adb "$@"; }
SHOT() {   # a screenshot; one more try if the first comes back empty (slow emulators draw late)
  A exec-out screencap -p > "$1"; [ -s "$1" ] || { sleep 10; A exec-out screencap -p > "$1"; }
}
timeout 300 adb wait-for-device || echo "adb wait-for-device timed out" > "$OUT/wait.txt"
ADB_T=240 A install -r -g "$APK" > "$OUT/install.txt" 2>&1
A logcat -c
A shell am start -W -n "$PKG/.MainActivity" > "$OUT/start.txt" 2>&1
sleep 35
SHOT "$OUT/screen.png"
A shell cmd jobscheduler run -f "$PKG" 4242 > "$OUT/job.txt" 2>&1
sleep 25
# a plain `am start` only brings the running app to front; --activity-single-top delivers the extra (onNewIntent)
A shell am start --activity-single-top -n "$PKG/.MainActivity" --ez egx_selftest true >> "$OUT/start.txt" 2>&1
sleep 8
if ! A logcat -d | grep -q "selftest"; then   # fallback: cold start (onCreate)
  A shell am start -S -n "$PKG/.MainActivity" --ez egx_selftest true >> "$OUT/start.txt" 2>&1
fi
sleep 35   # the self-test schedules an alarm 20 s ahead: wait for AlarmReceiver to ring it
A shell dumpsys notification --noredact > "$OUT/notif_all.txt" 2>&1
grep -A6 "pkg=$PKG" "$OUT/notif_all.txt" > "$OUT/notifications.txt" || true
rm -f "$OUT/notif_all.txt"
A shell cmd statusbar expand-notifications
sleep 3
SHOT "$OUT/screen_notifications.png"
A shell cmd statusbar collapse
A pull "/sdcard/Android/data/$PKG/files/widget.png" "$OUT/widget.png" > /dev/null 2>&1 || echo "no widget picture" >> "$OUT/start.txt"
# 2.81.0: the page itself inside the app (the first picture is often taken before the emulator has a network), at the top and scrolled
A shell am start -S -n "$PKG/.MainActivity" >> "$OUT/start.txt" 2>&1
sleep 40
SHOT "$OUT/screen_page.png"
A shell input swipe 500 1500 500 500 400
sleep 3
SHOT "$OUT/screen_scrolled.png"
A logcat -d > "$OUT/logcat_all.txt"
grep -E " EGX|AndroidRuntime|FATAL EXCEPTION|Process: $PKG" "$OUT/logcat_all.txt" | tail -160 > "$OUT/logcat.txt" || true
grep -A3 "FATAL EXCEPTION" "$OUT/logcat_all.txt" | grep -q "Process: $PKG" && CRASH=yes || CRASH=no
rm -f "$OUT/logcat_all.txt"
PID=$(A shell pidof "$PKG" | tr -d '\r')
{
  echo "run_at=$(date -u +%Y-%m-%dT%H:%MZ)"
  grep -q "Success" "$OUT/install.txt" && echo "install=ok" || echo "install=fail"
  echo "running_pid=${PID:-none}"
  echo "crash=$CRASH"
  grep -q "job scheduled: 1" "$OUT/logcat.txt" && echo "job_scheduled=yes" || echo "job_scheduled=not-seen"
  grep -q "checked v" "$OUT/logcat.txt" && echo "background_check=ran" || echo "background_check=not-seen"
  grep "checked v" "$OUT/logcat.txt" | tail -1
  grep -q "selftest" "$OUT/logcat.txt" && grep -o "selftest rung.*" "$OUT/logcat.txt" | head -2 || echo "selftest=not-seen"
  grep -q "alarm selftest:fire" "$OUT/logcat.txt" && echo "alarm_receiver=fired" || echo "alarm_receiver=not-seen"
  [ -s "$OUT/screen.png" ] && echo "screen=ok" || echo "screen=empty"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
if [ -z "$PID" ] && ! grep -q "selftest" "$OUT/logcat.txt"; then
  echo "the app never answered (device lost?): failing so the retry runs"
  exit 3
fi
exit 0
