#!/usr/bin/env bash
# Clone, then: bash run_robustness.sh. The worker survives SSH disconnection.
set -Eeuo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime="$repo/.robustness"
mkdir -p "$runtime"
# Keep runtime private to this checkout and outside Git without changing global ignore settings.
printf '*\n' > "$runtime/.gitignore"
command -v setsid >/dev/null || { echo '[FAILED] Linux setsid (util-linux) is required.' >&2; exit 1; }
command -v flock >/dev/null || { echo '[FAILED] Linux flock (util-linux) is required.' >&2; exit 1; }
active() {
  [[ -f "$runtime/worker.pid" ]] || return 1
  read -r pid started < "$runtime/worker.pid"
  [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
  [[ $(awk '{print $22}' "/proc/$pid/stat") == "$started" ]] || return 1
  [[ $(awk '{print $3}' "/proc/$pid/stat") != Z ]]
}
if [[ ${1:-} == --worker ]]; then
  exec 9>"$runtime/run.lock"
  flock -n 9 || exit 75
  printf '%s %s\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" > "$runtime/worker.pid"
  rm -f -- "$runtime/exit-code"
  child=''
  stop_child() { [[ -z "$child" ]] || kill -TERM -- "-$child" 2>/dev/null || true; }
  trap stop_child TERM INT
  set +e
  setsid bash "$repo/scripts/robustness/bootstrap.sh" &
  child=$!
  wait "$child"
  code=$?
  # A signal may interrupt wait before the child has saved its checkpoint.
  if kill -0 "$child" 2>/dev/null; then wait "$child"; code=$?; fi
  printf '%s\n' "$code" > "$runtime/exit-code.pending"
  mv -- "$runtime/exit-code.pending" "$runtime/exit-code"
  if [[ "$code" != 0 ]]; then
    printf '\033[31;1m[FAILED/STOPPED]\033[0m exit=%s; details: %s/console.log; rerun the same command to resume.\n' "$code" "$runtime"
  fi
  exit "$code"
fi
if [[ ${1:-} == --status ]]; then
  if active; then printf '[RUNNING] worker PID %s\n' "$pid"; else printf '[NOT RUNNING]\n'; fi
  [[ ! -f "$runtime/status.json" ]] || cat "$runtime/status.json"
  [[ ! -f "$runtime/exit-code" ]] || printf '\n[EXIT] %s\n' "$(cat "$runtime/exit-code")"
  exit 0
fi
if [[ ${1:-} == --stop ]]; then
  if active; then
    kill -TERM "$pid"
    echo '[STOP REQUESTED] Waiting for the current update/checkpoint; use --status to inspect.'
  else echo '[NOT RUNNING]'; fi
  exit 0
fi
if [[ $# != 0 ]]; then echo 'Usage: bash run_robustness.sh [--status|--stop]' >&2; exit 2; fi
tail_pid=""
trap '[[ -z "$tail_pid" ]] || kill "$tail_pid" 2>/dev/null || true; exit 0' INT TERM HUP
if ! active; then
  printf '\033[36;1m[START]\033[0m Starting/resuming background experiment; log: %s/console.log\n' "$runtime"
  nohup bash "$repo/run_robustness.sh" --worker >> "$runtime/console.log" 2>&1 < /dev/null &
  launch_pid=$!
  for ((i=0; i<30; i++)); do
    if active; then break; fi
    kill -0 "$launch_pid" 2>/dev/null || break
    sleep .2
  done
fi
printf '\033[33;1m[TRACK]\033[0m Ctrl-C detaches the log; training keeps running. Re-run to reconnect.\n'
tail -n 35 -F "$runtime/console.log" &
tail_pid=$!
while active; do sleep 2; done
kill "$tail_pid" 2>/dev/null || true
wait "$tail_pid" 2>/dev/null || true
code=1
[[ ! -f "$runtime/exit-code" ]] || code=$(cat "$runtime/exit-code")
printf '\033[36;1m[FINISHED]\033[0m exit=%s\n' "$code"
[[ ! -f "$runtime/report.html" ]] || printf '[REPORT] %s/report.html\n' "$runtime"
[[ ! -f "$runtime/results-bundle.tar.gz" ]] || printf '[BUNDLE] %s/results-bundle.tar.gz\n' "$runtime"
exit "$code"
