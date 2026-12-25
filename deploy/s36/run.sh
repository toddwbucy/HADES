#!/bin/sh
# s36: start the switch, its check or the rollback as the unit
# s36-switch.service, wait for it, and show how it ended. "status" starts
# nothing. The unit is a child of systemd and not of this terminal, so a
# dropped session ends this script only. systemd holds one unit of a name, so
# a start beside a running one is refused.
# Each run gets an id. The id goes into a record file and into both marks of
# the run. Only an ending with that id counts, so the ending of an older run
# is never taken for the ending of this one.
set -u
u=s36-switch.service
d=/root/s36-deploy
rec=$d/last-run
what=${1:-}
id=
case "$what" in
  check|switch|rollback|status) ;;
  *) echo "usage: run.sh check|switch|rollback|status" >&2; exit 64 ;;
esac
if [ "$what" != status ]; then
  case "$(systemctl is-active "$u" 2>/dev/null)" in
    inactive|failed|unknown) ;;
    *) echo "REFUSED: a run is going, or its state cannot be read. Nothing was started. Wait for it with: run.sh status"; exit 1 ;;
  esac
  id="$(date +%Y%m%d-%H%M%S)-$$"
  if ! { echo "$id $what" > "$rec.tmp" && mv -f "$rec.tmp" "$rec"; }; then
    rm -f "$rec.tmp"
    if [ "$what" != rollback ]; then
      echo "REFUSED: the record of the run could not be written. Nothing was started."
      exit 1
    fi
    # A rollback goes on without its record. The record of the run before
    # goes, so that "status" cannot take that run for this one.
    rm -f "$rec"
    echo "WARNING: the record of this run could not be written. Stay in this session until its RESULT line."
  fi
  case "$what" in
    check) set -- /bin/sh "$d/switch.sh" check "$id" ;;
    switch) set -- /bin/sh "$d/switch.sh" run "$id" ;;
    rollback) set -- /bin/sh "$d/rollback.sh" "$id" ;;
  esac
  echo "run id: $id"
  # A unit that failed and is still loaded would block the name.
  systemctl reset-failed "$u" 2>/dev/null
  systemd-run --unit="$u" --collect -p TimeoutStopSec=300 "$@" || {
    echo "REFUSED: systemd did not start the unit for run $id. Look with: run.sh status"
    exit 1
  }
fi
while :; do
  case "$(systemctl is-active "$u" 2>/dev/null)" in
    active|activating|deactivating|reloading) sleep 2 ;;
    inactive|failed|unknown) break ;;
    *) echo "CANNOT TELL whether a run is going: systemctl gave no state. Ask again with: run.sh status"; exit 2 ;;
  esac
done
if [ "$what" = status ]; then
  # "status" asks about the last run that was started, from the record file.
  [ -r "$rec" ] && read -r id what < "$rec" || id=
  case "$id" in *[!0-9-]*) id= ;; esac
  case "$what" in check|switch|rollback) ;; *) id= ;; esac
  [ -n "$id" ] || { echo "RESULT: NO RECORD of a run"; exit 1; }
fi
ending() { journalctl -u "$u" -o cat -n 400 2>/dev/null | grep -E "^S36 ENDED: $what $id exit [0-9]+\$" | tail -n 1; }
# The last lines of a run can reach the journal a moment after the unit ends.
n=0
last=$(ending)
while [ -z "$last" ] && [ "$n" -lt 5 ]; do
  sleep 1
  n=$((n + 1))
  last=$(ending)
done
# Show the lines of this run only, from its first mark on.
journalctl -u "$u" -o cat -n 400 2>/dev/null | sed -n "/^S36 STARTED: $what $id\$/,\$p" | tail -n 60 | sed 's/\x1b\[[0-9;]*m//g'
if [ -n "$last" ]; then
  echo "RESULT: $last"
else
  echo "RESULT: NO ENDING for this run: $what $id"
fi
case "$last" in *" exit 0") exit 0 ;; esac
exit 1
