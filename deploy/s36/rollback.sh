#!/bin/sh
# s36: put the daemon back as it was before the switch. Safe to run twice.
# It runs only inside the unit s36-switch.service. systemd holds one unit of a
# name, so it never runs beside the switch or beside a second rollback, and no
# terminal can end it.
# There is no "set -e": a message that fails must not stop the restore.
set -u
trap '' HUP INT TERM
# The launcher gives each run an id, and both marks of the run carry it.
id=${1:-none}
unit=hades-daemon
clients=/etc/hades/mcp-clients.yaml
staged=/etc/hades/mcp-clients.s36.yaml
# The clients file goes back first and the binary after it, and the restore
# stops at the first file that fails. So the old binary never starts with the
# users' clients file.
files="$clients /etc/hades/daemon.conf /usr/local/bin/hades /opt/hades/REVISION"
end() { echo "S36 ENDED: rollback $id exit $1"; exit "$1"; }
echo "S36 STARTED: rollback $id"
grep -q '/s36-switch\.service$' /proc/self/cgroup 2>/dev/null || {
  echo "nothing changed. Start the rollback with: run.sh rollback"
  end 1
}
for f in $files; do
  [ -e "$f.pre-s36" ] || { echo "ROLLBACK INCOMPLETE: missing $f.pre-s36. Nothing was restored."; end 1; }
done
# Keep the users' entries, for a second try or for hades user remove. This
# copy is a convenience, so a failure here only warns. It must never stand
# between a daemon that is down and its restore.
if grep -qE '^[[:space:]]*(-[[:space:]]+)?arango_user:' "$clients" 2>/dev/null; then
  cp -a "$clients" "$staged.s36-tmp" && mv -f "$staged.s36-tmp" "$staged" || {
    rm -f "$staged.s36-tmp"
    echo "WARNING: the users' clients file could not be kept. The staged file is as it was. The restore goes on."
  }
fi
# Copy beside, then rename. A rename swaps the file in one step, so the live
# file is never missing and never half written.
for f in $files; do
  cp -a "$f.pre-s36" "$f.s36-tmp" && mv -f "$f.s36-tmp" "$f" || {
    rm -f "$f.s36-tmp"
    echo "NOT RESTORED: $f"
    echo "ROLLBACK INCOMPLETE: that file and each one after it in this order is as it was: $files"
    echo "The daemon was not restarted. Its state: $(systemctl is-active "$unit" 2>/dev/null)"
    end 1
  }
done
restorecon $files || echo "WARNING: restorecon failed. Check the labels with ls -Z."
# The daemon listens when a start other than "$1" is active and has logged both
# of its listeners, the MCP endpoint and the Unix socket. A line of the start
# before the restart proves nothing about this one.
listening() {
  inv=$(systemctl show -p InvocationID --value "$unit" 2>/dev/null)
  [ -n "$inv" ] || return 1
  [ "$inv" != "$1" ] || return 1
  [ "$(systemctl is-active "$unit" 2>/dev/null)" = active ] || return 1
  log=$(journalctl _SYSTEMD_INVOCATION_ID="$inv" -o cat 2>/dev/null)
  case "$log" in *'mcp endpoint listening'*) ;; *) return 1 ;; esac
  case "$log" in *'daemon listening'*) return 0 ;; esac
  return 1
}
# A read that works and gives no id is an answer too: the unit had no start. A
# read that fails is none, and then the start before the restart is not known.
known=1
restarted=1
before=$(systemctl show -p InvocationID --value "$unit" 2>/dev/null) || known=0
# The unit allows three starts in five minutes. A daemon that used them up is
# refused every further start until the count is cleared.
systemctl reset-failed "$unit" 2>/dev/null
systemctl restart "$unit" || { restarted=0; echo "WARNING: the restart command failed"; }
i=0
# With neither of the two, the daemon that a later read shows can be the one from
# before the restart, which still runs the switched files. No later read can tell
# the two apart, so no answer can count, and waiting for one is of no use.
if [ "$known" -eq 0 ] && [ "$restarted" -eq 0 ]; then
  echo "The start before the restart could not be read, so an old start cannot be told from a new one."
  i=60
fi
while [ "$i" -lt 60 ]; do
  if listening "$before"; then
    systemctl is-active "$unit"
    cat /opt/hades/REVISION
    echo "rolled back: the daemon listens"
    end 0
  fi
  [ "$(systemctl is-failed "$unit" 2>/dev/null)" = failed ] && break
  i=$((i + 1))
  sleep 1
done
echo "ROLLBACK INCOMPLETE: the files are restored, and the daemon is not listening. Its last lines:"
journalctl -u "$unit" -n 20 -o cat 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g'
end 1
