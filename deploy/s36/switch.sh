#!/bin/sh
# s36: the switch. New binary, the clients file of users, accounts required.
# From its first change on, any failure runs rollback.sh.
# It runs only inside the unit s36-switch.service, so its life hangs on the
# host and not on a terminal, and systemd refuses a second run beside it.
# "switch.sh check" runs every check and stops before the first change.
set -eu
trap '' HUP
d=/root/s36-deploy
unit=hades-daemon
conf=/etc/hades/daemon.conf
clients=/etc/hades/mcp-clients.yaml
staged=/etc/hades/mcp-clients.s36.yaml
what=switch
# The launcher gives each run an id, and both marks of the run carry it.
id=${2:-none}
changed=0
done_ok=0
said=0
finish() {
  code=$?
  # From here on nothing may end this script early: not a command that fails,
  # such as a message on a full disk, and not a second signal.
  set +e
  trap '' INT TERM
  trap - EXIT
  if [ "$changed" -eq 1 ] && [ "$done_ok" -eq 0 ]; then
    echo "the switch did not finish (exit $code). Running the rollback."
    if /bin/sh "$d/rollback.sh" "$id"; then
      code=2
    else
      echo "ROLLBACK FAILED. Run it again with: run.sh rollback"
      code=3
    fi
  elif [ "$changed" -eq 0 ] && [ "$code" -ne 0 ]; then
    [ "$said" -eq 1 ] || echo "nothing changed. The script stopped before its first change (exit $code)."
    code=1
  fi
  echo "S36 ENDED: $what $id exit $code"
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
no() { said=1; echo "nothing changed. $*"; exit 1; }
case "${1:-}" in
  run) ;;
  check) what=check ;;
  *) echo "S36 STARTED: switch $id"; no "Start the switch with: run.sh check, then run.sh switch" ;;
esac
echo "S36 STARTED: $what $id"
grep -q '/s36-switch\.service$' /proc/self/cgroup 2>/dev/null || no "Start the switch with: run.sh check, then run.sh switch"
for f in /usr/local/bin/hades.s36 "$staged" "$d/DEPLOY_REV" "$d/NEW_REV" "$d/BUILT" "$d/hades.s36.sha256" "$d/rollback.sh" /etc/hades/users; do
  [ -e "$f" ] || no "Missing: $f"
done
# A rollback copy that differs from the live file would put back something
# other than what runs now.
for f in /usr/local/bin/hades "$conf" "$clients" /opt/hades/REVISION; do
  [ -e "$f.pre-s36" ] || no "Missing: $f.pre-s36"
  cmp -s "$f" "$f.pre-s36" || no "The live file differs from its rollback copy: $f"
done
if grep -qE '^(HADES_MCP_USERS_DIR|HADES_MCP_REQUIRE_ACCOUNTS)=' "$conf"; then
  no "The settings file already holds an accounts key."
fi
key() { grep -cE "^[[:space:]]*(-[[:space:]]+)?$1:" "$staged" || true; }
users=$(key name)
if [ -z "$users" ] || [ "$users" -eq 0 ] || [ "$users" != "$(key arango_user)" ]; then
  no "The staged clients file must hold users only."
fi
# The staged binary is the one that was built from the commit to deploy. The
# build wrote its commit and its checksum on one line, as its last command.
# So a commit that was replaced after the build does not pass with the build
# of the commit before it.
deploy=$(cat "$d/DEPLOY_REV")
[ "${#deploy}" -eq 40 ] || no "DEPLOY_REV does not hold 40 hex digits."
read -r built_rev built_sum < "$d/BUILT" || no "The record of the build cannot be read."
[ "$built_rev" = "$deploy" ] || no "The staged binary was built from another commit than the commit to deploy."
[ "$built_sum  /usr/local/bin/hades.s36" = "$(cat "$d/hades.s36.sha256")" ] || no "The checksum file is not the one of that build."
sha256sum -c --status "$d/hades.s36.sha256" || no "The staged binary is not the one Task D3 built."
new=$(cat "$d/NEW_REV")
case "$deploy" in
  "$new"?*) [ "${#new}" -ge 7 ] || no "NEW_REV is too short." ;;
  *) no "NEW_REV is not the short form of the commit to deploy." ;;
esac
# A restart ends a running ingest. pgrep exits 1 when it finds none. Any other
# exit is a failed look and not a "none".
busy=0
pgrep -u hades -f ' ingest' >/dev/null || busy=$?
case "$busy" in
  1) ;;
  0) no "An ingest is running. Wait for it, then start again." ;;
  *) no "pgrep failed (exit $busy), so a running ingest is not ruled out." ;;
esac
before=$(systemctl show -p InvocationID --value "$unit")
[ "$(systemctl is-active "$unit" 2>/dev/null || true)" = active ] || no "The daemon is not active. The switch starts from a daemon that runs."
# The journal of the start "$1" holds both listener lines, the MCP endpoint
# and the Unix socket.
logged() {
  log=$(journalctl _SYSTEMD_INVOCATION_ID="$1" -o cat 2>/dev/null)
  case "$log" in *'mcp endpoint listening'*) ;; *) return 1 ;; esac
  case "$log" in *'daemon listening'*) return 0 ;; esac
  return 1
}
# The wait after the restart is this same read, from inside this unit. Try it
# now, on the daemon that runs. A unit that cannot read the journal would roll
# back a good switch.
logged "$before" || no "This unit cannot read both listener lines of the daemon that runs. The switch waits on that read. Task D1 step 3 reads the same lines."
if [ "$what" = check ]; then
  echo "check passed. Nothing changed."
  exit 0
fi
# The daemon listens when a start other than "$1" is active and has logged both
# of its listeners. A line of the start before the restart proves nothing about
# this one.
listening() {
  inv=$(systemctl show -p InvocationID --value "$unit" 2>/dev/null)
  [ -n "$inv" ] || return 1
  [ "$inv" != "$1" ] || return 1
  [ "$(systemctl is-active "$unit" 2>/dev/null)" = active ] || return 1
  logged "$inv"
}
changed=1
# The binary goes in before the clients file, so the old binary never meets
# the users' clients file.
install -o root -g root -m 0755 /usr/local/bin/hades.s36 /usr/local/bin/hades
install -o root -g hades -m 0640 "$staged" "$clients"
printf '\nHADES_MCP_USERS_DIR=/etc/hades/users\nHADES_MCP_REQUIRE_ACCOUNTS=true\n' >> "$conf"
restorecon /usr/local/bin/hades "$clients" "$conf"
cp "$d/NEW_REV" /opt/hades/REVISION
systemctl reset-failed "$unit" 2>/dev/null || true
systemctl restart "$unit"
i=0
while [ "$i" -lt 60 ]; do
  if listening "$before"; then
    done_ok=1
    # The switch is done. A message that fails must not turn it into a failure.
    set +e
    systemctl is-active "$unit"
    cat /opt/hades/REVISION
    echo "switched: the daemon listens"
    exit 0
  fi
  # Three failed starts and systemd gives up. There is nothing left to wait for.
  [ "$(systemctl is-failed "$unit" 2>/dev/null || true)" = failed ] && break
  i=$((i + 1))
  sleep 1
done
echo "the daemon is not listening. Its last lines:"
journalctl -u "$unit" -n 20 -o cat 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' || true
exit 1
