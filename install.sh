#!/bin/sh
# Install these apps into Dreamer: all of them, or the ones named.
#
#   sh install.sh               every app
#   sh install.sh fx fx-news    only these
#   sh install.sh --yes         without being asked (where there is no terminal)
#
# Piped from the web it does the same:
#   curl -fsSL https://raw.githubusercontent.com/probablyrobot/dreamer-demo-apps/main/install.sh | sh -s -- fx
# (while the repository is private, run it from a checkout instead)
#
# Needs Dreamer 0.19 or later, which installs apps from a git repository.
# Dreamer lists what each app asks for and what it runs, and asks before
# it installs anything.
set -eu

# The address this repository is fetched from; DREAMER_APPS_REPO gives another
# (a fork, or `file://` and a checkout's path).
repo="${DREAMER_APPS_REPO:-https://github.com/probablyrobot/dreamer-demo-apps}"

command -v dream >/dev/null 2>&1 || {
  echo "install.sh: Dreamer is not installed: see https://github.com/probablyrobot/dreamer" >&2
  exit 1
}

# Names become --app NAME; options (--yes) pass through. No name: every app.
named=0
for arg; do
  case $arg in
    -*) set -- "$@" "$arg" ;;
    *) set -- "$@" --app "$arg"; named=1 ;;
  esac
  shift
done
[ "$named" -eq 1 ] || set -- --all "$@"

# Dreamer asks its question on the terminal even when this script is piped in.
if [ ! -t 0 ] && (: </dev/tty) 2>/dev/null; then
  exec dream app install "$repo" "$@" </dev/tty
fi
exec dream app install "$repo" "$@"
