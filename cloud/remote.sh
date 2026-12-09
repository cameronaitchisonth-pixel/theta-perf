#!/usr/bin/env bash
# Local side of a cloud run: ship this working tree to a GPU box, start cloud/pod_bench.sh there, check on it, and
# copy the results back. The box only needs sshd: files go through tar over the ssh connection (no scp/sftp/rsync).
#
#   cloud/remote.sh push   root@HOST PORT        # copy tracked + untracked (not ignored) files to /workspace/theta-perf
#   cloud/remote.sh start  root@HOST PORT        # run pod_bench.sh detached; safe to disconnect afterwards
#   cloud/remote.sh status root@HOST PORT        # status line and the end of the log
#   cloud/remote.sh fetch  root@HOST PORT [DIR]  # copy the pod's results/ into DIR (default: pod-results/), to review
#                                                # before copying the new files into results/
#
# On Runpod, HOST and PORT are the pod's public IP and the external port mapped to 22/tcp. SSH_KEY selects the key
# (default ~/.ssh/id_ed25519). Host keys go to cloud/.known_hosts, not ~/.ssh/known_hosts: cloud IP:port pairs get
# reused by other machines, which would otherwise trip host-key mismatches later.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 3 ] || { sed -n '2,13p' "$0"; exit 2; }
cmd=$1 target=$2 port=$3
REMOTE=/workspace/theta-perf
SSH=(ssh -p "$port" -i "${SSH_KEY:-$HOME/.ssh/id_ed25519}" -o IdentitiesOnly=yes -o ServerAliveInterval=30
     -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=cloud/.known_hosts "$target")

case $cmd in
  push)
    rev=$(git describe --always --dirty)
    git ls-files -co --exclude-standard -z | tar --null -T - -czf - \
      | "${SSH[@]}" "mkdir -p $REMOTE && tar xzf - --no-same-owner -C $REMOTE && echo $rev > $REMOTE/SOURCE_REV && chmod +x $REMOTE/*.sh $REMOTE/cloud/*.sh"
    echo "pushed $rev to $target:$REMOTE"
    ;;
  start)
    "${SSH[@]}" "cd $REMOTE && rm -f results/.pod_status && (nohup ./cloud/pod_bench.sh >/dev/null 2>&1 &) && sleep 2 && cat results/.pod_status"
    ;;
  status)
    "${SSH[@]}" "cd $REMOTE && cat results/.pod_status; tail -n ${LINES:-25} results/log_pod_*.txt"
    ;;
  fetch)
    dir=${4:-pod-results}
    mkdir -p "$dir"
    "${SSH[@]}" "tar czf - -C $REMOTE --exclude=results/traces results SOURCE_REV" | tar xzf - -C "$dir"
    echo "fetched into $dir/:"; ls "$dir/results"
    ;;
  *) echo "unknown command: $cmd" >&2; exit 2 ;;
esac
