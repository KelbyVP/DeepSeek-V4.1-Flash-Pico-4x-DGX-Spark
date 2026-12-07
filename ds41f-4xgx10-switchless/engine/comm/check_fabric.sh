#!/usr/bin/env bash
# Pre-flight four-rank RoCE fabric health and ring_test latency gate.
# Verifies all four ranks' ConnectX-7 links (200 Gb/s, MTU >= 9000, PCIe Gen5 x4)
# using device names and worker SSH targets read from FLEET (e.g. fleet/switched-4spark.conf),
# and optionally validates ring_test 1 MiB collective latencies stay near line rate.
set -u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FLEET_CONF=${FLEET:-$SCRIPT_DIR/../../fleet/switched-4spark.conf}
SYSFS_ROOT=${DSGB10_FABRIC_SYSFS:-/sys}

MAX_AR16_US=${DSGB10_MAX_AR16_US:-350}
MAX_AG_US=${DSGB10_MAX_AG_US:-350}
MAX_RS16_US=${DSGB10_MAX_RS16_US:-150}

RING_LOG=""
LINKS_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --fleet)
      FLEET_CONF=${2:-}
      shift 2
      ;;
    --ring-log)
      RING_LOG=${2:-}
      shift 2
      ;;
    --links-only)
      LINKS_ONLY=1
      shift
      ;;
    *)
      echo "usage: $0 [--fleet FILE] [--ring-log FILE] [--links-only]" >&2
      exit 2
      ;;
  esac
done

check_ring_log() {
  local log=$1
  if [ ! -r "$log" ]; then
    echo "fabric check failed: ring_test log not readable: $log" >&2
    return 1
  fi
  awk -v max_ar="$MAX_AR16_US" -v max_ag="$MAX_AG_US" -v max_rs="$MAX_RS16_US" '
    /^== latency/ { in_lat = 1; next }
    /^== / && in_lat { in_lat = 0 }
    in_lat && $1 == "1048576" {
      found = 1
      ar16 = $2 + 0
      ag   = $4 + 0
      rs16 = $5 + 0
      bad = 0
      if (ar16 <= 0 || ar16 > max_ar) {
        printf "fabric check failed: 1 MiB allreduce16 = %.2f us (limit %.0f us)\n", ar16, max_ar > "/dev/stderr"
        bad = 1
      }
      if (ag <= 0 || ag > max_ag) {
        printf "fabric check failed: 1 MiB allgather = %.2f us (limit %.0f us)\n", ag, max_ag > "/dev/stderr"
        bad = 1
      }
      if (rs16 <= 0 || rs16 > max_rs) {
        printf "fabric check failed: 1 MiB redscat16 = %.2f us (limit %.0f us)\n", rs16, max_rs > "/dev/stderr"
        bad = 1
      }
      if (!bad) {
        printf "ring_test 1 MiB ok: allreduce16=%.2f us allgather=%.2f us redscat16=%.2f us\n", ar16, ag, rs16
      }
      exit bad
    }
    END {
      if (!found) {
        print "fabric check failed: 1048576-byte latency row missing from ring_test log" > "/dev/stderr"
        exit 1
      }
    }
  ' "$log"
}

if [ -n "$RING_LOG" ]; then
  check_ring_log "$RING_LOG" || exit 1
  if [ "$LINKS_ONLY" -eq 0 ]; then
    exit 0
  fi
fi

# Resolve unique RoCE device names and worker SSH targets from FLEET_CONF.
DEVS=()
add_dev() {
  local d=$1 x
  [ -n "$d" ] || return 0
  for x in "${DEVS[@]+"${DEVS[@]}"}"; do
    [ "$x" = "$d" ] && return 0
  done
  DEVS+=("$d")
}

RANK1_TARGET=${WORKER:-}
RANK2_TARGET=${WORKER2:-}
RANK3_TARGET=${WORKER3:-}

if [ -r "$FLEET_CONF" ]; then
  while IFS='=' read -r k v; do
    k=$(printf '%s' "$k" | tr -d ' \t\r')
    v=$(printf '%s' "${v%%#*}" | tr -d ' \t\r')
    case "$k" in
      NEXT_DEV0|NEXT_DEV1|PREV_DEV0|PREV_DEV1) add_dev "$v" ;;
      RANK1_SSH) [ -z "$RANK1_TARGET" ] && RANK1_TARGET=$v ;;
      RANK2_SSH) [ -z "$RANK2_TARGET" ] && RANK2_TARGET=$v ;;
      RANK3_SSH) [ -z "$RANK3_TARGET" ] && RANK3_TARGET=$v ;;
    esac
  done <"$FLEET_CONF"
fi
if [ "${#DEVS[@]}" -eq 0 ]; then
  DEVS=(rocep1s0f1 roceP2p1s0f1)
fi
if [ -z "$RANK1_TARGET" ] || [ -z "$RANK2_TARGET" ] || [ -z "$RANK3_TARGET" ]; then
  echo "fabric check failed: missing RANK1_SSH..RANK3_SSH in $FLEET_CONF (or WORKER/WORKER2/WORKER3)" >&2
  exit 1
fi

ssh_to() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes "$@"
}

probe_script=$(cat <<'EOF'
set -u
sysroot=$1
shift
bad=0
for dev in "$@"; do
  p="$sysroot/class/infiniband/$dev/ports/1"
  if [ ! -d "$p" ]; then
    echo "missing RoCE device $dev" >&2
    bad=1
    continue
  fi
  state=$(cat "$p/state" 2>/dev/null || true)
  rate=$(cat "$p/rate" 2>/dev/null || true)
  case "$state" in
    *"ACTIVE"*) ;;
    *) echo "$dev state=$state (want ACTIVE)" >&2; bad=1 ;;
  esac
  case "$rate" in
    "200 Gb/sec"*) ;;
    *) echo "$dev rate=$rate (want 200 Gb/sec)" >&2; bad=1 ;;
  esac

  netdir="$sysroot/class/infiniband/$dev/device/net"
  if [ -d "$netdir" ]; then
    for nd in "$netdir"/*; do
      [ -d "$nd" ] || continue
      ifname=$(basename "$nd")
      spd=$(cat "$nd/speed" 2>/dev/null || echo 0)
      mtu=$(cat "$nd/mtu" 2>/dev/null || echo 0)
      oper=$(cat "$nd/operstate" 2>/dev/null || echo down)
      if [ "$oper" != "up" ]; then
        echo "$ifname ($dev) operstate=$oper (want up)" >&2
        bad=1
      fi
      if [ "${spd:-0}" -lt 200000 ] 2>/dev/null; then
        echo "$ifname ($dev) speed=$spd Mb/s (want 200000)" >&2
        bad=1
      fi
      if [ "${mtu:-0}" -lt 9000 ] 2>/dev/null; then
        echo "$ifname ($dev) mtu=$mtu (want >= 9000)" >&2
        bad=1
      fi
    done
  fi

  pcie_spd=$(cat "$sysroot/class/infiniband/$dev/device/current_link_speed" 2>/dev/null || true)
  pcie_w=$(cat "$sysroot/class/infiniband/$dev/device/current_link_width" 2>/dev/null || echo 0)
  case "$pcie_spd" in
    "32.0 GT/s"*) ;;
    *) echo "$dev PCIe speed=$pcie_spd (want 32.0 GT/s)" >&2; bad=1 ;;
  esac
  if [ "${pcie_w:-0}" -lt 4 ] 2>/dev/null; then
    echo "$dev PCIe width=$pcie_w (want >= 4)" >&2
    bad=1
  fi

  err_sum=0
  for c in out_of_sequence packet_seq_err rnr_nak_retry_err roce_adp_retrans local_ack_timeout_err; do
    if [ -r "$p/hw_counters/$c" ]; then
      v=$(cat "$p/hw_counters/$c" 2>/dev/null || echo 0)
      err_sum=$((err_sum + v))
    fi
  done
  if [ "$err_sum" -gt 0 ]; then
    echo "warning: $dev has $err_sum cumulative RDMA fault counter(s)" >&2
  fi
done
exit "$bad"
EOF
)

check_host() {
  local dest=$1 label=$2 out rc
  if [ "$dest" = local ]; then
    out=$(bash -c "$probe_script" bash "$SYSFS_ROOT" "${DEVS[@]}" 2>&1)
    rc=$?
  else
    out=$(ssh_to "$dest" "bash -s -- $(printf '%q ' "$SYSFS_ROOT" "${DEVS[@]}")" <<<"$probe_script" 2>&1)
    rc=$?
  fi
  if [ -n "$out" ]; then
    printf '%s: %s\n' "$label" "$out" >&2
  fi
  return "$rc"
}

fails=0
check_host local "rank0(local)" || fails=$((fails + 1))
check_host "$RANK1_TARGET" "rank1($RANK1_TARGET)" || fails=$((fails + 1))
check_host "$RANK2_TARGET" "rank2($RANK2_TARGET)" || fails=$((fails + 1))
check_host "$RANK3_TARGET" "rank3($RANK3_TARGET)" || fails=$((fails + 1))

if [ "$fails" -ne 0 ]; then
  echo "fabric check failed on $fails rank(s)" >&2
  exit 1
fi
echo "fabric links ok on four ranks (${DEVS[*]} at 200 Gb/s, MTU >= 9000, PCIe 32.0 GT/s x4)"
exit 0
