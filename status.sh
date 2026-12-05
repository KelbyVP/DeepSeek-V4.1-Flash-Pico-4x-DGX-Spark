#!/bin/bash
# Show Pico v2 cluster health, service status, 4-node unified RAM, and ConnectX-7 hairpin stats.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

export FLEET="${FLEET_CONF:-$ROOT/fleet.conf}"
LISTEN_PORT="${LISTEN_PORT:-8888}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/api-key}"

echo "=== Service Status ==="
(cd "$ROOT/ds41f-4xgx10-switchless" && engine/server/service.sh status) || true

echo "=== HTTP /health ==="
curl -sS -m 5 "http://127.0.0.1:${LISTEN_PORT}/health" || echo "UNREACHABLE"
echo ""

if [ -s "$API_KEY_FILE" ]; then
  echo "=== HTTP /v1/models ==="
  curl -sS -m 5 -H "Authorization: Bearer $(cat "$API_KEY_FILE")" "http://127.0.0.1:${LISTEN_PORT}/v1/models" || true
  echo ""
fi

if [ -f "$FLEET" ]; then
  # shellcheck disable=SC1090
  source "$FLEET"
  echo "=== 4-Node Unified Memory ==="
  for entry in "rank0:" "rank1:$RANK1_SSH" "rank2:$RANK2_SSH" "rank3:$RANK3_SSH"; do
    lbl="${entry%%:*}"
    tgt="${entry#*:}"
    cmd="awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"used=%.2f / %.2f GiB (avail %.2f GiB)\\n\", (t-a)/1048576, t/1048576, a/1048576}' /proc/meminfo"
    printf "  %-6s: " "$lbl"
    if [ -z "$tgt" ]; then bash -lc "$cmd"; else ssh -o BatchMode=yes -o ConnectTimeout=5 "$tgt" "$cmd" 2>/dev/null || echo "unreachable"; fi
  done

  echo "=== 4-Node GB10 EC Clock & Time-Sync Safety ==="
  for entry in "rank0:" "rank1:$RANK1_SSH" "rank2:$RANK2_SSH" "rank3:$RANK3_SSH"; do
    lbl="${entry%%:*}"
    tgt="${entry#*:}"
    clk_cmd='python3 -c "
import ctypes, os, time
class timex(ctypes.Structure):
    _fields_ = [(\"modes\", ctypes.c_uint), (\"offset\", ctypes.c_long), (\"freq\", ctypes.c_long),
                (\"maxerror\", ctypes.c_long), (\"esterror\", ctypes.c_long), (\"status\", ctypes.c_int)] + [(f\"p{i}\", ctypes.c_long) for i in range(21)]
tx = timex()
ctypes.CDLL(\"libc.so.6\").adjtimex(ctypes.byref(tx))
unsync = bool(tx.status & 0x40)
cmdline = open(\"/proc/cmdline\").read() if os.path.exists(\"/proc/cmdline\") else \"\"
bl_active = (\"initcall_blacklist=efi_rtc_driver_init\" in cmdline and \"modprobe.blacklist=acpi_tad\" in cmdline)
bl_staged = os.path.exists(\"/etc/default/grub.d/zz-no-hardware-clock.cfg\")
rtc_p = \"/sys/class/rtc/rtc0/since_epoch\"
if os.path.exists(rtc_p):
    t1 = int(open(rtc_p).read().strip()); time.sleep(1); t2 = int(open(rtc_p).read().strip())
    rtc_s = f\"rtc0=FROZEN({t1})\" if t2 <= t1 else f\"rtc0=ok(+{t2-t1}s)\"
    frozen = (t2 <= t1)
else:
    rtc_s = \"rtc=absent\"; frozen = False
bl_s = \"bl=active\" if bl_active else (\"bl=staged\" if bl_staged else \"bl=off\")
if frozen: tag = \"[ALERT: EC LATCHED - AC power-cycle needed]\"
elif bl_active and rtc_s == \"rtc=absent\": tag = \"[SAFE: RTC blacklisted]\"
elif unsync: tag = \"[SAFE: STA_UNSYNC=True]\"
else: tag = \"[WARN: VULNERABLE to 611MHz EC latch - run sudo ./configure-time-sync.sh]\"
print(f\"STA_UNSYNC={unsync} {rtc_s} {bl_s} {tag}\")
"'
    printf "  %-6s: " "$lbl"
    if [ -z "$tgt" ]; then bash -lc "$clk_cmd"; else ssh -o BatchMode=yes -o ConnectTimeout=5 "$tgt" "$clk_cmd" 2>/dev/null || echo "unreachable"; fi
  done
fi

if [ -f "$ROOT/networking/setup-nic-hairpin.sh" ] && [ -f "$ROOT/networking/hairpin.conf" ]; then
  echo "=== Local ConnectX-7 Hairpin (rank 0) ==="
  bash "$ROOT/networking/setup-nic-hairpin.sh" status 2>/dev/null || true
fi
