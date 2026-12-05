#!/usr/bin/env bash
# Defuse the NVIDIA GB10 / DGX Spark MEC172x EC mailbox clock-write latch.
#
# Root cause: Ubuntu's NVIDIA kernel enables CONFIG_RTC_SYSTOHC. Under the default
# systemd-timesyncd, the kernel calls UEFI SetTime() (EC 05 02) on first NTP sync
# and every 11 minutes thereafter. If an Arm FF-A / ACPI fan or thermal poll lands
# on the shared EC mailbox during SetTime(), the EC stalls its power-budget publisher
# and the SoC watchdog latches the GPU at ~611 MHz / 12.5-20 W until AC power is cut.
#
# Usage:
#   sudo ./configure-time-sync.sh                 # Switch to chrony + disable rtcsync (no reboot)
#   sudo ./configure-time-sync.sh --blacklist-rtc # Belt-and-braces GRUB RTC blacklist (reboot later)
#   sudo ./configure-time-sync.sh --all           # Both chrony fix + GRUB RTC blacklist (no auto-reboot)
#   ./configure-time-sync.sh --verify             # Read-only check on local node
#   ./configure-time-sync.sh --verify-all         # Read-only check across fleet.conf (or spark1..4)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"
FLEET="${FLEET_CONF:-$ROOT/fleet.conf}"
GRUB_DROPIN="/etc/default/grub.d/zz-no-hardware-clock.cfg"
GRUB_LINE='GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT initcall_blacklist=efi_rtc_driver_init modprobe.blacklist=acpi_tad"'

check_local() {
  local ts ch rtc_info bl_info
  ts="$(systemctl is-active systemd-timesyncd 2>/dev/null || true)"
  [ -z "$ts" ] && ts="inactive"
  ch="$(systemctl is-active chrony 2>/dev/null || true)"
  [ -z "$ch" ] && ch="inactive"

  if [ -r /sys/class/rtc/rtc0/since_epoch ]; then
    local t1 t2 dt
    t1="$(cat /sys/class/rtc/rtc0/since_epoch 2>/dev/null || echo 0)"
    sleep 1
    t2="$(cat /sys/class/rtc/rtc0/since_epoch 2>/dev/null || echo 0)"
    dt=$((t2 - t1))
    if [ "$dt" -le 0 ]; then
      rtc_info="rtc0=FROZEN(${t1})"
    else
      rtc_info="rtc0=ticking(+${dt}s)"
    fi
  elif ls /dev/rtc* >/dev/null 2>&1; then
    rtc_info="rtc=present"
  else
    rtc_info="rtc=absent"
  fi

  if grep -q "initcall_blacklist=efi_rtc_driver_init" /proc/cmdline 2>/dev/null \
     && grep -q "modprobe.blacklist=acpi_tad" /proc/cmdline 2>/dev/null; then
    bl_info="rtc_bl=active"
  elif [ -f "$GRUB_DROPIN" ]; then
    bl_info="rtc_bl=staged(reboot-pending)"
  else
    bl_info="rtc_bl=off"
  fi

  local adj
  adj="$(python3 -c '
import ctypes
class timex(ctypes.Structure):
    _fields_ = [("modes", ctypes.c_uint), ("offset", ctypes.c_long), ("freq", ctypes.c_long),
                ("maxerror", ctypes.c_long), ("esterror", ctypes.c_long), ("status", ctypes.c_int)] + [(f"p{i}", ctypes.c_long) for i in range(21)]
tx = timex()
ctypes.CDLL("libc.so.6").adjtimex(ctypes.byref(tx))
ok = bool(tx.status & 0x40)
print(f"status=0x{tx.status:x} STA_UNSYNC={ok}")
')"

  local verdict="[VULNERABLE]"
  if [[ "$rtc_info" == rtc0=FROZEN* ]]; then
    verdict="[ALERT: EC LATCHED - AC POWER CYCLE REQUIRED]"
  elif [[ "$rtc_info" == "rtc=absent" && "$bl_info" == "rtc_bl=active" ]]; then
    verdict="[SAFE: RTC BLACKLISTED]"
  elif [[ "$adj" == *"STA_UNSYNC=True"* ]]; then
    verdict="[SAFE]"
  fi

  echo "$(hostname): timesyncd=${ts} chrony=${ch} ${rtc_info} ${bl_info} ${adj} ${verdict}"
  if command -v chronyc >/dev/null 2>&1; then
    chronyc tracking 2>/dev/null | grep -E "Reference ID|Leap status|System time" | sed 's/^/  /' || true
  fi
}

apply_chrony() {
  echo "[$(hostname)] Installing chrony (replaces systemd-timesyncd)..."
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y chrony

  echo "[$(hostname)] Disabling rtcsync in /etc/chrony/chrony.conf and conf.d/..."
  sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' /etc/chrony/chrony.conf
  if [ -d /etc/chrony/conf.d ]; then
    for f in /etc/chrony/conf.d/*.conf; do
      [ -f "$f" ] && sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' "$f"
    done
  fi

  systemctl enable chrony >/dev/null 2>&1 || true
  systemctl restart chrony
  sleep 2
}

apply_blacklist_rtc() {
  if [ ! -d /etc/default/grub.d ]; then
    echo "[$(hostname)] ERROR: /etc/default/grub.d not found" >&2
    exit 1
  fi
  echo "[$(hostname)] Writing ${GRUB_DROPIN} (belt-and-braces EC RTC removal)..."
  printf '# Prevent Linux from binding GB10 EC-backed UEFI/ACPI RTC devices (avoids EC mailbox latch).\n%s\n' "$GRUB_LINE" > "$GRUB_DROPIN"
  chmod 644 "$GRUB_DROPIN"

  echo "[$(hostname)] Running update-grub..."
  update-grub

  if grep -q "initcall_blacklist=efi_rtc_driver_init" /boot/grub/grub.cfg \
     && grep -q "modprobe.blacklist=acpi_tad" /boot/grub/grub.cfg; then
    echo "[$(hostname)] Verified both RTC blacklists in /boot/grub/grub.cfg (takes effect on next reboot; no auto-reboot performed)."
  else
    echo "[$(hostname)] ERROR: expected RTC blacklist flags not found in /boot/grub/grub.cfg!" >&2
    exit 1
  fi
}

verify_all() {
  local targets=()
  if [ -f "$FLEET" ]; then
    # shellcheck disable=SC1090
    source "$FLEET"
    targets+=("")
    [ -n "${RANK1_SSH:-}" ] && targets+=("$RANK1_SSH")
    [ -n "${RANK2_SSH:-}" ] && targets+=("$RANK2_SSH")
    [ -n "${RANK3_SSH:-}" ] && targets+=("$RANK3_SSH")
  else
    for h in spark1 spark2 spark3 spark4; do
      if [ "$h" = "$(hostname)" ]; then targets+=(""); else targets+=("$h"); fi
    done
  fi

  local self_path
  self_path="$(readlink -f "$0")"
  for tgt in "${targets[@]}"; do
    if [ -z "$tgt" ]; then
      check_local
    else
      ssh -o BatchMode=yes -o ConnectTimeout=5 "$tgt" "bash '$self_path' --verify" 2>/dev/null \
        || ssh -o BatchMode=yes -o ConnectTimeout=5 "$tgt" "bash ~/dsgb10/configure-time-sync.sh --verify" 2>/dev/null \
        || echo "${tgt}: unreachable or script missing"
    fi
  done
}

mode="chrony"
case "${1:-}" in
  ""|--chrony)        mode="chrony" ;;
  --blacklist-rtc)    mode="blacklist" ;;
  --all)              mode="all" ;;
  --verify|--verify-node) check_local; exit 0 ;;
  --verify-all)       verify_all; exit 0 ;;
  -h|--help)
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  *)
    echo "Unknown option: $1 (use --help)" >&2
    exit 1
    ;;
esac

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo: sudo bash $0 ${1:-}" >&2
  exit 1
fi

case "$mode" in
  chrony)    apply_chrony ;;
  blacklist) apply_blacklist_rtc ;;
  all)       apply_chrony; apply_blacklist_rtc ;;
esac

check_local
