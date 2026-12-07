# Switched 4x DGX Spark RoCEv2 Fabric Guide

`dsgb10_rank` supports both switchless direct-attached rings (`fleet/homelab.conf`) and switched 4-node RoCEv2 fabrics (`fleet/switched-4spark.conf`). This guide documents a proven, single-cable-per-node switched wiring layout using a 400GbE QSFP-DD switch and 2x200G breakout DACs.

## 1. Physical Wiring

Each DGX Spark connects to the switch with **one 200G QSFP56 cable** plugged into physical port `f1` (leaving physical port `f0` unused).

```text
                +----------------------------------------+
                |   400G Switch (e.g. CRS804-4DDQ-hRM)   |
                |  Cage 3 (2x200G)      Cage 4 (2x200G)  |
                +----+---------+----------+---------+----+
                     |         |          |         |
               qsfp56-dd-3-5  3-1   qsfp56-dd-4-5  4-1
                     |         |          |         |
                     v         v          v         v
                 [Rank 0]  [Rank 1]   [Rank 2]  [Rank 3]
                 port f1   port f1    port f1   port f1
```

- **Reference hardware:** MikroTik `CRS804-4DDQ-hRM` (RouterOS 7.24.2) + two `400G QSFP-DD -> 2x 200G QSFP56` passive breakout DACs (such as NADDOD `Q2Q56-400G-CU1`, 1 m) in cages 3 and 4.
- **Dual PCIe domains over one cable:** On NVIDIA DGX Spark, the single physical `f1` ConnectX-7 cable exposes **both** PCIe Gen5 x4 domains to Linux:
  - PCI domain 0: `enp1s0f1np1` / RDMA `rocep1s0f1` (~109 Gb/s measured single-device `ib_write_bw`)
  - PCI domain 2: `enP2p1s0f1np1` / RDMA `roceP2p1s0f1` (~109 Gb/s measured single-device `ib_write_bw`)
  - Combined across both domains on the single cable: **185–196 Gb/s** aggregate line rate.

## 2. IP Plan and `fleet/switched-4spark.conf`

All four nodes share one isolated `/24` L2 fabric subnet (`10.200.0.0/24`) with no default gateway so management and LAN traffic never cross the RoCE links:

| Rank | Domain 0 (`enp1s0f1np1` / `rocep1s0f1`) | Domain 2 (`enP2p1s0f1np1` / `roceP2p1s0f1`) | GID Index |
|---:|---|---|---:|
| 0 | `10.200.0.1/24` | `10.200.0.11/24` | `3` |
| 1 | `10.200.0.2/24` | `10.200.0.12/24` | `3` |
| 2 | `10.200.0.3/24` | `10.200.0.13/24` | `3` |
| 3 | `10.200.0.4/24` | `10.200.0.14/24` | `3` |

### Why `NEXT_DEV == PREV_DEV` and `NEXT_IP == PREV_IP`

In `engine/comm/ring.cpp:open_link`, each rank validates that the local RDMA device's `GID_INDEX` matches its own `RANK<r>_NEXT_IP<d>` and `RANK<r>_PREV_IP<d>` before exchanging QP info at bootstrap. On a switched fabric where every rank reaches every other rank in one hop over port `f1`:

- Set `NEXT_DEV0=rocep1s0f1`, `PREV_DEV0=rocep1s0f1`, `NEXT_DEV1=roceP2p1s0f1`, `PREV_DEV1=roceP2p1s0f1`.
- Set `RANK<r>_NEXT_IP<d>` and `RANK<r>_PREV_IP<d>` to **rank `r`'s own address** on domain `d` (not the neighbor's IP).
- Keep exactly one IPv4 address per fabric netdev so RoCEv2 GID index `3` stays stable. A stale secondary IP on `enP2p1s0f1np1` shifts the primary address to GID index `5` and causes `open_link` to fail.

## 3. Switch Configuration (MikroTik CRS804-4DDQ-hRM)

1. Put the four breakout ports (`qsfp56-dd-3-5`, `qsfp56-dd-3-1`, `qsfp56-dd-4-5`, `qsfp56-dd-4-1`) on one hardware-offloaded bridge (`hw=yes`, `pvid=100`, `vlan-filtering=yes`, `protocol-mode=none` so the fabric does not participate in house STP). Keep management `ether1` on VLAN 1.
2. Set **MTU `9000`** and **L2 MTU `9216`** on all four fabric ports and the bridge.
3. **Leave PFC, DSCP trust, ECN, queue-3 rate limiting, and `trust-l3` OFF.** On CRS804-4DDQ-hRM with DGX Spark ConnectX-7 NICs, enabling switch-side PFC/QoS stopped RDMA data transfer even while ICMP pings passed.
4. **ConnectX-7 link-latch recovery:** If a Spark port stays down or trains below 200G after recabling, a warm reboot will not clear the ConnectX-7 link latch. Power the Spark off and unplug AC power for 60 seconds.

## 4. Host Netplan Example (`/etc/netplan/60-roce-fabric.yaml`)

Example for Rank 0 (replace `.1` / `.11` with `.2`/`.12`, `.3`/`.13`, `.4`/`.14` on Ranks 1–3):

```yaml
network:
  version: 2
  ethernets:
    enp1s0f1np1:
      addresses: [10.200.0.1/24]
      mtu: 9000
      optional: true
    enP2p1s0f1np1:
      addresses: [10.200.0.11/24]
      mtu: 9000
      optional: true
```

Apply with `sudo netplan apply`, then verify GID index 3 on both devices:

```bash
cat /sys/class/infiniband/rocep1s0f1/ports/1/gids/3
cat /sys/class/infiniband/roceP2p1s0f1/ports/1/gids/3
```

## 5. Engine Flag Differences (Switched vs. Switchless)

| Setting | Switchless Ring (`homelab.conf`) | Switched Fabric (`switched-4spark.conf`) | Why |
|---|---|---|---|
| `DSGB10_RING_DIRECT` | `3` | **`2`** | `2` uses 1-hop direct opposite-rank RDMA over `next_dev[d]`; `3` is for hairpinned switchless ring transit (`engine/comm/ring.cpp:490`). |
| `DSGB10_RING_RSBAL` | `1` | **`1`** | Balances reduce-scatter traffic across both PCIe domains. |
| `DSGB10_WIDE_AR` | `2` | **`2`** | Keeps direct wide allreduce active for high-concurrency steps. |

## 6. Pre-Flight Verification

Run the automated fabric gate before starting `dsgb10_rank`:

```bash
# Verify 200 Gb/s link, MTU >= 9000, PCIe Gen5 x4, and RDMA counters on all 4 ranks
FLEET=fleet/switched-4spark.conf bash engine/comm/check_fabric.sh

# Optional: verify jumbo-frame reachability across all ranks
ping -M do -s 8972 -c 5 10.200.0.2

# Optional: validate 1 MiB collective latency from ring_test output
bash engine/comm/check_fabric.sh --ring-log /path/to/ring_test.log
```
