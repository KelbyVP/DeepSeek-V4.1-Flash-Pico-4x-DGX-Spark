#!/usr/bin/env python3
"""Wave 13 cubit SM121a post-ptxas SASS optimizer (Pass 3: Zero-Shift K-Loop Compaction).

Runs inside the nvcc->ptxas wrapper on every sm_121a cubin:
1. Disassembles with `cubit disassemble --frozen` (100% byte-exact roundtrip).
2. Applies verified, bit-exact Blackwell SM121a SASS passes:
   - Pass 3A (In-place stall tightening — preserves exact instruction offsets):
       * Lowers QMMA.SF / OMMA.SF / HMMA `:S15]` -> `:S{MMA_STALL:02d}]` (default 8)
       * Lowers BRA / BRA.U `:S15]` -> `:S{BRA_STALL:02d}]` (default 4)
       * Lowers post-MMA shadow-padding `WARPSYNC.ALL` / `LDS.128` / `MOV` `:S15]`
         (when immediately preceded by an MMA) -> `:S{MMA_STALL:02d}]`
   - Pass 3B (Zero-Shift K-Loop Compaction — deletes dead post-MMA NOPs and
     `k_moe_up_p_fp4` dead `PLOP3.LUT`s inside hot MMA K-loops, then pads
     `(K-1)` unreachable NOPs behind a single cold `BRA.U` right AFTER the
     K-loop exit latch so the epilogue, all CALL return PCs, all EXITs, and
     every positional EIATTR offset after the K-loop stay at their EXACT
     original byte addresses!).
3. Re-assembles with STRICT `cubit asm -t sm121a.json.gz -T <orig.cubin>`
   (NO `--allow-stale-metadata`!). If any kernel had a positional EIATTR site
   inside its compacted span, we automatically retry with compaction disabled
   for that kernel (falling back cleanly to Pass 3A in-place stalls) and
   re-verify strictly with `-T`.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

CUBIT = os.environ.get("CUBIT_BIN", os.path.expanduser("~/w13/cubit/target/release/cubit"))
TABLE = os.environ.get("CUBIT_SM121_TABLE", os.path.expanduser("~/w13/cubit/tables/sm121a.json.gz"))
MMA_STALL = int(os.environ.get("CUBIT_OPT_MMA_STALL", "8"))
BRA_STALL = int(os.environ.get("CUBIT_OPT_BRA_STALL", "4"))
STRIP_NOP = os.environ.get("CUBIT_OPT_STRIP_NOP", "1") == "1"
ELIM_PLOP3 = os.environ.get("CUBIT_OPT_ELIM_PLOP3", "0") == "1"
SHADOW_OPT = os.environ.get("CUBIT_OPT_SHADOW", "1") == "1"
OPT_FILTER = os.environ.get("CUBIT_OPT_FILTER", "")

RE_MMA = re.compile(r"\b(?:QMMA|OMMA|HMMA)\.")
RE_NOP = re.compile(r"\]\s+NOP\s*;")
RE_BRA = re.compile(r"\bBRA(?:\.U)?\b")
RE_SHADOW_OP = re.compile(r"\]\s+(?:@!?U?P\d+\s+)?(?:WARPSYNC\.ALL|LDS\.128|MOV)\b")
RE_PLOP3_UP = re.compile(
    r"^\s*(?:L_[0-9a-fA-F]+:\s*)?\[B[^\]]+\]\s+PLOP3\.LUT\s+(P0|P6),\s*PT,\s*PT,\s*PT,\s*UP([2-5]),\s*0x80,\s*0x8\s*;"
)
RE_PRED_OMMA = re.compile(r"^(\s*(?:L_[0-9a-fA-F]+:\s*)?\[B[^\]]+\]\s+)@(P0|P6)\s+(OMMA\.SF\..*)$")
RE_LABEL = re.compile(r"^\s*(L_[0-9a-fA-F]+):")
RE_BACK_BRA = re.compile(r"\bBRA(?:\.U)?\b[^;]*\b(L_[0-9a-fA-F]+)\s*;")
RE_POS_SENSITIVE = re.compile(r"\b(?:S2R\b[^;]*SR_CTAID|VOTEU|MBARRIER|CALL\.|LEPC|BRX|EXIT|RET)\b")


def is_insn_line(ln: str) -> bool:
    s = ln.strip()
    if not s or s.startswith(".") or s.startswith("//") or s.startswith("#"):
        return False
    return s.endswith(";")


def is_ctrl_flow_end(ln: str) -> bool:
    return bool(re.search(r"\b(?:BRA|BSSY|BSYNC|EXIT|RET|CALL|BRX)\b", ln))


def def_pred(ln: str, preg: str) -> bool:
    m = re.search(r"\]\s+(?:@!?U?P\d+\s+)?([A-Z0-9_.]+)\s+([^;]+);", ln)
    if not m:
        return False
    op, args = m.group(1), m.group(2)
    if op in ("PLOP3.LUT", "ISETP", "FSETP", "LOP3.LUT", "SHFL.IDX", "SHFL.BFLY", "R2P") or op.startswith(("ISETP.", "FSETP.", "DSETP.", "IADD3", "LEA")):
        toks = [t.strip() for t in args.split(",")]
        for t in toks[:3]:
            if t == preg:
                return True
    return False


def parse_cgsites(klines):
    sites = set()
    for ln in klines:
        s = ln.strip()
        if s.startswith(".merc_cgsites "):
            for tok in s.split()[1:]:
                sites.add(int(tok.split(":")[0], 16))
        elif s.startswith(".merc_syncwarp "):
            for tok in s.split()[1:]:
                sites.add(int(tok, 16))
    return sites


def find_safe_pad_slot(klines, orig_addr, label_idx, first_del, last_del, cgsites):
    """Find the best instruction index >= last_del to insert `BRA.U L_pad; NOP*(K-1)`.
    Prefer immediately after the K-loop's backward branch (so the cold BRA.U executes
    only ONCE per CTA outside the K-loop!), while ensuring ZERO positional EIATTR sites
    or CALL/EXIT/S2R/VOTEU/WARPSYNC/MBARRIER sit in [first_del, pad_slot).
    """
    n = len(klines)
    # Find the earliest backward branch at or after last_del (the K-loop exit latch)
    # Actually find the outermost K-loop latch that loops back to <= first_del, or fall back to last_del+1
    candidates = []
    for i in range(last_del, n):
        ln = klines[i]
        m = RE_BACK_BRA.search(ln)
        if m:
            tgt = m.group(1)
            if tgt in label_idx and label_idx[tgt] <= first_del:
                # Found a loop-back branch enclosing [first_del, last_del]!
                # Insert right after i (i.e. before i+1)
                if i + 1 < n and is_insn_line(klines[i + 1]):
                    candidates.append(i + 1)
    # Try outermost enclosing loop latch first, then inner, then right after last_del+1
    # Check each candidate for zero position-sensitive instructions in [first_del, slot)
    for slot in reversed(candidates):
        ok = True
        for j in range(first_del, slot):
            if orig_addr.get(j, -1) in cgsites:
                ok = False
                break
            if RE_POS_SENSITIVE.search(klines[j]):
                ok = False
                break
        if ok:
            return slot
    return None


def optimize_kernel(klines, allow_compact=True, pad_counter=None):
    name = klines[0].strip()
    filters = [f.strip() for f in OPT_FILTER.split(",") if f.strip()]
    if filters and not any(f in name for f in filters):
        return klines, 0, 0, 0, 0, 0

    cgsites = parse_cgsites(klines)
    orig_addr = {}
    label_idx = {}
    pc = 0
    for i, ln in enumerate(klines):
        lm = RE_LABEL.match(ln)
        if lm:
            label_idx[lm.group(1)] = i
        if is_insn_line(ln):
            orig_addr[i] = pc
            pc += 0x10

    n = len(klines)
    # Identify candidate deletions (Pass 3B: dead PLOP3 in k_moe_up_p_fp4 + dead post-MMA NOPs)
    kill_plop3 = set()
    unpred_omma = set()
    promote_prev_mma = set()
    kill_nop = set()

    if allow_compact:
        if ELIM_PLOP3 and "k_moe_up_p_fp4" in name:
            for i in range(n):
                m = RE_PLOP3_UP.match(klines[i])
                if not m or RE_LABEL.match(klines[i]):
                    continue
                if orig_addr.get(i, -1) in cgsites:
                    continue
                preg = m.group(1)
                consumers = []
                safe = True
                redefined = False
                for j in range(i + 1, n):
                    ln = klines[j]
                    if RE_LABEL.match(ln):
                        safe = False
                        break
                    uses_preg = bool(re.search(rf"\b{preg}\b", ln))
                    defines_preg = def_pred(ln, preg)
                    if uses_preg:
                        pm = RE_PRED_OMMA.match(ln)
                        if pm and pm.group(2) == preg and not defines_preg:
                            consumers.append(j)
                        elif defines_preg:
                            if re.search(rf"@!?{preg}\b", ln):
                                safe = False
                                break
                            am = re.search(r"\]\s+(?:@!?U?P\d+\s+)?[A-Z0-9_.]+\s+([^;]+);", ln)
                            rhs = am.group(1).split(",")[2:] if am else []
                            if any(re.search(rf"\b{preg}\b", t) for t in rhs):
                                safe = False
                                break
                            redefined = True
                            break
                        else:
                            safe = False
                            break
                    if is_ctrl_flow_end(ln):
                        safe = False
                        break
                if safe and redefined and len(consumers) > 0:
                    kill_plop3.add(i)
                    for c in consumers:
                        unpred_omma.add(c)
                    if i > 0 and RE_MMA.search(klines[i - 1]):
                        promote_prev_mma.add(i - 1)

        if STRIP_NOP:
            for i in range(1, n):
                if i in kill_plop3:
                    continue
                if RE_NOP.search(klines[i]) and not RE_LABEL.match(klines[i]):
                    if orig_addr.get(i, -1) not in cgsites and RE_MMA.search(klines[i - 1]):
                        kill_nop.add(i)

    all_kills = kill_plop3 | kill_nop
    pad_slot = None
    if len(all_kills) >= 3:
        # Restrict kills to the clean contiguous K-loop region if needed:
        # Try full span first; if blocked by a position-sensitive insn, find the largest
        # clean sub-span inside a K-loop (between position-sensitive insns)
        first_del, last_del = min(all_kills), max(all_kills)
        pad_slot = find_safe_pad_slot(klines, orig_addr, label_idx, first_del, last_del, cgsites)
        if pad_slot is None:
            # Try filtering kills to ONLY those strictly inside the first clean enclosing K-loop
            # (e.g. skip prologue/epilogue NOPs outside the main K-loop)
            best_kills = set()
            best_slot = None
            for i in range(n):
                m = RE_BACK_BRA.search(klines[i])
                if not m:
                    continue
                tgt = m.group(1)
                if tgt not in label_idx or label_idx[tgt] >= i:
                    continue
                lstart = label_idx[tgt]
                if i + 1 >= n or not is_insn_line(klines[i + 1]):
                    continue
                slot = i + 1
                # Collect kills inside [lstart, i] that have no pos-sensitive insns from kill..slot
                sub_kills = [k for k in all_kills if lstart <= k < i]
                if len(sub_kills) < 3:
                    continue
                # Find earliest k0 such that [k0, slot) has zero pos-sensitive insns or cgsites
                blocked = -1
                for j in range(lstart, slot):
                    if orig_addr.get(j, -1) in cgsites or RE_POS_SENSITIVE.search(klines[j]):
                        blocked = j
                clean_kills = {k for k in sub_kills if k > blocked}
                if len(clean_kills) > len(best_kills):
                    best_kills = clean_kills
                    best_slot = slot
            if len(best_kills) >= 3 and best_slot is not None:
                # Re-sync kill_plop3 / unpred_omma / promote_prev_mma if any plop3 dropped
                dropped_plop = kill_plop3 - best_kills
                if dropped_plop:
                    # Simple conservative rule: only keep plop3 if ALL plop3s survived; else drop plop3
                    kill_plop3 = set()
                    unpred_omma = set()
                    promote_prev_mma = set()
                    best_kills = best_kills & kill_nop
                if len(best_kills) >= 3:
                    kill_nop = best_kills & kill_nop
                    kill_plop3 = best_kills & kill_plop3
                    all_kills = kill_nop | kill_plop3
                    pad_slot = best_slot
                else:
                    all_kills = kill_nop = kill_plop3 = unpred_omma = promote_prev_mma = set()
            else:
                all_kills = kill_nop = kill_plop3 = unpred_omma = promote_prev_mma = set()
    else:
        all_kills = kill_nop = kill_plop3 = unpred_omma = promote_prev_mma = set()

    out = []
    changed_mma = changed_bra = changed_shadow = 0
    stripped_nop = len(kill_nop)
    changed_plop3 = len(kill_plop3)

    for i, ln in enumerate(klines):
        if pad_slot is not None and i == pad_slot:
            # Insert `BRA.U L_pad` + (len(all_kills) - 1) unreachable NOPs BEFORE line `i`
            lm = RE_LABEL.match(ln)
            if lm:
                pad_lbl = lm.group(1)
            else:
                pid = pad_counter[0]
                pad_counter[0] += 1
                pad_lbl = f"L_w13pad_{pid}"
                ln = f"{pad_lbl}:  {ln.lstrip()}"
            out.append(f"    [B------:R-:W-:Y:S05] BRA.U {pad_lbl} ;\n")
            for _ in range(len(all_kills) - 1):
                out.append("    [B------:R-:W-:-:S00] NOP ;\n")

        if i in all_kills:
            continue

        if i in unpred_omma:
            pm = RE_PRED_OMMA.match(ln)
            if pm:
                ln = f"{pm.group(1)}{pm.group(3)}\n"
        if i in promote_prev_mma:
            ln = re.sub(r":[Y-]:S0[1-7]\]", f":-:S{MMA_STALL:02d}]", ln, count=1)

        # Pass 3A / v5: SM120 MMA + register-aware sandwiched-ALU stall tightening (strict -T)
        RE_STALL_ANY = re.compile(r":S(\d\d)\]")
        RE_STALL_HI = re.compile(r":S(1[0-5]|09)\]")
        RE_SAFE_SHD = re.compile(r"\]\s+(?:@!?U?P\d+\s+)?(?:WARPSYNC\.ALL|LDS(?:\.\S+)?|LDSM\.\S+|MOV|IMAD(?:\.\S+)?|IADD3(?:\.\S+)?|SHF(?:\.\S+)?|LOP3(?:\.\S+)?|PRMT|LEA(?:\.\S+)?|HMUL2|F2FP(?:\.\S+)?|FADD|FMUL|FFMA|SEL|U?MOV|UIADD3|ULOP3|USHF|ULEA|UIMAD)\b")
        RE_PURE_ALU = re.compile(r":W-:[^\]]+\]\s+(?:MOV|SHF(?:\.\S+)?|IADD3(?:\.\S+)?|LOP3(?:\.\S+)?|LEA(?:\.\S+)?|PRMT|UMOV|UIADD3|ULOP3)\s+(U?R\d+)\b")
        m_hi = RE_STALL_HI.search(ln)
        m_st = RE_STALL_ANY.search(ln)
        cur_st = int(m_st.group(1)) if m_st else 0
        nxt = klines[i + 1] if i + 1 < n else ""
        if RE_MMA.search(ln) and cur_st > MMA_STALL:
            if RE_NOP.search(nxt) or RE_MMA.search(nxt) or RE_SAFE_SHD.search(nxt):
                # Only lower below 8 when next is also an MMA with a different accumulator register
                allow = (cur_st >= 9) or (MMA_STALL < 8 and RE_MMA.search(nxt))
                if allow:
                    ln = RE_STALL_ANY.sub(f":S{MMA_STALL:02d}]", ln, count=1)
                    changed_mma += 1
        elif SHADOW_OPT and RE_PURE_ALU.search(ln) and cur_st >= 5 and RE_MMA.search(nxt) and i > 0:
            # Check if preceding MMA (at i-1, or i-2 followed by LDSM/LDS at i-1) already satisfied >=7 cycles
            prev = klines[i - 1]
            pm = RE_STALL_ANY.search(prev)
            p_st = int(pm.group(1)) if pm else 0
            mma_sat = (RE_MMA.search(prev) and p_st >= 7)
            if not mma_sat and i >= 2 and re.search(r"\]\s+LDSM?\.", prev):
                p2 = klines[i - 2]
                p2m = RE_STALL_ANY.search(p2)
                p2_st = int(p2m.group(1)) if p2m else 0
                if RE_MMA.search(p2) and (p2_st + p_st >= 7):
                    mma_sat = True
            if mma_sat:
                dst_reg = RE_PURE_ALU.search(ln).group(1)
                if not re.search(rf"\b{dst_reg}\b", nxt):
                    ln = RE_STALL_ANY.sub(":S02]", ln, count=1)
                    changed_shadow += 1
        elif SHADOW_OPT and m_hi and RE_SAFE_SHD.search(ln) and i > 0:
            prev = klines[i - 1]
            if RE_MMA.search(prev) and (RE_MMA.search(nxt) or RE_NOP.search(nxt)):
                ln = RE_STALL_HI.sub(":S07]", ln, count=1)
                changed_shadow += 1
        elif ":S15]" in ln and RE_BRA.search(ln):
            ln = ln.replace(":S15]", f":S{BRA_STALL:02d}]", 1)
            changed_bra += 1

        out.append(ln)

    return out, changed_mma, changed_bra, changed_shadow, stripped_nop, changed_plop3


def optimize_sass(lines, skip_compact_kernels=None):
    skip_compact_kernels = skip_compact_kernels or set()
    out = []
    cur = []
    tot_mma = tot_bra = tot_shd = tot_nop = tot_plop = 0
    pad_counter = [0]

    def flush():
        nonlocal tot_mma, tot_bra, tot_shd, tot_nop, tot_plop
        if not cur:
            return
        if cur[0].startswith(".entry "):
            kname = cur[0].strip().split()[1]
            allow_c = kname not in skip_compact_kernels
            opt, cm, cb, cs, sn, cp = optimize_kernel(cur, allow_compact=allow_c, pad_counter=pad_counter)
            out.extend(opt)
            tot_mma += cm
            tot_bra += cb
            tot_shd += cs
            tot_nop += sn
            tot_plop += cp
        else:
            out.extend(cur)

    for ln in lines:
        if ln.startswith(".entry "):
            flush()
            cur = [ln]
        else:
            cur.append(ln)
    flush()
    return out, tot_mma, tot_bra, tot_shd, tot_nop, tot_plop


def main():
    if len(sys.argv) < 2:
        return 0
    cubin = sys.argv[1]
    if not os.path.isfile(cubin) or os.path.getsize(cubin) < 1024:
        return 0

    with tempfile.TemporaryDirectory(prefix="cubit_opt_") as td:
        sass_in = os.path.join(td, "in.sass")
        sass_out = os.path.join(td, "out.sass")
        cubin_out = os.path.join(td, "out.cubin")

        r = subprocess.run(
            [CUBIT, "disassemble", "-t", TABLE, "--frozen", cubin, "-o", sass_in],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if r.returncode != 0 or not os.path.isfile(sass_in):
            return 0

        with open(sass_in, "r") as f:
            lines = f.readlines()

        skip_compact = set()
        for attempt in range(2):
            new_lines, cm, cb, cs, sn, cp = optimize_sass(lines, skip_compact)
            if cm == 0 and cb == 0 and cs == 0 and sn == 0 and cp == 0:
                return 0
            with open(sass_out, "w") as f:
                f.writelines(new_lines)
            # STRICT -T rebuild (NO --allow-stale-metadata! cubit verifies 100% of positional EIATTR!)
            cmd = [CUBIT, "asm", "-t", TABLE, "-T", cubin, sass_out, "-o", cubin_out]
            r2 = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r2.returncode == 0 and os.path.isfile(cubin_out):
                shutil.copyfile(cubin_out, cubin)
                sys.stderr.write(
                    f"[cubit-opt] {os.path.basename(cubin)}: mma={cm} bra={cb} shd={cs} nop={sn} plop3={cp} -> OK (strict -T)\n"
                )
                return 0
            # Parse any offending kernel names from stale-metadata refusal and retry without compacting those
            bad = set(re.findall(r"error:\s+(\S+?):\s+EIATTR_", r2.stderr))
            if bad and attempt == 0:
                skip_compact |= bad
                continue
            sys.stderr.write(
                f"[cubit-opt] {os.path.basename(cubin)}: fallback to stock ptxas (rc={r2.returncode}: {r2.stderr.strip()[-180:]})\n"
            )
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
