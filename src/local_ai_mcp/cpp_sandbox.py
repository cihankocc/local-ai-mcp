"""Two-stage WSL GCC 15.2 verification and benchmarking sandbox.

Stage 1 (Safety Gate):
    Compiles with `-O1 -g -march=native -Wall -Wextra` (+ `-Werror` when
    `strict_warnings=True`) and `-fsanitize=address,undefined`, then runs
    the executable or separate-TU verification harness under timeout.
    Any compile, sanitizer, or verification failure hard-blocks Stage 2.

Stage 2 (Clean Performance Gate):
    Compiles ONLY the candidate unit with clean `-O3 -march=native` (zero
    sanitizer instrumentation) to collect vectorization diagnostics
    (`-fopt-info-vec-*`), isolated Intel-syntax x86-64 assembly metrics
    (strict packed-SIMD instruction count), and optional `taskset`-pinned
    median timing + baseline speedup comparison.
"""

from __future__ import annotations

import hashlib
import re
import statistics
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from . import runtimes

_TOOLCHAIN_CACHE: dict[str, Any] | None = None

_UNIQUELY_CPP_PATTERNS = (
    r"\bclass\s+[A-Za-z_]",
    r"\bnamespace\s+[A-Za-z_]",
    r"\bstd::",
    r"\btemplate\s*<",
    r"\bconstexpr\b",
    r"\bnoexcept\b",
    r"\boverride\b",
    r"\bnew\s+(?:[A-Za-z_]|::)",
    r"\bdelete\s*(?:\[\]|\s+[A-Za-z_*])",
    r"\b(?:dynamic|static|reinterpret|const)_cast\s*<",
    r"<(?:iostream|vector|string|memory|ranges|algorithm|chrono|cmath|cstdint|cstdio|cstdlib|tuple|optional|variant)>",
)

# Strict packed-SIMD pattern: excludes scalar *ss / *sd instructions and bare xmm registers.
_PACKED_SIMD_PATTERN = re.compile(
    r"\b(ymm\d+|zmm\d+|"
    r"v?(?:add|sub|mul|div|sqrt|max|min|cmp|blendv?|fmadd\d*|fmsub\d*|fnmadd\d*|"
    r"andn?|or|xor|mova|movu|movnt|broadcast|perm|shuf|unpck)[a-z0-9]*p[sd]|"
    r"vp[a-z0-9]+)\b",
    re.IGNORECASE,
)
_BRANCH_PATTERN = re.compile(r"^(?:j[a-z]{1,4}|jmp)\b", re.IGNORECASE)
_CALL_PATTERN = re.compile(r"^call[lq]?\b", re.IGNORECASE)
_STACK_SPILL_PATTERN = re.compile(
    r"^v?(?:mov|fld|fstp|push|pop)[a-z0-9]*\b.*\[(?:rbp|rsp|ebp|esp)\s*[-+]",
    re.IGNORECASE,
)
_WARNING_LINE_PATTERN = re.compile(r":\s*warning:", re.IGNORECASE)
_SANITIZER_ERR_PATTERN = re.compile(
    r"runtime error:|ERROR:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer)",
    re.IGNORECASE,
)


@dataclass
class AssemblyMetrics:
    total_instructions: int = 0
    branches: int = 0
    calls: int = 0
    simd_ops: int = 0
    memory_ops: int = 0
    stack_spills: int = 0
    text_bytes: int = 0
    branch_ratio: float = 0.0
    simd_ratio: float = 0.0
    sample_asm: str = ""


def _run_wsl_script(script: str, timeout_s: float = 45.0) -> subprocess.CompletedProcess[bytes]:
    """Execute a bash script cleanly inside WSL via UTF-8 LF stdin."""
    return subprocess.run(
        ["wsl", "bash", "-s"],
        input=script.replace("\r\n", "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
        creationflags=runtimes._win_creationflags(),
    )


def get_two_stage_sandbox_status(refresh: bool = False) -> dict[str, Any]:
    """Probe and cache WSL GCC/G++, ASan/UBSan, taskset, and python3 availability."""
    global _TOOLCHAIN_CACHE
    if _TOOLCHAIN_CACHE is not None and not refresh:
        return dict(_TOOLCHAIN_CACHE)

    tag = uuid.uuid4().hex
    probe_script = f"""set -u
D=$(mktemp -d /tmp/local_ai_probe.XXXXXX)
cleanup() {{ rm -rf "$D"; }}
trap cleanup EXIT

GCC_VER=$(gcc --version 2>/dev/null | head -n 1 || true)
GXX_VER=$(g++ --version 2>/dev/null | head -n 1 || true)
echo "__{tag}_GCC__$GCC_VER"
echo "__{tag}_GXX__$GXX_VER"

if command -v taskset >/dev/null 2>&1 && taskset -c 0 true 2>/dev/null; then
    echo "__{tag}_TASKSET__1"
else
    echo "__{tag}_TASKSET__0"
fi

if command -v python3 >/dev/null 2>&1; then
    echo "__{tag}_PY3__1"
else
    echo "__{tag}_PY3__0"
fi

printf 'int main(void){{return 0;}}\\n' > "$D/p.c"
if gcc -std=c17 -O1 -march=native -fsanitize=address,undefined "$D/p.c" -o "$D/pc" 2>/dev/null && "$D/pc" 2>/dev/null; then
    echo "__{tag}_ASAN_C__1"
else
    echo "__{tag}_ASAN_C__0"
fi

printf 'int main(){{return 0;}}\\n' > "$D/p.cpp"
if g++ -std=c++20 -O1 -march=native -fsanitize=address,undefined "$D/p.cpp" -o "$D/pcpp" 2>/dev/null && "$D/pcpp" 2>/dev/null; then
    echo "__{tag}_ASAN_CPP__1"
else
    echo "__{tag}_ASAN_CPP__0"
fi
"""
    try:
        proc = _run_wsl_script(probe_script, timeout_s=25.0)
    except Exception as exc:
        status = {
            "available": False,
            "toolchain": "WSL Unavailable",
            "asan_supported": False,
            "asan_c_supported": False,
            "asan_cpp_supported": False,
            "taskset_supported": False,
            "python3_supported": False,
            "error": str(exc),
        }
        _TOOLCHAIN_CACHE = status
        return dict(status)

    stdout = proc.stdout.decode("utf-8", errors="replace")
    vals: dict[str, str] = {}
    for line in stdout.splitlines():
        for key in ("GCC", "GXX", "TASKSET", "PY3", "ASAN_C", "ASAN_CPP"):
            prefix = f"__{tag}_{key}__"
            if line.startswith(prefix):
                vals[key] = line[len(prefix) :].strip()

    gcc_ver = vals.get("GCC", "")
    gxx_ver = vals.get("GXX", "")
    asan_c = vals.get("ASAN_C") == "1"
    asan_cpp = vals.get("ASAN_CPP") == "1"
    taskset_ok = vals.get("TASKSET") == "1"
    py3_ok = vals.get("PY3") == "1"

    ver_match = re.search(r"(\d+\.\d+(?:\.\d+)?)", gxx_ver or gcc_ver)
    label = f"WSL GCC {ver_match.group(1)}" if ver_match else "WSL GCC"

    status = {
        "available": bool(gcc_ver and gxx_ver and proc.returncode == 0),
        "toolchain": label,
        "gcc_version": gcc_ver,
        "gxx_version": gxx_ver,
        "asan_c_supported": asan_c,
        "asan_cpp_supported": asan_cpp,
        "asan_supported": bool(asan_c and asan_cpp),
        "taskset_supported": taskset_ok,
        "python3_supported": py3_ok,
        "error": None if (gcc_ver and gxx_ver) else (proc.stderr.decode("utf-8", errors="replace").strip() or "GCC not found in WSL"),
    }
    _TOOLCHAIN_CACHE = status
    return dict(status)


def _strip_comments(code: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", " ", code, flags=re.DOTALL)
    return re.sub(r"//.*", "", no_block)


def _extract_fenced_code(raw: str) -> tuple[str | None, str]:
    matches = re.findall(r"```(cpp|c\+\+|cc|cxx|c)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return None, raw.strip()
    tag, body = max(matches, key=lambda item: len(item[1]))
    norm_tag = (tag or "").strip().lower()
    detected = "cpp" if norm_tag in ("cpp", "c++", "cc", "cxx") else ("c" if norm_tag == "c" else None)
    return detected, body.strip()


def _detect_language(code: str, hint: str = "c") -> tuple[str, str]:
    """Return `(lang_norm, std_flag)` using `c17` for C and `c++20` for C++."""
    hint_norm = (hint or "c").strip().lower()
    if hint_norm in ("cpp", "c++", "cc", "cxx"):
        return "cpp", "-std=c++20"
    decommented = _strip_comments(code)
    if any(re.search(pat, decommented) for pat in _UNIQUELY_CPP_PATTERNS):
        return "cpp", "-std=c++20"
    return "c", "-std=c17"


def _is_empty_or_trivial(code: str) -> bool:
    stripped = _strip_comments(code)
    stripped = re.sub(r"[\s;{}]+", "", stripped)
    return len(stripped) == 0


def _has_main_entry(code: str) -> bool:
    decommented = _strip_comments(code)
    return bool(re.search(r"\b(?:int|void)\s+main\s*\(", decommented))


def _trim_lines(text: str, max_lines: int = 8, max_chars: int = 900) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[:max_lines])[:max_chars]


def _compute_iqr_pct(samples: list[float], median_val: float) -> float:
    if len(samples) < 4 or median_val <= 0.0:
        return 0.0
    qs = statistics.quantiles(samples, n=4)
    return round(((qs[2] - qs[0]) / median_val) * 100.0, 2)


def _parse_intel_assembly(asm_text: str, text_bytes: int = 0) -> tuple[AssemblyMetrics, int]:
    """Parse Intel-syntax GCC assembly emitted for the isolated candidate TU."""
    instr_lines: list[str] = []
    for raw in asm_text.splitlines():
        clean = raw.split("#", 1)[0].strip()
        if not clean or clean.startswith(".") or clean.endswith(":"):
            continue
        instr_lines.append(clean)

    total = len(instr_lines)
    branches = 0
    calls = 0
    memory_ops = 0
    stack_spills = 0
    packed_simd = 0

    for line in instr_lines:
        if _BRANCH_PATTERN.match(line):
            branches += 1
        elif _CALL_PATTERN.match(line):
            calls += 1
        if "[" in line:
            memory_ops += 1
            if _STACK_SPILL_PATTERN.match(line):
                stack_spills += 1
        if _PACKED_SIMD_PATTERN.search(line):
            packed_simd += 1

    branch_ratio = round(branches / total, 4) if total > 0 else 0.0
    simd_ratio = round(packed_simd / total, 4) if total > 0 else 0.0
    metrics = AssemblyMetrics(
        total_instructions=total,
        branches=branches,
        calls=calls,
        simd_ops=packed_simd,
        memory_ops=memory_ops,
        stack_spills=stack_spills,
        text_bytes=int(text_bytes),
        branch_ratio=branch_ratio,
        simd_ratio=simd_ratio,
        sample_asm="\n".join(instr_lines[:25]),
    )
    return metrics, packed_simd


def _parse_section(text: str, start_marker: str, end_marker: str) -> str:
    s_idx = text.find(start_marker)
    if s_idx == -1:
        return ""
    s_idx += len(start_marker)
    e_idx = text.find(end_marker, s_idx)
    if e_idx == -1:
        return text[s_idx:].strip()
    return text[s_idx:e_idx].strip()


def _wrap_harness_candidate(code: str, target_lang: str) -> str:
    """Provide minimal standard headers above separate-TU candidate code."""
    if target_lang == "cpp":
        preamble = (
            "#include <algorithm>\n"
            "#include <cmath>\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n\n"
        )
    else:
        preamble = (
            "#include <math.h>\n"
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n\n"
        )
    return preamble + code


def _compute_hardware_reward(
    compiled: bool,
    sanitizer_passed: bool | None,
    stage1_passed: bool,
    simd_ratio: float,
    warnings: int,
) -> float:
    if not compiled:
        return -1.25
    if not stage1_passed or sanitizer_passed is False:
        return -0.75
    reward = 0.50
    reward += 0.50 if sanitizer_passed is True else 0.25
    reward += min(0.40, 0.40 * simd_ratio)
    reward -= min(0.25, 0.05 * max(0, warnings))
    return round(max(-1.50, min(1.50, reward)), 4)


def _evaluate_candidate_in_wsl(
    code: str,
    target_lang: str,
    std_flag: str,
    status: dict[str, Any],
    execute_if_main: bool,
    strict_warnings: bool,
    run_benchmark: bool,
    bench_repeats: int,
    pin_cpu_core: int,
    harness_code: str | None,
    compile_timeout_s: int,
    run_timeout_s: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clean_code = code.replace("\r\n", "\n")
    has_main = _has_main_entry(clean_code) if harness_code is None else True
    compiler = "g++" if target_lang == "cpp" else "gcc"
    ext = "cpp" if target_lang == "cpp" else "c"

    asan_ok = bool(status["asan_cpp_supported"] if target_lang == "cpp" else status["asan_c_supported"])
    asan_flag = (
        "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer "
        if asan_ok
        else ""
    )
    werror_flag = "-Werror " if strict_warnings else ""
    taskset_prefix = f"taskset -c {int(pin_cpu_core)} " if status.get("taskset_supported") else ""

    use_harness = harness_code is not None
    harness_has_bench = bool(harness_code and "MODE_BENCH" in harness_code)
    do_bench = bool(run_benchmark and ((use_harness and harness_has_bench) or (not use_harness and has_main and execute_if_main)))
    do_verify_exec = bool(use_harness or (has_main and execute_if_main))

    cand_src = _wrap_harness_candidate(clean_code, target_lang) if use_harness else clean_code

    tag = uuid.uuid4().hex
    m_s1c_rc = f"__{tag}_S1C_RC__"
    m_s1c_err = f"__{tag}_S1C_ERR__"
    m_s1r_rc = f"__{tag}_S1R_RC__"
    m_s1r_out = f"__{tag}_S1R_OUT__"
    m_s2c_rc = f"__{tag}_S2C_RC__"
    m_s2_size = f"__{tag}_S2_SIZE__"
    m_s2_vec = f"__{tag}_S2_VEC__"
    m_s2_asm = f"__{tag}_S2_ASM__"
    m_s2_bench = f"__{tag}_S2_BENCH__"
    m_end = f"__{tag}_END__"

    harness_heredoc = ""
    s1_compile_cmd = ""
    s2_bench_compile_cmd = ""

    if use_harness:
        assert harness_code is not None
        h_lang, h_std = _detect_language(harness_code, hint="cpp")
        h_compiler = "g++" if h_lang == "cpp" else "gcc"
        h_ext = "cpp" if h_lang == "cpp" else "c"
        link_compiler = "g++" if ("cpp" in (target_lang, h_lang)) else "gcc"
        clean_harness = harness_code.replace("\r\n", "\n")
        h_key = hashlib.sha256(
            f"{h_compiler}|{h_std}|{asan_flag}|{clean_harness}".encode("utf-8")
        ).hexdigest()[:24]
        h_cache_dir = f"/tmp/local_ai_hcache/{h_key}"

        harness_heredoc = (
            f"HCACHE=\"{h_cache_dir}\"\n"
            f"mkdir -p \"$HCACHE\"\n"
            f"if [ ! -f \"$HCACHE/harness_verify.o\" ] || [ ! -f \"$HCACHE/harness_bench.o\" ]; then\n"
            f"cat << 'EOF_HARNESS_{tag}' > \"$D/harness.{h_ext}\"\n"
            f"{clean_harness}\n"
            f"EOF_HARNESS_{tag}\n"
            f"fi\n"
        )
        s1_compile_cmd = f"""
H1_RC=0
if [ ! -f "$HCACHE/harness_verify.o" ]; then
    timeout {compile_timeout_s}s {h_compiler} {h_std} -O1 -g -march=native {asan_flag}-DMODE_VERIFY -c "$D/harness.{h_ext}" -o "$HCACHE/harness_verify.o.tmp.$$" > "$D/h1.log" 2>&1
    H1_RC=$?
    if [ $H1_RC -eq 0 ]; then
        mv -f "$HCACHE/harness_verify.o.tmp.$$" "$HCACHE/harness_verify.o"
    else
        rm -f "$HCACHE/harness_verify.o.tmp.$$"
    fi
fi
if [ $H1_RC -ne 0 ]; then
    S1C_RC=$H1_RC
    cat "$D/h1.log" > "$D/s1.log"
else
    timeout {compile_timeout_s}s {compiler} {std_flag} -O1 -g -march=native -Wall -Wextra {werror_flag}{asan_flag}-c "$D/cand.{ext}" -o "$D/cand_verify.o" > "$D/s1.log" 2>&1
    S1C_RC=$?
    if [ $S1C_RC -eq 0 ]; then
        timeout {compile_timeout_s}s {link_compiler} {asan_flag}"$D/cand_verify.o" "$HCACHE/harness_verify.o" -lm -o "$D/verify_bin" >> "$D/s1.log" 2>&1
        S1C_RC=$?
    fi
fi
"""
        if do_bench:
            s2_bench_compile_cmd = f"""
S2B_RC=0
: > "$D/s2link.log"
if [ ! -f "$HCACHE/harness_bench.o" ]; then
    timeout {compile_timeout_s}s {h_compiler} {h_std} -O3 -march=native -DMODE_BENCH -c "$D/harness.{h_ext}" -o "$HCACHE/harness_bench.o.tmp.$$" > "$D/s2link.log" 2>&1
    S2B_RC=$?
    if [ $S2B_RC -eq 0 ]; then
        mv -f "$HCACHE/harness_bench.o.tmp.$$" "$HCACHE/harness_bench.o"
    else
        rm -f "$HCACHE/harness_bench.o.tmp.$$"
    fi
fi
if [ $S2B_RC -eq 0 ]; then
    timeout {compile_timeout_s}s {compiler} {std_flag} -O3 -march=native -c "$D/cand.{ext}" -o "$D/cand_bench.o" >> "$D/s2link.log" 2>&1
    S2B_RC=$?
fi
if [ $S2B_RC -eq 0 ]; then
    timeout {compile_timeout_s}s {link_compiler} -O3 -march=native "$D/cand_bench.o" "$HCACHE/harness_bench.o" -lm -o "$D/bench_bin" >> "$D/s2link.log" 2>&1
    S2B_RC=$?
fi
"""
    else:
        if do_verify_exec:
            s1_compile_cmd = f"""
timeout {compile_timeout_s}s {compiler} {std_flag} -O1 -g -march=native -Wall -Wextra {werror_flag}{asan_flag}"$D/cand.{ext}" -lm -o "$D/verify_bin" > "$D/s1.log" 2>&1
S1C_RC=$?
"""
        else:
            s1_compile_cmd = f"""
timeout {compile_timeout_s}s {compiler} {std_flag} -O1 -g -march=native -Wall -Wextra {werror_flag}{asan_flag}-c "$D/cand.{ext}" -o "$D/cand_verify.o" > "$D/s1.log" 2>&1
S1C_RC=$?
"""
        if do_bench:
            s2_bench_compile_cmd = f"""
timeout {compile_timeout_s}s {compiler} {std_flag} -O3 -march=native "$D/cand.{ext}" -lm -o "$D/bench_bin" > "$D/s2link.log" 2>&1
S2B_RC=$?
"""

    bench_block = ""
    if do_bench:
        bench_block = f"""
export SANDBOX_DIR="$D"
if [ $S2C_RC -eq 0 ] && [ $S2B_RC -eq 0 ] && [ -x "$D/bench_bin" ]; then
    # Warm-up run
    timeout {run_timeout_s}s {taskset_prefix}"$D/bench_bin" >/dev/null 2>&1 || true
    python3 - << 'EOF_PY_{tag}'
import os, subprocess, sys, time
pin = {repr(taskset_prefix.split())}
cmd = pin + [os.path.join(os.environ["SANDBOX_DIR"], "bench_bin")]
for _ in range({bench_repeats}):
    t0 = time.perf_counter_ns()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout={run_timeout_s})
        dt_ns = time.perf_counter_ns() - t0
        out = p.stdout.decode("utf-8", errors="replace").strip()
        if p.returncode != 0:
            print(f"ERR:{{p.returncode}}")
        else:
            internal_ns = None
            for line in out.splitlines():
                if line.startswith("BENCH_NS:"):
                    try:
                        internal_ns = float(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
            if internal_ns is None and {str(use_harness)}:
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines:
                    try:
                        internal_ns = float(lines[-1])
                    except ValueError:
                        pass
            if internal_ns is not None and internal_ns > 0:
                print(f"INTERNAL:{{internal_ns:.4f}}")
            else:
                print(f"WALL:{{float(dt_ns):.4f}}")
    except subprocess.TimeoutExpired:
        print("ERR:TIMEOUT")
EOF_PY_{tag}
fi
"""

    script = f"""set -u
D=$(mktemp -d /tmp/local_ai_sandbox.XXXXXX)
cleanup() {{ rm -rf "$D"; }}
trap cleanup EXIT

cat << 'EOF_CAND_{tag}' > "$D/cand.{ext}"
{cand_src}
EOF_CAND_{tag}
{harness_heredoc}

set +e
{s1_compile_cmd}
echo "{m_s1c_rc}$S1C_RC"
echo "{m_s1c_err}"
cat "$D/s1.log" 2>/dev/null || true
echo "{m_s1r_rc}"

if [ $S1C_RC -ne 0 ]; then
    exit 0
fi

S1R_RC=0
if [ {"1" if do_verify_exec else "0"} -eq 1 ]; then
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \\
    ASAN_OPTIONS=halt_on_error=1:detect_leaks=0 \\
    timeout {run_timeout_s}s "$D/verify_bin" > "$D/s1r.log" 2>&1
    S1R_RC=$?
fi
echo "$S1R_RC"
echo "{m_s1r_out}"
cat "$D/s1r.log" 2>/dev/null || true
echo "{m_s2c_rc}"

if [ $S1R_RC -ne 0 ]; then
    exit 0
fi

# --- Stage 2: Clean -O3 -march=native (Isolated ASM & Vectorizer + Optional Pinned Bench) ---
timeout {compile_timeout_s}s {compiler} {std_flag} -O3 -march=native \\
    -fopt-info-vec-optimized -fopt-info-vec-missed \\
    -S -masm=intel "$D/cand.{ext}" -o "$D/cand.s" > "$D/s2vec.log" 2>&1
S2C_RC=$?
S2B_RC=0
{s2_bench_compile_cmd}
if [ $S2C_RC -eq 0 ] && [ $S2B_RC -ne 0 ]; then
    S2C_RC=$S2B_RC
fi
SIZE_TEXT=0
if [ $S2C_RC -eq 0 ]; then
    OBJ_FILE="$D/cand_bench.o"
    if [ ! -f "$OBJ_FILE" ]; then
        OBJ_FILE="$D/cand_o3.o"
        timeout {compile_timeout_s}s {compiler} {std_flag} -O3 -march=native -c "$D/cand.{ext}" -o "$OBJ_FILE" >/dev/null 2>&1 || true
    fi
    if [ -f "$OBJ_FILE" ] && command -v size >/dev/null 2>&1; then
        SIZE_TEXT=$(size "$OBJ_FILE" 2>/dev/null | awk 'NR==2{{print $1}}' || echo 0)
    fi
fi
echo "$S2C_RC"
echo "{m_s2_size}"
echo "$SIZE_TEXT"
echo "{m_s2_vec}"
cat "$D/s2vec.log" "$D/s2link.log" 2>/dev/null || true
echo "{m_s2_asm}"
if [ -f "$D/cand.s" ]; then
    cat "$D/cand.s"
fi
echo "{m_s2_bench}"
{bench_block}
echo "{m_end}"
"""

    total_budget_s = compile_timeout_s * 4 + run_timeout_s * (bench_repeats + 3) + 15
    try:
        proc = _run_wsl_script(script, timeout_s=total_budget_s)
    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _build_failed_result(
            target_lang=target_lang,
            std_flag=std_flag,
            toolchain=status["toolchain"],
            has_main=has_main,
            compiled=False,
            executed=False,
            warnings=0,
            stderr="WSL two-stage sandbox timed out.",
            sanitizer_passed=False,
            sanitizer_report="Stage 1/2 WSL execution timed out.",
            stage="timeout",
            elapsed_ms=elapsed_ms,
        )

    output = proc.stdout.decode("utf-8", errors="replace")
    raw_stderr = proc.stderr.decode("utf-8", errors="replace")

    s1c_rc_str = _parse_section(output, m_s1c_rc, m_s1c_err)
    s1c_log = _parse_section(output, m_s1c_err, m_s1r_rc)
    warnings_count = sum(1 for ln in s1c_log.splitlines() if _WARNING_LINE_PATTERN.search(ln))

    try:
        s1c_rc = int(s1c_rc_str.strip())
    except ValueError:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _build_failed_result(
            target_lang=target_lang,
            std_flag=std_flag,
            toolchain=status["toolchain"],
            has_main=has_main,
            compiled=False,
            executed=False,
            warnings=warnings_count,
            stderr=_trim_lines(s1c_log or raw_stderr or "Failed to parse Stage 1 compiler status."),
            sanitizer_passed=False,
            sanitizer_report="Stage 1 compile failed.",
            stage="stage1_compile",
            elapsed_ms=elapsed_ms,
        )

    if s1c_rc != 0:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reason = "Stage 1 compile timed out." if s1c_rc == 124 else "Stage 1 compile/warning gate failed."
        return _build_failed_result(
            target_lang=target_lang,
            std_flag=std_flag,
            toolchain=status["toolchain"],
            has_main=has_main,
            compiled=False,
            executed=False,
            warnings=warnings_count,
            stderr=_trim_lines(s1c_log or reason),
            sanitizer_passed=False,
            sanitizer_report=reason,
            stage="stage1_compile",
            elapsed_ms=elapsed_ms,
        )

    # Parse Stage 1 Runtime / Harness Verify
    s1r_rc_str = _parse_section(output, m_s1r_rc, m_s1r_out)
    s1r_out = _parse_section(output, m_s1r_out, m_s2c_rc)
    try:
        s1r_rc = int(s1r_rc_str.strip())
    except ValueError:
        s1r_rc = 1

    verify_token_required = bool(harness_code and "VERIFY_OK" in harness_code)
    verify_token_ok = (not verify_token_required) or ("VERIFY_OK" in s1r_out)
    has_sanitizer_err = bool(_SANITIZER_ERR_PATTERN.search(s1r_out))

    if do_verify_exec and (s1r_rc != 0 or not verify_token_ok or has_sanitizer_err):
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if s1r_rc == 124:
            reason = "Stage 1 verify timed out."
        elif has_sanitizer_err or s1r_rc != 0:
            reason = "Stage 1 ASan/UBSan or runtime verification failed."
        else:
            reason = "Harness did not emit VERIFY_OK."
        return _build_failed_result(
            target_lang=target_lang,
            std_flag=std_flag,
            toolchain=status["toolchain"],
            has_main=has_main,
            compiled=True,
            executed=True,
            warnings=warnings_count,
            stderr=_trim_lines(s1c_log),
            sanitizer_passed=False,
            sanitizer_report=_trim_lines(s1r_out or reason, max_lines=10, max_chars=1200),
            stage="stage1_verify",
            elapsed_ms=elapsed_ms,
        )

    sanitizer_passed: bool | None = True if do_verify_exec else None
    sanitizer_report = (
        f"Stage 1 ASan/UBSan + verify passed ({s1r_out.strip()[:200]})."
        if do_verify_exec
        else "Stage 1 -O1 + ASan/UBSan object compile passed (no main entrypoint)."
    )

    # Parse Stage 2 Clean -O3 Results
    s2c_rc_str = _parse_section(output, m_s2c_rc, m_s2_size)
    s2_size_str = _parse_section(output, m_s2_size, m_s2_vec)
    s2_vec_log = _parse_section(output, m_s2_vec, m_s2_asm)
    asm_text = _parse_section(output, m_s2_asm, m_s2_bench)
    bench_raw = _parse_section(output, m_s2_bench, m_end)

    try:
        s2c_rc = int(s2c_rc_str.strip())
    except ValueError:
        s2c_rc = 1

    if s2c_rc != 0:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _build_failed_result(
            target_lang=target_lang,
            std_flag=std_flag,
            toolchain=status["toolchain"],
            has_main=has_main,
            compiled=True,
            executed=do_verify_exec,
            warnings=warnings_count,
            stderr=_trim_lines(s2_vec_log or s1c_log),
            sanitizer_passed=sanitizer_passed,
            sanitizer_report="Stage 2 clean -O3 compilation failed.",
            stage="stage2_compile",
            elapsed_ms=elapsed_ms,
        )

    vec_opt_lines = [ln for ln in s2_vec_log.splitlines() if "optimized: loop vectorized" in ln.lower()]
    vec_missed_lines = [ln for ln in s2_vec_log.splitlines() if "missed:" in ln.lower()]
    try:
        text_bytes = int(s2_size_str.strip() or "0")
    except ValueError:
        text_bytes = 0
    asm_metrics, packed_simd = _parse_intel_assembly(asm_text, text_bytes=text_bytes)

    bench_info: dict[str, Any] | None = None
    if do_bench:
        samples_ns: list[float] = []
        timing_source = "process_wall"
        bench_errors: list[str] = []
        for ln in bench_raw.splitlines():
            ln = ln.strip()
            if ln.startswith("INTERNAL:"):
                try:
                    samples_ns.append(float(ln.split(":", 1)[1]))
                    timing_source = "internal_harness"
                except ValueError:
                    pass
            elif ln.startswith("WALL:"):
                try:
                    samples_ns.append(float(ln.split(":", 1)[1]))
                except ValueError:
                    pass
            elif ln.startswith("ERR:"):
                bench_errors.append(ln)

        if samples_ns:
            med_ns = statistics.median(samples_ns)
            bench_info = {
                "repeats": len(samples_ns),
                "pinned_core": int(pin_cpu_core) if status.get("taskset_supported") else None,
                "timing_source": timing_source,
                "median_us": round(med_ns / 1e3, 3),
                "median_ms": round(med_ns / 1e6, 4),
                "iqr_pct": _compute_iqr_pct(samples_ns, med_ns),
                "samples_us": [round(x / 1e3, 3) for x in samples_ns],
                "errors": bench_errors,
            }
        else:
            bench_info = {
                "repeats": 0,
                "pinned_core": int(pin_cpu_core) if status.get("taskset_supported") else None,
                "timing_source": "unavailable",
                "median_us": None,
                "median_ms": None,
                "iqr_pct": None,
                "samples_us": [],
                "errors": bench_errors or ["No benchmark samples recorded."],
            }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    hw_reward = _compute_hardware_reward(
        compiled=True,
        sanitizer_passed=sanitizer_passed,
        stage1_passed=True,
        simd_ratio=asm_metrics.simd_ratio,
        warnings=warnings_count,
    )

    stage1_safety = {
        "passed": True,
        "flags": (
            f"{std_flag} -O1 -g -march=native -Wall -Wextra"
            + (" -Werror" if strict_warnings else "")
            + (" -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer" if asan_ok else "")
        ),
        "asan_ubsan_enabled": asan_ok,
        "strict_warnings": bool(strict_warnings),
        "warnings": warnings_count,
        "executed": do_verify_exec,
        "sanitizer_passed": sanitizer_passed,
        "report": sanitizer_report,
    }
    stage2_perf = {
        "flags": f"{std_flag} -O3 -march=native -fopt-info-vec-optimized -fopt-info-vec-missed",
        "vec_loops": len(vec_opt_lines),
        "missed_vec_notes": _trim_lines("\n".join(vec_missed_lines), max_lines=6, max_chars=500),
        "packed_simd_insns": packed_simd,
        "asm_lines": asm_metrics.total_instructions,
        "stack_spills": asm_metrics.stack_spills,
        "text_bytes": asm_metrics.text_bytes,
        "assembly": asdict(asm_metrics),
        "benchmark": bench_info,
    }

    return {
        "success": True,
        "pipeline": "two_stage_wsl_gcc",
        "language": target_lang,
        "standard": std_flag.replace("-std=", ""),
        "toolchain": status["toolchain"],
        "has_main": has_main,
        "compiled": True,
        "executed": do_verify_exec,
        "compiler_warnings": warnings_count,
        "compiler_stderr": _trim_lines(s1c_log),
        "sanitizer_passed": sanitizer_passed,
        "sanitizer_report": sanitizer_report,
        "assembly": asdict(asm_metrics),
        "hardware_reward": hw_reward,
        "execution_time_ms": elapsed_ms,
        "stage1_safety": stage1_safety,
        "stage2_perf": stage2_perf,
        "comparison": None,
    }


def _build_failed_result(
    target_lang: str,
    std_flag: str,
    toolchain: str,
    has_main: bool,
    compiled: bool,
    executed: bool,
    warnings: int,
    stderr: str,
    sanitizer_passed: bool | None,
    sanitizer_report: str,
    stage: str,
    elapsed_ms: float,
) -> dict[str, Any]:
    return {
        "success": False,
        "pipeline": "two_stage_wsl_gcc",
        "language": target_lang,
        "standard": std_flag.replace("-std=", ""),
        "toolchain": toolchain,
        "has_main": has_main,
        "compiled": compiled,
        "executed": executed,
        "compiler_warnings": warnings,
        "compiler_stderr": stderr,
        "sanitizer_passed": sanitizer_passed,
        "sanitizer_report": sanitizer_report,
        "assembly": None,
        "hardware_reward": _compute_hardware_reward(compiled, sanitizer_passed, False, 0.0, warnings),
        "execution_time_ms": elapsed_ms,
        "stage1_safety": {
            "passed": False,
            "failed_at": stage,
            "warnings": warnings,
            "executed": executed,
            "sanitizer_passed": sanitizer_passed,
            "report": sanitizer_report,
        },
        "stage2_perf": None,
        "comparison": None,
    }


def verify_two_stage(
    code: str,
    lang: str = "c",
    execute_if_main: bool = True,
    strict_warnings: bool = False,
    benchmark: bool = False,
    bench_repeats: int = 7,
    pin_cpu_core: int = 2,
    baseline_code: str | None = None,
    harness_code: str | None = None,
    compile_timeout_s: int = 20,
    run_timeout_s: int = 10,
) -> dict[str, Any]:
    """Run permanent 2-stage WSL GCC verification, isolated ASM profiling, and optional benchmark."""
    status = get_two_stage_sandbox_status()
    if not status.get("available"):
        raise RuntimeError(status.get("error") or "WSL GCC toolchain is unavailable.")

    extracted_lang, clean_code = _extract_fenced_code(code)
    target_lang, std_flag = _detect_language(clean_code, hint=extracted_lang or lang)

    if _is_empty_or_trivial(clean_code):
        return _build_failed_result(
            target_lang=target_lang,
            std_flag=std_flag,
            toolchain=status["toolchain"],
            has_main=False,
            compiled=False,
            executed=False,
            warnings=0,
            stderr="No executable or declarations found in code.",
            sanitizer_passed=False,
            sanitizer_report="Rejected: No executable or declarations found in code.",
            stage="input_guard",
            elapsed_ms=0.0,
        )

    repeats = max(3, min(21, int(bench_repeats)))
    run_bench = bool(benchmark or baseline_code is not None)

    cand_res = _evaluate_candidate_in_wsl(
        code=clean_code,
        target_lang=target_lang,
        std_flag=std_flag,
        status=status,
        execute_if_main=execute_if_main,
        strict_warnings=strict_warnings,
        run_benchmark=run_bench,
        bench_repeats=repeats,
        pin_cpu_core=pin_cpu_core,
        harness_code=harness_code,
        compile_timeout_s=max(5, int(compile_timeout_s)),
        run_timeout_s=max(2, int(run_timeout_s)),
    )

    if baseline_code and cand_res["success"]:
        b_extracted_lang, b_clean_code = _extract_fenced_code(baseline_code)
        b_lang, b_std = _detect_language(b_clean_code, hint=b_extracted_lang or lang)
        if not _is_empty_or_trivial(b_clean_code):
            base_res = _evaluate_candidate_in_wsl(
                code=b_clean_code,
                target_lang=b_lang,
                std_flag=b_std,
                status=status,
                execute_if_main=execute_if_main,
                strict_warnings=False,
                run_benchmark=True,
                bench_repeats=repeats,
                pin_cpu_core=pin_cpu_core,
                harness_code=harness_code,
                compile_timeout_s=max(5, int(compile_timeout_s)),
                run_timeout_s=max(2, int(run_timeout_s)),
            )
            c_bench = (cand_res.get("stage2_perf") or {}).get("benchmark") or {}
            b_bench = (base_res.get("stage2_perf") or {}).get("benchmark") or {}
            c_med = c_bench.get("median_us")
            b_med = b_bench.get("median_us")
            if base_res["success"] and c_med and b_med:
                speedup = float(b_med) / max(float(c_med), 1e-6)
                vec_loops = int((cand_res.get("stage2_perf") or {}).get("vec_loops", 0))
                cand_asm = int((cand_res.get("stage2_perf") or {}).get("asm_lines", 1))
                base_asm = int((base_res.get("stage2_perf") or {}).get("asm_lines", 1))
                vec_bonus = min(0.05, 0.01 * vec_loops)
                bloat_ratio = cand_asm / max(1, base_asm)
                bloat_penalty = max(0.0, (bloat_ratio - 2.5) * 0.02)
                score = speedup + vec_bonus - bloat_penalty
                cand_res["comparison"] = {
                    "baseline_ok": True,
                    "baseline_median_us": round(float(b_med), 3),
                    "baseline_iqr_pct": b_bench.get("iqr_pct"),
                    "baseline_asm_lines": base_asm,
                    "baseline_vec_loops": int((base_res.get("stage2_perf") or {}).get("vec_loops", 0)),
                    "baseline_packed_simd": int((base_res.get("stage2_perf") or {}).get("packed_simd_insns", 0)),
                    "candidate_median_us": round(float(c_med), 3),
                    "candidate_iqr_pct": c_bench.get("iqr_pct"),
                    "candidate_asm_lines": cand_asm,
                    "speedup": round(speedup, 3),
                    "score": round(score, 3),
                    "is_elite": speedup >= 1.03,
                }
            else:
                cand_res["comparison"] = {
                    "baseline_ok": False,
                    "error": base_res.get("sanitizer_report") or base_res.get("compiler_stderr") or "Baseline evaluation failed.",
                }

    return cand_res


def evaluate_cpp_batch_two_stage(
    candidates: list[str],
    lang: str = "cpp",
    harness_code: str = "",
    strict_warnings: bool = False,
    bench_repeats: int = 5,
    pin_cpu_core: int = 2,
    compile_timeout_s: int = 20,
    run_timeout_s: int = 10,
) -> list[dict[str, Any]]:
    """Compile a batch of C/C++ candidates in parallel inside WSL, then verify/benchmark strictly serially."""
    if not candidates:
        return []
    if len(candidates) == 1 or not harness_code or not harness_code.strip():
        return [
            verify_two_stage(
                code=c,
                lang=lang,
                execute_if_main=True,
                strict_warnings=strict_warnings,
                benchmark=True,
                bench_repeats=bench_repeats,
                pin_cpu_core=pin_cpu_core,
                harness_code=harness_code or None,
                compile_timeout_s=compile_timeout_s,
                run_timeout_s=run_timeout_s,
            )
            for c in candidates
        ]

    status = get_two_stage_sandbox_status()
    if not status.get("available"):
        raise RuntimeError(status.get("error") or "WSL GCC toolchain is unavailable.")

    repeats = max(3, min(21, int(bench_repeats)))
    c_to = max(5, int(compile_timeout_s))
    r_to = max(2, int(run_timeout_s))
    first_lang, first_std = _detect_language(candidates[0], hint=lang)
    target_lang = first_lang
    std_flag = first_std
    compiler = "g++" if target_lang == "cpp" else "gcc"
    ext = "cpp" if target_lang == "cpp" else "c"

    h_lang, h_std = _detect_language(harness_code, hint="cpp")
    h_compiler = "g++" if h_lang == "cpp" else "gcc"
    h_ext = "cpp" if h_lang == "cpp" else "c"
    link_compiler = "g++" if ("cpp" in (target_lang, h_lang)) else "gcc"

    asan_ok = bool(status["asan_cpp_supported"] if target_lang == "cpp" else status["asan_c_supported"])
    asan_flag = (
        "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer "
        if asan_ok
        else ""
    )
    werror_flag = "-Werror " if strict_warnings else ""
    taskset_prefix = f"taskset -c {int(pin_cpu_core)} " if status.get("taskset_supported") else ""

    clean_harness = harness_code.replace("\r\n", "\n")
    h_key = hashlib.sha256(f"{h_compiler}|{h_std}|{asan_flag}|{clean_harness}".encode("utf-8")).hexdigest()[:24]
    h_cache_dir = f"/tmp/local_ai_hcache/{h_key}"
    tag = uuid.uuid4().hex
    verify_token_required = "VERIFY_OK" in clean_harness
    do_bench = "MODE_BENCH" in clean_harness

    cand_writes: list[str] = []
    for idx, raw_code in enumerate(candidates):
        _, clean_c = _extract_fenced_code(raw_code)
        wrapped = _wrap_harness_candidate(clean_c.replace("\r\n", "\n"), target_lang)
        cand_writes.append(
            f"cat << 'EOF_CAND_{idx}_{tag}' > \"$D/cand_{idx}.{ext}\"\n{wrapped}\nEOF_CAND_{idx}_{tag}\n"
        )

    n_cand = len(candidates)
    script = f"""set -u
D=$(mktemp -d /tmp/local_ai_batch.XXXXXX)
cleanup() {{ rm -rf "$D"; }}
trap cleanup EXIT

HCACHE="{h_cache_dir}"
mkdir -p "$HCACHE"
if [ ! -f "$HCACHE/harness_verify.o" ] || [ ! -f "$HCACHE/harness_bench.o" ]; then
    cat << 'EOF_HARNESS_{tag}' > "$D/harness.{h_ext}"
{clean_harness}
EOF_HARNESS_{tag}
fi

set +e
if [ ! -f "$HCACHE/harness_verify.o" ]; then
    timeout {c_to}s {h_compiler} {h_std} -O1 -g -march=native {asan_flag}-DMODE_VERIFY -c "$D/harness.{h_ext}" -o "$HCACHE/harness_verify.o.tmp.$$" > "$D/hv.log" 2>&1
    if [ $? -eq 0 ]; then
        mv -f "$HCACHE/harness_verify.o.tmp.$$" "$HCACHE/harness_verify.o"
    else
        rm -f "$HCACHE/harness_verify.o.tmp.$$"
        echo "__{tag}_HARNESS_FAIL__"
        cat "$D/hv.log"
        exit 0
    fi
fi
if [ {1 if do_bench else 0} -eq 1 ] && [ ! -f "$HCACHE/harness_bench.o" ]; then
    timeout {c_to}s {h_compiler} {h_std} -O3 -march=native -DMODE_BENCH -c "$D/harness.{h_ext}" -o "$HCACHE/harness_bench.o.tmp.$$" > "$D/hb.log" 2>&1
    if [ $? -eq 0 ]; then
        mv -f "$HCACHE/harness_bench.o.tmp.$$" "$HCACHE/harness_bench.o"
    else
        rm -f "$HCACHE/harness_bench.o.tmp.$$"
    fi
fi

{''.join(cand_writes)}

compile_one() {{
    local i="$1"
    timeout {c_to}s {compiler} {std_flag} -O1 -g -march=native -Wall -Wextra {werror_flag}{asan_flag}-c "$D/cand_${{i}}.{ext}" -o "$D/cv_${{i}}.o" > "$D/s1_${{i}}.log" 2>&1
    local rc1=$?
    if [ $rc1 -eq 0 ]; then
        timeout {c_to}s {link_compiler} {asan_flag}"$D/cv_${{i}}.o" "$HCACHE/harness_verify.o" -lm -o "$D/verify_${{i}}" >> "$D/s1_${{i}}.log" 2>&1
        rc1=$?
    fi
    echo "$rc1" > "$D/s1c_rc_${{i}}"

    local rc2=1
    if [ $rc1 -eq 0 ]; then
        timeout {c_to}s {compiler} {std_flag} -O3 -march=native -fopt-info-vec-optimized -fopt-info-vec-missed -S -masm=intel "$D/cand_${{i}}.{ext}" -o "$D/cand_${{i}}.s" > "$D/s2v_${{i}}.log" 2>&1
        rc2=$?
        if [ $rc2 -eq 0 ] && [ {1 if do_bench else 0} -eq 1 ] && [ -f "$HCACHE/harness_bench.o" ]; then
            timeout {c_to}s {compiler} {std_flag} -O3 -march=native -c "$D/cand_${{i}}.{ext}" -o "$D/cb_${{i}}.o" > "$D/s2l_${{i}}.log" 2>&1
            rc2=$?
            if [ $rc2 -eq 0 ]; then
                timeout {c_to}s {link_compiler} -O3 -march=native "$D/cb_${{i}}.o" "$HCACHE/harness_bench.o" -lm -o "$D/bench_${{i}}" >> "$D/s2l_${{i}}.log" 2>&1
                rc2=$?
            fi
        fi
        local sz=0
        if [ $rc2 -eq 0 ]; then
            if [ ! -f "$D/cb_${{i}}.o" ]; then
                timeout {c_to}s {compiler} {std_flag} -O3 -march=native -c "$D/cand_${{i}}.{ext}" -o "$D/cb_${{i}}.o" >/dev/null 2>&1 || true
            fi
            if [ -f "$D/cb_${{i}}.o" ] && command -v size >/dev/null 2>&1; then
                sz=$(size "$D/cb_${{i}}.o" 2>/dev/null | awk 'NR==2{{print $1}}' || echo 0)
            fi
        fi
        echo "$sz" > "$D/sz_${{i}}"
    fi
    echo "$rc2" > "$D/s2c_rc_${{i}}"
}}

for i in $(seq 0 {n_cand - 1}); do
    while [ $(jobs -rp | wc -l) -ge 4 ]; do
        sleep 0.03
    done
    compile_one "$i" &
done
wait

for i in $(seq 0 {n_cand - 1}); do
    echo "__{tag}_ITEM_${{i}}__"
    S1C_RC=$(cat "$D/s1c_rc_${{i}}" 2>/dev/null || echo 1)
    echo "__{tag}_S1C_RC__$S1C_RC"
    echo "__{tag}_S1C_LOG__"
    cat "$D/s1_${{i}}.log" 2>/dev/null || true
    if [ "$S1C_RC" -eq 0 ]; then
        UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \\
        ASAN_OPTIONS=halt_on_error=1:detect_leaks=0 \\
        timeout {r_to}s "$D/verify_${{i}}" > "$D/s1r_${{i}}.log" 2>&1
        S1R_RC=$?
        echo "__{tag}_S1R_RC__$S1R_RC"
        echo "__{tag}_S1R_OUT__"
        cat "$D/s1r_${{i}}.log" 2>/dev/null || true
        if [ "$S1R_RC" -eq 0 ]; then
            S2C_RC=$(cat "$D/s2c_rc_${{i}}" 2>/dev/null || echo 1)
            echo "__{tag}_S2C_RC__$S2C_RC"
            echo "__{tag}_S2_SIZE__$(cat "$D/sz_${{i}}" 2>/dev/null || echo 0)"
            echo "__{tag}_S2_VEC__"
            cat "$D/s2v_${{i}}.log" "$D/s2l_${{i}}.log" 2>/dev/null || true
            echo "__{tag}_S2_ASM__"
            cat "$D/cand_${{i}}.s" 2>/dev/null || true
            echo "__{tag}_S2_BENCH__"
            if [ "$S2C_RC" -eq 0 ] && [ -x "$D/bench_${{i}}" ]; then
                export BATCH_BIN="$D/bench_${{i}}"
                timeout {r_to}s {taskset_prefix}"$BATCH_BIN" >/dev/null 2>&1 || true
                python3 - << 'EOF_BPY_{tag}'
import os, subprocess, time
pin = {repr(taskset_prefix.split())}
cmd = pin + [os.environ["BATCH_BIN"]]
for _ in range({repeats}):
    t0 = time.perf_counter_ns()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout={r_to})
        dt_ns = time.perf_counter_ns() - t0
        out = p.stdout.decode("utf-8", errors="replace").strip()
        if p.returncode != 0:
            print(f"ERR:{{p.returncode}}")
        else:
            internal_ns = None
            for line in out.splitlines():
                if line.startswith("BENCH_NS:"):
                    try:
                        internal_ns = float(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
            if internal_ns is None:
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines:
                    try:
                        internal_ns = float(lines[-1])
                    except ValueError:
                        pass
            print(f"INTERNAL:{{internal_ns:.4f}}" if (internal_ns is not None and internal_ns > 0) else f"WALL:{{float(dt_ns):.4f}}")
    except subprocess.TimeoutExpired:
        print("ERR:TIMEOUT")
EOF_BPY_{tag}
            fi
        fi
    fi
    echo "__{tag}_ITEM_END_${{i}}__"
done
"""

    budget_s = c_to * 3 + n_cand * r_to * (repeats + 2) + 25
    t0 = time.perf_counter()
    proc = _run_wsl_script(script, timeout_s=budget_s)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    output = proc.stdout.decode("utf-8", errors="replace")

    if f"__{tag}_HARNESS_FAIL__" in output:
        err_tail = output.split(f"__{tag}_HARNESS_FAIL__", 1)[1].strip()
        fail_res = _build_failed_result(
            target_lang, std_flag, status["toolchain"], True, False, False, 0,
            _trim_lines(err_tail or "Harness compile failed"), False, "Harness compile failed",
            "stage1_compile", total_ms,
        )
        return [dict(fail_res) for _ in candidates]

    results: list[dict[str, Any]] = []
    per_item_ms = round(total_ms / max(1, n_cand), 2)
    for idx in range(n_cand):
        block = _parse_section(output, f"__{tag}_ITEM_{idx}__", f"__{tag}_ITEM_END_{idx}__")
        s1c_str = _parse_section(block, f"__{tag}_S1C_RC__", f"__{tag}_S1C_LOG__")
        m_s1r = f"__{tag}_S1R_RC__"
        s1c_log = _parse_section(block, f"__{tag}_S1C_LOG__", m_s1r) if m_s1r in block else block.split(f"__{tag}_S1C_LOG__", 1)[-1].strip()
        warnings_count = sum(1 for ln in s1c_log.splitlines() if _WARNING_LINE_PATTERN.search(ln))
        try:
            s1c_rc = int(s1c_str.strip())
        except ValueError:
            s1c_rc = 1

        if s1c_rc != 0:
            reason = "Stage 1 compile timed out." if s1c_rc == 124 else "Stage 1 compile/warning gate failed."
            results.append(
                _build_failed_result(
                    target_lang, std_flag, status["toolchain"], True, False, False, warnings_count,
                    _trim_lines(s1c_log or reason), False, reason, "stage1_compile", per_item_ms,
                )
            )
            continue

        s1r_str = _parse_section(block, f"__{tag}_S1R_RC__", f"__{tag}_S1R_OUT__")
        m_s2c = f"__{tag}_S2C_RC__"
        s1r_out = _parse_section(block, f"__{tag}_S1R_OUT__", m_s2c) if m_s2c in block else block.split(f"__{tag}_S1R_OUT__", 1)[-1].strip()
        try:
            s1r_rc = int(s1r_str.strip())
        except ValueError:
            s1r_rc = 1
        token_ok = (not verify_token_required) or ("VERIFY_OK" in s1r_out)
        has_san = bool(_SANITIZER_ERR_PATTERN.search(s1r_out))

        if s1r_rc != 0 or not token_ok or has_san:
            reason = "Stage 1 ASan/UBSan or runtime verification failed." if token_ok else "Harness did not emit VERIFY_OK."
            results.append(
                _build_failed_result(
                    target_lang, std_flag, status["toolchain"], True, True, True, warnings_count,
                    _trim_lines(s1c_log), False, _trim_lines(s1r_out or reason, max_lines=10, max_chars=1200),
                    "stage1_verify", per_item_ms,
                )
            )
            continue

        s2c_str = _parse_section(block, f"__{tag}_S2C_RC__", f"__{tag}_S2_SIZE__")
        s2_size_str = _parse_section(block, f"__{tag}_S2_SIZE__", f"__{tag}_S2_VEC__")
        s2_vec = _parse_section(block, f"__{tag}_S2_VEC__", f"__{tag}_S2_ASM__")
        asm_text = _parse_section(block, f"__{tag}_S2_ASM__", f"__{tag}_S2_BENCH__")
        bench_raw = block.split(f"__{tag}_S2_BENCH__", 1)[-1].strip() if f"__{tag}_S2_BENCH__" in block else ""

        try:
            s2c_rc = int(s2c_str.strip())
        except ValueError:
            s2c_rc = 1
        if s2c_rc != 0:
            results.append(
                _build_failed_result(
                    target_lang, std_flag, status["toolchain"], True, True, True, warnings_count,
                    _trim_lines(s2_vec or s1c_log), True, "Stage 2 clean -O3 compilation failed.",
                    "stage2_compile", per_item_ms,
                )
            )
            continue

        try:
            text_bytes = int(s2_size_str.strip() or "0")
        except ValueError:
            text_bytes = 0
        asm_metrics, packed_simd = _parse_intel_assembly(asm_text, text_bytes=text_bytes)
        vec_opt_lines = [ln for ln in s2_vec.splitlines() if "optimized: loop vectorized" in ln.lower()]
        samples_ns: list[float] = []
        timing_source = "process_wall"
        bench_errors: list[str] = []
        for ln in bench_raw.splitlines():
            s = ln.strip()
            if s.startswith("INTERNAL:"):
                samples_ns.append(float(s.split(":", 1)[1]))
                timing_source = "internal_harness"
            elif s.startswith("WALL:"):
                samples_ns.append(float(s.split(":", 1)[1]))
            elif s.startswith("ERR:"):
                bench_errors.append(s)

        bench_info: dict[str, Any] | None = None
        if do_bench:
            if samples_ns:
                med_ns = statistics.median(samples_ns)
                bench_info = {
                    "repeats": len(samples_ns),
                    "pinned_core": int(pin_cpu_core) if status.get("taskset_supported") else None,
                    "timing_source": timing_source,
                    "median_us": round(med_ns / 1e3, 3),
                    "median_ms": round(med_ns / 1e6, 4),
                    "iqr_pct": _compute_iqr_pct(samples_ns, med_ns),
                    "samples_us": [round(x / 1e3, 3) for x in samples_ns],
                    "errors": bench_errors,
                }
            else:
                bench_info = {
                    "repeats": 0,
                    "median_us": None,
                    "timing_source": "unavailable",
                    "errors": bench_errors or ["No benchmark samples recorded."],
                }

        results.append(
            {
                "success": True,
                "pipeline": "two_stage_wsl_gcc",
                "language": target_lang,
                "standard": std_flag.replace("-std=", ""),
                "toolchain": status["toolchain"],
                "has_main": True,
                "compiled": True,
                "executed": True,
                "compiler_warnings": warnings_count,
                "compiler_stderr": _trim_lines(s1c_log),
                "sanitizer_passed": True,
                "sanitizer_report": f"Stage 1 ASan/UBSan + verify passed ({s1r_out.strip()[:200]}).",
                "assembly": asdict(asm_metrics),
                "hardware_reward": _compute_hardware_reward(True, True, True, asm_metrics.simd_ratio, warnings_count),
                "execution_time_ms": per_item_ms,
                "stage1_safety": {"passed": True, "warnings": warnings_count, "executed": True, "sanitizer_passed": True},
                "stage2_perf": {
                    "vec_loops": len(vec_opt_lines),
                    "packed_simd_insns": packed_simd,
                    "asm_lines": asm_metrics.total_instructions,
                    "stack_spills": asm_metrics.stack_spills,
                    "text_bytes": asm_metrics.text_bytes,
                    "assembly": asdict(asm_metrics),
                    "benchmark": bench_info,
                },
                "comparison": None,
            }
        )

    return results
