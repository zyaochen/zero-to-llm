#!/usr/bin/env python3
"""Run every chapter script and compare its stdout with the output printed in the book.

Usage:
  python3 tools/verify.py                        # all chapters, exact text match
  python3 tools/verify.py 01-matmul 07           # selected chapters
  python3 tools/verify.py --float-tol 1e-4       # allow cross-platform float ULP drift

Each NN-*/exKK.py runs in a fresh temporary directory (300 s limit) with
PYTHONHASHSEED=0 and OMP_NUM_THREADS=1. By default it requires an exact line-by-line
match against exKK.out.txt (ignoring trailing whitespace). With --float-tol EPS,
non-float tokens must still match byte-for-byte while floating-point tokens may vary
within relative/absolute tolerance EPS (or +/-1 at the printed decimal place) to
accommodate x86_64 vs arm64 BLAS rounding in CI.
"""
import argparse
import glob
import math
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?(?:\d+\.\d+|\d+(?:\.\d+)?[eE][+-]?\d+))(?![A-Za-z0-9_])")


def norm(s):
    return "\n".join(line.rstrip() for line in s.strip("\n").splitlines())


def chapters(args):
    dirs = sorted(d for d in glob.glob(os.path.join(ROOT, "[0-3][0-9]-*")) if os.path.isdir(d))
    if not args:
        return dirs
    return [
        d
        for d in dirs
        if any(os.path.basename(d) == a or os.path.basename(d).startswith(a + "-") for a in args)
    ]


def _printed_ulp(tok):
    """Return 1 unit in the last printed decimal place of a float token."""
    low = tok.lower()
    if "e" in low:
        mant, exp = low.split("e", 1)
        dec = len(mant.split(".", 1)[1]) if "." in mant else 0
        return 10.0 ** (int(exp) - dec)
    dec = len(tok.split(".", 1)[1]) if "." in tok else 0
    return 10.0 ** (-dec)


def compare_lines(want_lines, got_lines, float_tol=None):
    """Return (ok, drift_count, diff_message)."""
    if want_lines == got_lines:
        return True, 0, None
    if float_tol is None:
        i = next(
            idx
            for idx in range(max(len(want_lines), len(got_lines)))
            if idx >= len(want_lines) or idx >= len(got_lines) or want_lines[idx] != got_lines[idx]
        )
        w = want_lines[i] if i < len(want_lines) else "<none>"
        g = got_lines[i] if i < len(got_lines) else "<none>"
        return False, 0, f"line {i + 1}: expected {w!r}, got {g!r}"

    if len(want_lines) != len(got_lines):
        i = min(len(want_lines), len(got_lines))
        w = want_lines[i] if i < len(want_lines) else "<none>"
        g = got_lines[i] if i < len(got_lines) else "<none>"
        return False, 0, f"line {i + 1}: expected {w!r}, got {g!r}"

    drift = 0
    for idx, (wl, gl) in enumerate(zip(want_lines, got_lines)):
        if wl == gl:
            continue
        w_parts = FLOAT_RE.split(wl)
        g_parts = FLOAT_RE.split(gl)
        # Non-float text segments (even indices) must match byte-for-byte
        if len(w_parts) != len(g_parts) or w_parts[0::2] != g_parts[0::2]:
            return False, drift, f"line {idx + 1}: expected {wl!r}, got {gl!r}"
        for wt, gt in zip(w_parts[1::2], g_parts[1::2]):
            if wt == gt:
                continue
            wv, gv = float(wt), float(gt)
            ulp = max(_printed_ulp(wt), _printed_ulp(gt))
            if not (math.isclose(wv, gv, rel_tol=float_tol, abs_tol=max(float_tol, 1.5 * ulp))):
                return False, drift, f"line {idx + 1}: float {wt} vs {gt} exceeds tol={float_tol}"
            drift += 1
    return True, drift, None


def run(script):
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"}
        try:
            r = subprocess.run(
                [sys.executable, script],
                check=False,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=300,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return None, "timeout after 300 s"
        if r.returncode != 0:
            tail = r.stderr.strip().splitlines()[-1:] or ["(no stderr)"]
            return None, f"exit {r.returncode}: {tail[0]}"
        return r.stdout, None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify chapter scripts against exKK.out.txt")
    parser.add_argument("chapters", nargs="*", help="Chapter dir names or numbers (default: all)")
    parser.add_argument(
        "--float-tol",
        type=float,
        default=None,
        help="Allow relative/absolute float drift up to this tolerance (non-float text stays exact)",
    )
    args = parser.parse_args(argv)

    failed = total = 0
    for d in chapters(args.chapters):
        for script in sorted(glob.glob(os.path.join(d, "ex[0-9][0-9].py"))):
            total += 1
            rel = os.path.relpath(script, ROOT)
            out, err = run(script)
            with open(script[:-3] + ".out.txt", encoding="utf-8") as fh:
                want = fh.read()
            if err:
                failed += 1
                print(f"FAIL {rel}: {err}")
                continue
            ok, drift, diff = compare_lines(
                norm(want).splitlines(), norm(out).splitlines(), float_tol=args.float_tol
            )
            if ok:
                if drift:
                    print(f"WARN {rel} (passed with {drift} float ULP diff(s), tol={args.float_tol})")
                else:
                    print(f"PASS {rel}")
            else:
                failed += 1
                print(f"FAIL {rel}: {diff}")
    print(f"{total - failed}/{total} scripts match the book")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
