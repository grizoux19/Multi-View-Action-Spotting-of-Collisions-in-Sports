import argparse
import io
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SPORTS = {
    "Ball Hockey": "ball_hockey",
    "Ice Skating": "ice_skating",
    "Karate":      "karate",
    "Phys Ed":     "phys_ed",
}
TOLERANCES = [10, 15, 30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nms_gap",    type=int,   default=30)
    ap.add_argument("--nms_type",   default="gap", choices=["gap", "fixed"])
    ap.add_argument("--margin",     type=float, default=0.05)
    ap.add_argument("--conf_depth", type=float, default=0.3)
    ap.add_argument("--tols",       type=int,   nargs="+", default=TOLERANCES)
    ap.add_argument("--skip_detect", action="store_true",
                    help="Sauter la détection (utiliser les prédictions existantes)")
    args = ap.parse_args()

    start_time = time.time()
    results = {}

    for label, key in SPORTS.items():
        print(f"\n{'='*55}")
        print(f"  {label}")
        print(f"{'='*55}")

        if not args.skip_detect:
            cmd = [
                sys.executable, "detect_collisions.py",
                "--sport",      key,
                "--margin",     str(args.margin),
                "--conf_depth", str(args.conf_depth),
            ]
            ret = subprocess.run(cmd, check=False)
            if ret.returncode != 0:
                print(f"  [ERREUR] detect_collisions.py ({key})", file=sys.stderr)
                results[label] = [0.0] * len(args.tols)
                continue

        pred_file = Path(f"predictions/{key}_preds.json")
        if not pred_file.exists():
            print(f"  [SKIP] {pred_file} introuvable")
            results[label] = [0.0] * len(args.tols)
            continue

        cmd_eval = [
            sys.executable, "evaluate.py",
            "--sport",    key,
            "--tols",     *[str(t) for t in args.tols],
            "--gap",      str(args.nms_gap),
            "--nms_type", args.nms_type,
        ]
        proc = subprocess.run(
            cmd_eval,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        print(proc.stdout)
        if proc.returncode != 0:
            print(f"  [ERREUR] evaluate.py:\n{proc.stderr}", file=sys.stderr)

        aps = []
        for tol in args.tols:
            m = re.search(rf"^\s+{tol}f\s+([\d.]+)", proc.stdout, re.MULTILINE)
            aps.append(float(m.group(1)) if m else 0.0)
        results[label] = aps

    headers = ["Sport"] + [f"AP@{t}f" for t in args.tols] + ["Avg mAP"]
    rows = []
    for label, aps in results.items():
        avg = float(np.mean(aps))
        rows.append([label] + [f"{ap*100:.2f}%" for ap in aps] + [f"{avg*100:.2f}%"])

    avg_per_tol = [float(np.mean([results[l][i] for l in results])) for i in range(len(args.tols))]
    overall_avg = float(np.mean(avg_per_tol))
    rows.append(["MOYENNE"] + [f"{a*100:.2f}%" for a in avg_per_tol] + [f"{overall_avg*100:.2f}%"])

    elapsed   = time.time() - start_time
    elapsed_s = f"{int(elapsed // 60)}m {int(elapsed % 60)}s"
    run_date  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n{'='*55}")
    print("  RÉSULTATS FINAUX")
    print(f"{'='*55}")

    if HAS_TABULATE:
        table_str = tabulate(rows, headers=headers, tablefmt="rounded_outline")
    else:
        col_w = 12
        table_str = "  " + "  ".join(h.ljust(col_w) for h in headers) + "\n"
        for row in rows:
            table_str += "  " + "  ".join(str(c).ljust(col_w) for c in row) + "\n"

    print(table_str)
    print(f"  Durée : {elapsed_s}  |  {run_date}")
    print(f"  NMS   : type={args.nms_type}  gap={args.nms_gap}f")

    out_path = Path(f"results_{args.nms_type}_gap{args.nms_gap}.txt")
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"Date       : {run_date}\n")
        f.write(f"Durée      : {elapsed_s}\n")
        f.write(f"NMS        : type={args.nms_type}  gap={args.nms_gap}f\n")
        f.write(f"Tolerances : {args.tols} frames\n\n")
        f.write(table_str)
        f.write("\n")
    print(f"\n  → {out_path.resolve()}")


if __name__ == "__main__":
    main()
