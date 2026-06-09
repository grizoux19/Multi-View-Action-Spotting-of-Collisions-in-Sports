import argparse
import io
import re
import sys
import subprocess
import time
import numpy as np
from datetime import datetime
from pathlib import Path
from tabulate import tabulate

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SPORTS = {
    "Ball Hockey": "ball_hockey",
    "Ice Skating": "ice_skating",
    "Karate":      "karate",
    "Phys Ed":     "phys_ed",
}
TOLERANCES = [10, 15, 30]


def set_active(filepath: str, value: str):
    text = Path(filepath).read_text(encoding='utf-8')
    text = re.sub(r'^ACTIVE = ".*?"', f'ACTIVE = "{value}"', text, flags=re.MULTILINE)
    Path(filepath).write_text(text, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', action='store_true', help='générer les vidéos annotées')
    args = ap.parse_args()

    start_time = time.time()
    results = {}

    for label, key in SPORTS.items():
        print(f"\n{'='*55}")
        print(f"  {label}")
        print(f"{'='*55}")

        cmd = [sys.executable, 'fall_detector.py', '--sport', key]
        if not args.video:
            cmd.append('--no-video')
        subprocess.run(cmd, check=True)

        set_active('evaluate.py', key)
        proc = subprocess.run(
            [sys.executable, 'evaluate.py'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        print(proc.stdout)
        if proc.returncode != 0:
            print(f"  [ERREUR] evaluate.py:\n{proc.stderr}", file=sys.stderr)

        aps = []
        for tol in TOLERANCES:
            match = re.search(rf'^\s+{tol}f\s+([\d.]+)', proc.stdout, re.MULTILINE)
            aps.append(float(match.group(1)) if match else 0.0)
        results[label] = aps

    headers = ["Sport"] + [f"AP@{t}f" for t in TOLERANCES] + ["Avg mAP"]
    rows = []
    for label, aps in results.items():
        avg = float(np.mean(aps))
        rows.append([label] + [f"{ap*100:.2f}%" for ap in aps] + [f"{avg*100:.2f}%"])

    avg_per_tol = [float(np.mean([results[l][i] for l in results])) for i in range(len(TOLERANCES))]
    overall_avg = float(np.mean(avg_per_tol))
    rows.append(["MOYENNE"] + [f"{a*100:.2f}%" for a in avg_per_tol] + [f"{overall_avg*100:.2f}%"])

    elapsed   = time.time() - start_time
    elapsed_s = f"{int(elapsed // 60)}m {int(elapsed % 60)}s"
    run_date  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    table_str = tabulate(rows, headers=headers, tablefmt="rounded_outline")

    print(f"\n{'='*55}")
    print("  RÉSULTATS FINAUX")
    print(f"{'='*55}")
    print(table_str)
    print(f"\n  Durée totale : {elapsed_s}  |  {run_date}")

    out_path = Path("results.txt")
    with out_path.open('w', encoding='utf-8') as f:
        f.write(f"Date        : {run_date}\n")
        f.write(f"Durée       : {elapsed_s}\n")
        f.write(f"Tolerances  : {TOLERANCES} frames\n")
        f.write("\n")
        f.write(table_str)
        f.write("\n")
    print(f"\n  Résultats sauvegardés -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
