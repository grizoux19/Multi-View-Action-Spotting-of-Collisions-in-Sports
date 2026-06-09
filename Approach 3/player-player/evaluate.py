import argparse
import json
import numpy as np
from pathlib import Path

GT_PATH    = "test.json"
GT_LABEL   = "player-player"

CONFIGS = {
    "ball_hockey": {
        "pred":      "predictions/ball_hockey_preds.json",
        "video_key": "Ball Hockey/Ball Hockey Video 2024-03-02, 10 13 42 AM D",
    },
    "ice_skating": {
        "pred":      "predictions/ice_skating_preds.json",
        "video_key": "Ice_Skating/Ice Skating Jan 13 2024 Camera 2 C",
    },
    "karate": {
        "pred":      "predictions/karate_preds.json",
        "video_key": "Karate/Karate 5 Camera2 Video 2024-02-08, 19 05 35 F",
    },
    "phys_ed": {
        "pred":      "predictions/phys_ed_preds.json",
        "video_key": "Physical_Education/Physical_Education_Gr5_30_May_2024_Camera_2A_converted E",
    },
}

ACTIVE          = "karate"
DEFAULT_TOLS    = [10, 15, 30]
GAP_THR_FRAMES  = 10

def temporal_nms(frame_scores, gap_thr, nms_type="gap"):
    if not frame_scores:
        return []
    frame_scores = sorted(frame_scores, key=lambda x: x[0])

    if nms_type == "gap":
        events, cluster = [], [frame_scores[0]]
        for i in range(1, len(frame_scores)):
            if frame_scores[i][0] - cluster[-1][0] <= gap_thr:
                cluster.append(frame_scores[i])
            else:
                events.append(max(cluster, key=lambda x: x[1]))
                cluster = [frame_scores[i]]
        events.append(max(cluster, key=lambda x: x[1]))

    elif nms_type == "fixed":
        events = []
        i = 0
        while i < len(frame_scores):
            window_start = frame_scores[i][0]
            window = []
            j = i
            while j < len(frame_scores) and frame_scores[j][0] < window_start + gap_thr:
                window.append(frame_scores[j])
                j += 1
            events.append(max(window, key=lambda x: x[1]))
            i = j

    return sorted(events, key=lambda x: -x[1])

def compute_ap(events, gt_frames, tol):
    if not events or not gt_frames:
        return 0.0
    n_gt = len(gt_frames)
    preds = sorted(events, key=lambda x: -x[1])
    matched_gt = set()
    tp_list, fp_list = [], []
    for frame, _ in preds:
        best_i, best_d = None, float("inf")
        for i, gf in enumerate(gt_frames):
            if i in matched_gt:
                continue
            d = abs(frame - gf)
            if d <= tol and d < best_d:
                best_d, best_i = d, i
        if best_i is not None:
            matched_gt.add(best_i)
            tp_list.append(1)
            fp_list.append(0)
        else:
            tp_list.append(0)
            fp_list.append(1)

    tp_cum = np.cumsum(tp_list).astype(float)
    fp_cum = np.cumsum(fp_list).astype(float)
    recalls    = tp_cum / n_gt
    precisions = tp_cum / (tp_cum + fp_cum)
    recalls    = np.concatenate([[0.0], recalls,    [recalls[-1]]])
    precisions = np.concatenate([[1.0], precisions, [0.0]])
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    idx = np.where(recalls[1:] != recalls[:-1])[0] + 1
    return float(np.sum((recalls[idx] - recalls[idx - 1]) * precisions[idx]))


def evaluate(sport_key, gt_path, tols, gap_thr, nms_type="gap", verbose=True):
    cfg      = CONFIGS[sport_key]
    pred_data = json.loads(Path(cfg["pred"]).read_text(encoding="utf-8"))
    fps       = pred_data["fps"]

    raw = [(r["frame"], float(r["score"])) for r in pred_data["predictions"]]
    events = temporal_nms(raw, gap_thr, nms_type)

    gt_all   = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    gt_entry = next((e for e in gt_all if e["video"] == cfg["video_key"]), None)
    if gt_entry is None:
        raise ValueError(f"Clé vidéo introuvable dans {gt_path}: {cfg['video_key']!r}")
    gt_frames = [e["frame"] for e in gt_entry["events"] if e["label"] == GT_LABEL]

    if verbose:
        print(f"=== {sport_key} ===")
        print(f"  Prédictions : {cfg['pred']}")
        print(f"  GT          : {gt_path}  ({cfg['video_key']})")
        print(f"  FPS         : {fps:.3f}")
        print(f"  GT events   : {len(gt_frames)}")
        print(f"  Pred raw    : {len(raw)}")
        print(f"  Pred NMS    : {len(events)}  (type={nms_type}, gap={gap_thr}f)")
        print()

    tol_frames = [int(t) for t in tols]
    tol_labels = [f"{t}f" for t in tol_frames]

    ap_values = []
    if verbose:
        print(f"  {'Tolérance':>10}  {'AP':>8}  {'TP':>5}  {'FP':>5}  {'FN':>5}  {'P':>7}  {'R':>7}  {'F1':>7}")
        print(f"  {'-'*10}  {'-'*8}  {'-'*5}  {'-'*5}  {'-'*5}  {'-'*7}  {'-'*7}  {'-'*7}")

    for label, tol in zip(tol_labels, tol_frames):
        ap = compute_ap(events, gt_frames, tol)
        ap_values.append(ap)

        matched_gt = set()
        tp = 0
        for frame, _ in sorted(events, key=lambda x: -x[1]):
            best_i, best_d = None, float("inf")
            for i, gf in enumerate(gt_frames):
                if i in matched_gt:
                    continue
                d = abs(frame - gf)
                if d <= tol and d < best_d:
                    best_d, best_i = d, i
            if best_i is not None:
                matched_gt.add(best_i)
                tp += 1
        fp = len(events) - tp
        fn = len(gt_frames) - tp
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        if verbose:
            print(f"  {label:>10}  {ap:>8.4f}  {tp:>5}  {fp:>5}  {fn:>5}  {p:>7.3f}  {r:>7.3f}  {f1:>7.3f}")

    map_score = float(np.mean(ap_values))
    if verbose:
        tol_str = "/".join(tol_labels)
        print(f"\n  mAP@{{{tol_str}}} = {map_score:.4f}")

        tol = tol_frames[-1]
        matched_gt_idx   = set()
        matched_pred_set = set()
        for frame, _ in sorted(events, key=lambda x: -x[1]):
            best_i, best_d = None, float("inf")
            for i, gf in enumerate(gt_frames):
                if i in matched_gt_idx:
                    continue
                d = abs(frame - gf)
                if d <= tol and d < best_d:
                    best_d, best_i = d, i
            if best_i is not None:
                matched_gt_idx.add(best_i)
                matched_pred_set.add(frame)

        missed  = [gt_frames[i] for i in range(len(gt_frames)) if i not in matched_gt_idx]
        fp_list = [f for f, _ in events if f not in matched_pred_set]

        if missed:
            print(f"\n  Manqués (FN à tol={tol_labels[-1]}) :")
            for gf in missed:
                print(f"    frame {gf:6d}  t={gf/fps:.1f}s")
        if fp_list:
            print(f"\n  Fausses alarmes (FP à tol={tol_labels[-1]}) :")
            for pf in fp_list:
                print(f"    frame {pf:6d}  t={pf/fps:.1f}s")

    return ap_values, map_score

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport",    default=ACTIVE,
                    help="ball_hockey | ice_skating | karate | phys_ed | all")
    ap.add_argument("--tols",     type=int, nargs="+", default=DEFAULT_TOLS)
    ap.add_argument("--gap",      type=int, default=GAP_THR_FRAMES,
                    help="Fenêtre NMS en frames")
    ap.add_argument("--nms_type", default="gap", choices=["gap", "fixed"])
    args = ap.parse_args()

    sports = list(CONFIGS.keys()) if args.sport == "all" else [args.sport]
    all_ap = {}
    for sport in sports:
        pred_file = Path(CONFIGS[sport]["pred"])
        if not pred_file.exists():
            print(f"[SKIP] {sport} : {pred_file} introuvable")
            continue
        ap_vals, map_score = evaluate(sport, GT_PATH, args.tols, args.gap, args.nms_type)
        all_ap[sport] = (ap_vals, map_score)
        print()

    if len(all_ap) > 1:
        tol_labels = [f"{t}f" for t in args.tols]
        print(f"\n{'='*55}")
        print("  RÉCAPITULATIF")
        print(f"{'='*55}")
        header = f"  {'Sport':15s}" + "".join(f"  {l:>8}" for l in tol_labels) + f"  {'mAP':>8}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for sport, (ap_vals, map_score) in all_ap.items():
            row = f"  {sport:15s}" + "".join(f"  {v:8.4f}" for v in ap_vals) + f"  {map_score:8.4f}"
            print(row)
