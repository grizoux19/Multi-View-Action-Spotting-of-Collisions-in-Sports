import json
import numpy as np
from pathlib import Path

CONFIGS = {
    "ball_hockey": {
        "pred": "predictions/ball_hockey_preds.json",
        "video_key": "Ball Hockey/Ball Hockey Video 2024-03-02, 10 13 42 AM D",
    },
    "ice_skating": {
        "pred": "predictions/ice_skating_preds.json",
        "video_key": "Ice_Skating/Ice Skating Jan 13 2024 Camera 2 C",
    },
    "karate": {
        "pred": "predictions/karate_preds.json",
        "video_key": "Karate/Karate 5 Camera2 Video 2024-02-08, 19 05 35 F",
    },
    "phys_ed": {
        "pred": "predictions/phys_ed_preds.json",
        "video_key": "Physical_Education/Physical_Education_Gr5_30_May_2024_Camera_2A_converted E",
    },
}

ACTIVE = "phys_ed"  

GT_PATH        = "test.json"
GT_LABELS      = {"player-ground"}
DEFAULT_TOLS    = [10, 15, 30]   
GAP_THR_FRAMES  = 1            

def temporal_nms(frame_scores: list[tuple[int, float]], gap_thr: int) -> list[tuple[int, float]]:
    if not frame_scores:
        return []
    frame_scores = sorted(frame_scores, key=lambda x: x[0])
    events, cluster = [], [frame_scores[0]]
    for i in range(1, len(frame_scores)):
        if frame_scores[i][0] - cluster[-1][0] <= gap_thr:
            cluster.append(frame_scores[i])
        else:
            events.append(max(cluster, key=lambda x: x[1]))
            cluster = [frame_scores[i]]
    events.append(max(cluster, key=lambda x: x[1]))
    return events


def compute_ap(events: list[tuple[int, float]], gt_frames: list[int], tol: int) -> float:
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
    ap = float(np.sum((recalls[idx] - recalls[idx - 1]) * precisions[idx]))
    return ap

def evaluate(pred_path: str, gt_path: str, video_key: str, tols: list[float], gap_thr_frames: int, in_frames: bool):
    pred_data = json.loads(Path(pred_path).read_text(encoding='utf-8'))
    fps = pred_data["fps"]
    gap_thr = gap_thr_frames

    raw = [
        (r["frame"], float(r["n_fallen"]))
        for r in pred_data["predictions"]
        if r["n_fallen"] > 0
    ]
    events = temporal_nms(raw, gap_thr)

    gt_all   = json.loads(Path(gt_path).read_text(encoding='utf-8'))
    gt_entry = next((e for e in gt_all if e["video"] == video_key), None)
    if gt_entry is None:
        raise ValueError(f"Video key not found in {gt_path}: {video_key!r}")
    gt_frames = [e["frame"] for e in gt_entry["events"] if e["label"] in GT_LABELS]

    print(f"=== AP / mAP Evaluation ===")
    print(f"  Predictions : {pred_path}")
    print(f"  Ground truth: {gt_path}  ({video_key})")
    print(f"  FPS         : {fps:.3f}")
    print(f"  GT events   : {len(gt_frames)}")
    print(f"  Pred frames (raw)     : {len(raw)}")
    print(f"  Pred events (NMS)     : {len(events)}  (gap={gap_thr} frames)")
    print()

    if in_frames:
        tol_frames_list = [int(t) for t in tols]
        tol_labels      = [f"{int(t)}f" for t in tols]
    else:
        tol_frames_list = [int(t * fps) for t in tols]
        tol_labels      = [f"{t:.1f}s ({int(t*fps)}f)" for t in tols]

    ap_values = []
    print(f"  {'Tolerance':>18}  {'AP':>8}  {'TP':>5}  {'FP':>5}  {'FN':>5}  {'P':>7}  {'R':>7}  {'F1':>7}")
    print(f"  {'-'*18}  {'-'*8}  {'-'*5}  {'-'*5}  {'-'*5}  {'-'*7}  {'-'*7}  {'-'*7}")

    for label, tol in zip(tol_labels, tol_frames_list):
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
        f1 = 2*p*r / (p+r) if (p+r) > 0 else 0.0

        print(f"  {label:>18}  {ap:>8.4f}  {tp:>5}  {fp:>5}  {fn:>5}  {p:>7.3f}  {r:>7.3f}  {f1:>7.3f}")

    map_score = float(np.mean(ap_values))
    tol_str   = "/".join(tol_labels)
    print(f"\n  mAP@{{{tol_str}}} = {map_score:.4f}")

    tol = tol_frames_list[-1]
    matched_gt_idx = set()
    matched_pred_frames = set()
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
            matched_pred_frames.add(frame)

    missed = [gt_frames[i] for i in range(len(gt_frames)) if i not in matched_gt_idx]
    fp_list = [f for f, _ in events if f not in matched_pred_frames]

    if missed:
        print(f"\n  Missed GT (FN at tol={tol_labels[-1]}):")
        for gf in missed:
            print(f"    frame {gf:6d}  t={gf/fps:.1f}s")
    if fp_list:
        print(f"\n  False alarms (FP at tol={tol_labels[-1]}):")
        for pf in fp_list:
            print(f"    frame {pf:6d}  t={pf/fps:.1f}s")


if __name__ == "__main__":
    cfg = CONFIGS[ACTIVE]
    evaluate(
        pred_path=cfg["pred"],
        gt_path=GT_PATH,
        video_key=cfg["video_key"],
        tols=DEFAULT_TOLS,
        gap_thr_frames=GAP_THR_FRAMES,
        in_frames=True,
    )
