import argparse
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

DEPTH_ROOT = "/globalsc/ulg/INTELSIG/cvermey/da3_results"
POSE_ROOT  = "/globalsc/ulg/INTELSIG/cvermey/pose"

CONFIGS = {
    "ball_hockey": {
        "pose_pt":       f"{POSE_ROOT}/1 Ball Hockey Video 2024-03-02, 10 13 42 AM_vitpose.pt",
        "depth_tar":     f"{DEPTH_ROOT}/Ball Hockey_Ball Hockey Video 2024-03-02, 10 13 42 AM D_da3_results.tar.gz",
        "video_key":     "Ball Hockey/Ball Hockey Video 2024-03-02, 10 13 42 AM D",
        "fps":           29.996949444939233,
        "video_w":       1920,
        "video_h":       1080,
        "rotation":      0,
        "pred":          "predictions/ball_hockey_preds.json",
        "aux_pose_pt":   f"{POSE_ROOT}/1 Ball Hockey Video 2024-03-02, 10 14 36 AM_vitpose.pt",
        "aux_depth_tar": f"{DEPTH_ROOT}/Ball Hockey_Ball Hockey Video 2024-03-02, 10 14 36 AM D_da3_results.tar.gz",
        "aux_fps":       29.987395717782835,
        "aux_offset":    58.66,
        "aux_rotation":  270,
    },
    "ice_skating": {
        "pose_pt":       f"{POSE_ROOT}/1 Ice Skating Jan 13 2024 Camera 2_vitpose.pt",
        "depth_tar":     f"{DEPTH_ROOT}/Ice_Skating_Ice Skating Jan 13 2024 Camera 2 C_da3_results.tar.gz",
        "video_key":     "Ice_Skating/Ice Skating Jan 13 2024 Camera 2 C",
        "fps":           29.997941004356402,
        "video_w":       1920,
        "video_h":       1080,
        "rotation":      0,
        "pred":          "predictions/ice_skating_preds.json",
        "aux_pose_pt":   f"{POSE_ROOT}/1 Ice Skating Jan 13 2024 Camera 1_vitpose.pt",
        "aux_depth_tar": f"{DEPTH_ROOT}/Ice_Skating_Ice Skating Jan 13 2024 Camera 1 C_da3_results.tar.gz",
        "aux_fps":       29.962059743182344,
        "aux_offset":    68.482,
        "aux_rotation":  0,
    },
    "karate": {
        "pose_pt":       f"{POSE_ROOT}/1 Karate 5 Camera2 Video 2024-02-08, 19 05 35_vitpose.pt",
        "depth_tar":     f"{DEPTH_ROOT}/Karate_Karate 5 Camera2 Video 2024-02-08, 19 05 35 F_da3_results.tar.gz",
        "video_key":     "Karate/Karate 5 Camera2 Video 2024-02-08, 19 05 35 F",
        "fps":           29.983853888631213,
        "video_w":       1920,
        "video_h":       1080,
        "rotation":      270,
        "pred":          "predictions/karate_preds.json",
        "aux_pose_pt":   f"{POSE_ROOT}/1 Karate 5 Camera1 Video 2024-02-08, 7 06 02 PM_vitpose.pt",
        "aux_depth_tar": f"{DEPTH_ROOT}/Karate_Karate 5 Camera1 Video 2024-02-08, 7 06 02 PM F_da3_results.tar.gz",
        "aux_fps":       29.983853452297677,
        "aux_offset":    -14.748,
        "aux_rotation":  270,
    },
    "phys_ed": {
        "pose_pt":   f"{POSE_ROOT}/1 Physical_Education_Gr5_30_May_2024_Camera_2A_converted_vitpose.pt",
        "depth_tar": f"{DEPTH_ROOT}/Physical_Education_Physical_Education_Gr5_30_May_2024_Camera_2A_converted E_da3_results.tar.gz",
        "video_key": "Physical_Education/Physical_Education_Gr5_30_May_2024_Camera_2A_converted E",
        "fps":       30.0,
        "video_w":   1920,
        "video_h":   1080,
        "rotation":  0,
        "pred":      "predictions/phys_ed_preds.json",
    },
}

CAPSULES = [
    (5,  7,  0.09),
    (7,  9,  0.07),
    (6,  8,  0.09),
    (8,  10, 0.07),
    (5,  6,  0.13),
    (5,  11, 0.13),
    (6,  12, 0.13),
    (11, 12, 0.13),
    (11, 13, 0.11),
    (13, 15, 0.09),
    (12, 14, 0.11),
    (14, 16, 0.09),
]
KP_NAMES = [
    "nose","l_eye","r_eye","l_ear","r_ear",
    "l_shoulder","r_shoulder","l_elbow","r_elbow","l_wrist","r_wrist",
    "l_hip","r_hip","l_knee","r_knee","l_ankle","r_ankle",
]

def load_poses(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    poses = {}

    if isinstance(data, list):
        for fi, t in enumerate(data):
            if not hasattr(t, "numel") or t.numel() == 0:
                poses[fi] = []
                continue
            arr = t.numpy() if isinstance(t, torch.Tensor) else np.array(t)
            if arr.ndim == 1:
                arr = arr[np.newaxis]
            persons = []
            for row in arr:
                kp_flat = row[5:]
                persons.append(np.stack([kp_flat[0::2], kp_flat[1::2]], axis=1).astype(np.float32))
            poses[fi] = persons

    elif isinstance(data, dict):
        for k, t in data.items():
            fi = int(k)
            if not hasattr(t, "numel") or t.numel() == 0:
                poses[fi] = []
                continue
            arr = t.numpy() if isinstance(t, torch.Tensor) else np.array(t)
            if arr.ndim == 1:
                arr = arr[np.newaxis]
            persons = []
            for row in arr:
                kp_flat = row[5:]
                persons.append(np.stack([kp_flat[0::2], kp_flat[1::2]], axis=1).astype(np.float32))
            poses[fi] = persons

    n_with_persons = sum(1 for v in poses.values() if len(v) >= 2)
    print(f"[poses] {len(poses)} frames | {n_with_persons} avec ≥2 personnes")
    return poses


def transform_kpts_for_depth(kpts_2d, cfg):
    rot = cfg.get("rotation", 0)
    video_w, video_h = cfg["video_w"], cfg["video_h"]

    if rot == 0:
        return kpts_2d.copy(), None, None 

    elif rot == 90: 
        kpts_rot = np.zeros_like(kpts_2d)
        kpts_rot[:, 0] = kpts_2d[:, 1]                  
        kpts_rot[:, 1] = (video_w - 1) - kpts_2d[:, 0]  
        return kpts_rot, video_h, video_w

    elif rot == 270: 
        kpts_rot = np.zeros_like(kpts_2d)
        kpts_rot[:, 0] = (video_h - 1) - kpts_2d[:, 1]
        kpts_rot[:, 1] = kpts_2d[:, 0]
        return kpts_rot, video_h, video_w

    return kpts_2d.copy(), None, None


def lift_keypoints(kpts_2d, depth, conf, K,
                   video_w, video_h,
                   depth_patch=2, conf_thresh=0.3):

    H_d, W_d = depth.shape
    scale_x = video_w / W_d
    scale_y = video_h / H_d
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    p = depth_patch

    pts = np.zeros((17, 4), dtype=np.float32)

    for i, (u_v, v_v) in enumerate(kpts_2d):
        u_d = u_v / scale_x
        v_d = v_v / scale_y
        u_i = int(np.clip(round(u_d), p, W_d - p - 1))
        v_i = int(np.clip(round(v_d), p, H_d - p - 1))

        patch_d = depth[v_i - p:v_i + p + 1, u_i - p:u_i + p + 1]
        patch_c = conf [v_i - p:v_i + p + 1, u_i - p:u_i + p + 1]
        mask = (patch_d > 0) & (patch_c >= conf_thresh)
        if mask.sum() < 4:
            continue
        z = float(np.median(patch_d[mask]))
        if z <= 0:
            continue
        X = (u_d - cx) * z / fx
        Y = (v_d - cy) * z / fy
        pts[i] = [X, Y, z, 1.0]

    return pts


def seg_seg_dist(p1, p2, q1, q2):
    d1, d2, r = p2 - p1, q2 - q1, p1 - q1
    a = np.dot(d1, d1)
    e = np.dot(d2, d2)
    f = np.dot(d2, r)
    if a < 1e-10 and e < 1e-10:
        return float(np.linalg.norm(r))
    if a < 1e-10:
        s, t = 0.0, float(np.clip(f / e, 0, 1))
    else:
        c = np.dot(d1, r)
        if e < 1e-10:
            s, t = float(np.clip(-c / a, 0, 1)), 0.0
        else:
            b = np.dot(d1, d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0, 1)) if denom > 1e-10 else 0.0
            t = (b * s + f) / e
            if t < 0:
                s, t = float(np.clip(-c / a, 0, 1)), 0.0
            elif t > 1:
                s, t = float(np.clip((b - c) / a, 0, 1)), 1.0
    return float(np.linalg.norm((p1 + s * d1) - (q1 + t * d2)))

def detect_pair_collision(pts_a, pts_b, margin=0.05):
    contacts = []
    for (i, j, r_a) in CAPSULES:
        if pts_a[i, 3] < 0.5 or pts_a[j, 3] < 0.5:
            continue
        p1, p2 = pts_a[i, :3], pts_a[j, :3]
        for (k, l, r_b) in CAPSULES:
            if pts_b[k, 3] < 0.5 or pts_b[l, 3] < 0.5:
                continue
            q1, q2 = pts_b[k, :3], pts_b[l, :3]
            dist = seg_seg_dist(p1, p2, q1, q2)
            if dist < r_a + r_b + margin:
                contacts.append({
                    "limb_a": f"{KP_NAMES[i]}-{KP_NAMES[j]}",
                    "limb_b": f"{KP_NAMES[k]}-{KP_NAMES[l]}",
                    "dist_m": round(dist, 4),
                    "threshold": round(r_a + r_b + margin, 4),
                })
    return contacts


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

    else:
        raise ValueError(f"nms_type inconnu : {nms_type!r}  (gap | fixed)")

    return sorted(events, key=lambda x: -x[1])

def run_view(pose_pt, depth_tar, video_w, video_h, rotation, args):
    view_cfg = {"rotation": rotation, "video_w": video_w, "video_h": video_h}

    print(f"Chargement des poses : {pose_pt}")
    poses = load_poses(pose_pt)

    frame_scores = []
    frame_details = {}

    print(f"Streaming depth : {depth_tar}")
    n_frames_processed = 0

    with tarfile.open(depth_tar, "r|gz") as tf:
        pbar = tqdm(tf, desc="Frames", unit="frame", dynamic_ncols=True)
        for member in pbar:
            if not member.name.endswith(".npz"):
                continue
            basename = os.path.basename(member.name)
            if not basename.startswith("frame_"):
                continue
            fi = int(basename[6:-4]) 

            persons_2d = poses.get(fi, [])
            if len(persons_2d) < 2:
                continue

            f = tf.extractfile(member)
            if f is None:
                continue
            npz = np.load(io.BytesIO(f.read()))
            depth = npz["depth"].astype(np.float32)
            conf  = npz["conf"].astype(np.float32)
            K     = npz["intrinsics"].astype(np.float32)

            players_3d = []
            for kpts_2d in persons_2d:
                kpts_t, eff_w, eff_h = transform_kpts_for_depth(kpts_2d, view_cfg)
                vw = eff_w if eff_w is not None else video_w
                vh = eff_h if eff_h is not None else video_h
                pts = lift_keypoints(
                    kpts_t, depth, conf, K, vw, vh,
                    conf_thresh=args.conf_depth,
                )
                players_3d.append(pts)

            pairs_info = []
            total_contacts = 0
            for a in range(len(players_3d)):
                for b in range(a + 1, len(players_3d)):
                    contacts = detect_pair_collision(
                        players_3d[a], players_3d[b], margin=args.margin
                    )
                    if contacts:
                        closest = min(contacts, key=lambda c: c["dist_m"])
                        n = len(contacts)
                        total_contacts += n
                        pairs_info.append({
                            "players": [a, b],
                            "n_contacts": n,
                            "closest": closest,
                        })

            if total_contacts > 0:
                all_closest = [p["closest"]["dist_m"] for p in pairs_info]
                min_dist = min(all_closest)
                max_thresh = 0.30
                proximity = max(0.0, 1.0 - min_dist / max_thresh)
                score = float(total_contacts) * (1.0 + proximity)

                frame_scores.append((fi, score))
                frame_details[fi] = {"pairs": pairs_info, "score": score}

            n_frames_processed += 1
            if n_frames_processed % 5000 == 0:
                pbar.set_postfix({"avec_coll": len(frame_scores)})

    return frame_scores, frame_details

def run_sport(sport_key, args):
    cfg = CONFIGS[sport_key]
    pred_path = Path(cfg["pred"])
    pred_path.parent.mkdir(exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  {sport_key}  →  {cfg['video_key']}")
    print(f"{'='*55}")

    frame_scores, frame_details = run_view(
        cfg["pose_pt"], cfg["depth_tar"],
        cfg["video_w"], cfg["video_h"], cfg.get("rotation", 0), args,
    )
    print(f"\n  Frames avec collision (vue réf.) : {len(frame_scores)}")

    combined = {
        fi: (sc, frame_details[fi]["pairs"])
        for fi, sc in frame_scores
    }

    if "aux_pose_pt" in cfg:
        ref_fps = cfg["fps"]
        aux_fps = cfg["aux_fps"]
        aux_offset = cfg["aux_offset"]

        print(f"\n  --- Vue auxiliaire ---")
        aux_scores, aux_frame_details = run_view(
            cfg["aux_pose_pt"], cfg["aux_depth_tar"],
            cfg["video_w"], cfg["video_h"], cfg.get("aux_rotation", 0), args,
        )
        print(f"  Frames avec collision (vue aux.) : {len(aux_scores)}")

        for aux_fi, sc in aux_scores:
            ref_fi = round((aux_fi / aux_fps + aux_offset) * ref_fps)
            if ref_fi >= 0:
                pairs = aux_frame_details[aux_fi]["pairs"]
                if ref_fi not in combined or sc > combined[ref_fi][0]:
                    combined[ref_fi] = (sc, pairs)

    frame_scores = sorted(combined.items(), key=lambda x: x[0])
    print(f"\n  Frames avec collision (raw, toutes vues) : {len(frame_scores)}")

    pred_records = [
        {"frame": int(fi), "score": float(sc), "pairs": pairs}
        for fi, (sc, pairs) in frame_scores
    ]
    payload = {
        "video": cfg["video_key"],
        "fps":   cfg["fps"],
        "predictions": pred_records,
    }
    pred_path.write_text(json.dumps(payload, indent=2))
    print(f"  Prédictions sauvegardées → {pred_path}")
    return len(frame_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sport",      default="karate",
                        help="ball_hockey | ice_skating | karate | phys_ed | all")
    parser.add_argument("--margin",     type=float, default=0.05,
                        help="Tolérance contact en mètres")
    parser.add_argument("--conf_depth", type=float, default=0.3,
                        help="Seuil confiance depth")
    args = parser.parse_args()

    if args.sport == "all":
        sports = list(CONFIGS.keys())
    else:
        sports = [args.sport]

    for sport in sports:
        run_sport(sport, args)


if __name__ == "__main__":
    main()
