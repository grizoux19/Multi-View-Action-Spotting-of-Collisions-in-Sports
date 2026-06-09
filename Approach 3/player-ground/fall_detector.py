import argparse
import json
import torch
import cv2
import numpy as np
from pathlib import Path

CONFIGS = {
    "ball_hockey": {
        "pt":         "pose/1 Ball Hockey Video 2024-03-02, 10 13 42 AM_vitpose.pt",
        "vid":        "../video/1 Ball Hockey Video 2024-03-02, 10 13 42 AM.mov",
        "out":        "fall_detection_ball_hockey.mp4",
        "pred":       "predictions/ball_hockey_preds.json",
        "ref_fps":    29.996949444939233,
        "aux_pt":     "pose/1 Ball Hockey Video 2024-03-02, 10 14 36 AM_vitpose.pt",
        "aux_fps":    29.987395717782835,
        "aux_offset": 58.66,
    },
    "ice_skating": {
        "pt":         "pose/1 Ice Skating Jan 13 2024 Camera 2_vitpose.pt",
        "vid":        "../video/1 Ice Skating Jan 13 2024 Camera 2.mov",
        "out":        "fall_detection_ice_skating.mp4",
        "pred":       "predictions/ice_skating_preds.json",
        "ref_fps":    29.997941004356402,
        "aux_pt":     "pose/1 Ice Skating Jan 13 2024 Camera 1_vitpose.pt",
        "aux_fps":    29.962059743182344,
        "aux_offset": 68.482,
    },
    "karate": {
        "pt":         "pose/1 Karate 5 Camera2 Video 2024-02-08, 19 05 35_vitpose.pt",
        "vid":        "../video/1 Karate 5 Camera2 Video 2024-02-08, 19 05 35.mov",
        "out":        "fall_detection_karate.mp4",
        "pred":       "predictions/karate_preds.json",
        "ref_fps":    29.983853888631213,
        "aux_pt":     "pose/1 Karate 5 Camera1 Video 2024-02-08, 7 06 02 PM_vitpose.pt",
        "aux_fps":    29.983853452297677,
        "aux_offset": -14.748,
    },
    "phys_ed": {
        "pt":         "pose/1 Physical_Education_Gr5_30_May_2024_Camera_2A_converted_vitpose.pt",
        "vid":        "../video/1 Physical_Education_Gr5_30_May_2024_Camera_2A_converted.mp4",
        "out":        "fall_detection_phys_ed.mp4",
        "pred":       "predictions/phys_ed_preds.json",
        "ref_fps":    30.0,
    },
}

BODY_KP = [5, 6, 11, 12, 13, 14, 15, 16]  

BBOX_RATIO_THR  = 0.80  
SPAN_RATIO_THR  = 0.60   
TORSO_ANGLE_THR = 35.0   
MIN_BBOX_PX     = 25   

SKELETON = [
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
    (0,5),(0,6),
]

COCO_KP_NAMES = ['nose','l_eye','r_eye','l_ear','r_ear',
                 'l_sho','r_sho','l_elb','r_elb',
                 'l_wri','r_wri','l_hip','r_hip',
                 'l_kne','r_kne','l_ank','r_ank']


def fall_score(p: np.ndarray):
    cx, cy, w, h = p[0], p[1], p[2], p[3]
    kps = p[5:39].reshape(17, 2)

    feats = {}

    if w < MIN_BBOX_PX:
        return False, {}
    feats['bbox_ratio'] = h / (w + 1e-6)

    body = kps[BODY_KP]
    body_vert  = body[:, 1].max() - body[:, 1].min()
    body_horiz = body[:, 0].max() - body[:, 0].min()
    feats['span_ratio'] = body_vert / (body_horiz + 1e-6)

    sho_mid = (kps[5] + kps[6]) / 2.0
    hip_mid = (kps[11] + kps[12]) / 2.0
    delta = hip_mid - sho_mid
    angle = abs(np.degrees(np.arctan2(abs(delta[1]), abs(delta[0]) + 1e-6)))
    feats['torso_angle'] = angle

    votes = 0
    if feats['bbox_ratio']  < BBOX_RATIO_THR:  votes += 1
    if feats['span_ratio']  < SPAN_RATIO_THR:  votes += 1
    if feats['torso_angle'] < TORSO_ANGLE_THR: votes += 1

    return votes >= 2, feats

def draw_person(frame_img, p, is_fallen, feats):
    kps  = p[5:39].reshape(17, 2).astype(int)
    cx, cy, w, h = int(p[0]), int(p[1]), int(p[2]), int(p[3])
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = cx + w // 2, cy + h // 2

    color_box = (0, 0, 255) if is_fallen else (0, 200, 0)
    color_kp  = (0, 80, 255) if is_fallen else (0, 255, 100)

    cv2.rectangle(frame_img, (x1, y1), (x2, y2), color_box, 2)

    if is_fallen:
        label = f"FALL h/w={feats.get('bbox_ratio',0):.1f} span={feats.get('span_ratio',0):.1f} ang={feats.get('torso_angle',0):.0f}"
        cv2.putText(frame_img, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    for a, b in SKELETON:
        pt_a, pt_b = tuple(kps[a]), tuple(kps[b])
        if all(0 < v < 9999 for v in pt_a + pt_b):
            cv2.line(frame_img, pt_a, pt_b, color_kp, 1, cv2.LINE_AA)

    for kp in kps:
        cv2.circle(frame_img, tuple(kp), 3, color_kp, -1)

def run_view(pt_path):
    print(f"  Chargement poses : {pt_path}")
    data = torch.load(pt_path, map_location='cpu', weights_only=False)

    frame_scores = {}
    for frame_idx in sorted(data.keys()):
        t = data[frame_idx]
        if isinstance(t, torch.Tensor):
            if t.numel() == 0:
                continue
            persons = t.numpy()
        else:
            persons = np.array(t)

        if persons.ndim == 1:
            persons = persons[np.newaxis]

        best = None
        for pi in range(len(persons)):
            is_fallen, feats = fall_score(persons[pi])
            if feats and is_fallen:
                sc = 1.0 - feats['bbox_ratio']
                if best is None or sc > best:
                    best = sc

        if best is not None:
            frame_scores[frame_idx] = best

    print(f"  {len(data)} frames | {len(frame_scores)} avec chute détectée")
    return frame_scores

def run_sport(sport_key, write_video=False):
    cfg = CONFIGS[sport_key]
    ref_fps   = cfg["ref_fps"]
    pred_path = Path(cfg["pred"])
    pred_path.parent.mkdir(exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  {sport_key}")
    print(f"{'='*55}")

    ref_scores = run_view(cfg["pt"])
    print(f"  Frames avec chute (vue réf.) : {len(ref_scores)}")

    combined = dict(ref_scores)

    if "aux_pt" in cfg and Path(cfg["aux_pt"]).exists():
        aux_fps    = cfg["aux_fps"]
        aux_offset = cfg["aux_offset"]

        print(f"\n  --- Vue auxiliaire ---")
        aux_scores = run_view(cfg["aux_pt"])
        print(f"  Frames avec chute (vue aux.) : {len(aux_scores)}")

        for aux_fi, sc in aux_scores.items():
            ref_fi = round((aux_fi / aux_fps + aux_offset) * ref_fps)
            if ref_fi >= 0:
                if ref_fi not in combined or sc > combined[ref_fi]:
                    combined[ref_fi] = sc

    print(f"\n  Frames avec chute (raw, toutes vues) : {len(combined)}")

    pred_records = [
        {"frame": fi, "n_fallen": sc, "n_total": -1}
        for fi, sc in sorted(combined.items())
    ]
    payload = {"video": cfg["vid"], "fps": ref_fps, "predictions": pred_records}
    pred_path.write_text(json.dumps(payload, indent=2))
    print(f"  Prédictions sauvegardées → {pred_path}")

    if write_video:
        vid_path = Path(cfg["vid"])
        if not vid_path.exists():
            print(f"  [SKIP vidéo] introuvable : {vid_path}")
            return

        data = torch.load(cfg["pt"], map_location='cpu', weights_only=False)
        cap  = cv2.VideoCapture(str(vid_path))
        fps  = cap.get(cv2.CAP_PROP_FPS) or ref_fps
        W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out = cv2.VideoWriter(cfg["out"], cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

        frame_idx = 0
        while True:
            ret, img = cap.read()
            if not ret:
                break
            if frame_idx in data:
                t = data[frame_idx]
                persons = t.numpy() if isinstance(t, torch.Tensor) else np.array(t)
                if persons.ndim == 1:
                    persons = persons[np.newaxis]
                for pi in range(len(persons)):
                    is_fallen, feats = fall_score(persons[pi])
                    if feats:
                        draw_person(img, persons[pi], is_fallen, feats)
            cv2.putText(img, f"frame {frame_idx}", (10, H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            out.write(img)
            frame_idx += 1

        cap.release()
        out.release()
        print(f"  Vidéo → {cfg['out']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport",    default="phys_ed",
                    help="ball_hockey | ice_skating | karate | phys_ed | all")
    ap.add_argument("--no-video", action="store_true",
                    help="Ne pas générer la vidéo de debug (plus rapide)")
    args = ap.parse_args()

    sports = list(CONFIGS.keys()) if args.sport == "all" else [args.sport]
    for sport in sports:
        run_sport(sport, write_video=not args.no_video)


if __name__ == '__main__':
    main()
