# Multi-View Action Spotting of Collisions in Sports

Code of my master's thesis (Civil Engineering in Computer Science, Intelligent Systems, University of Liège, 2026) and of the associated paper accepted at **ACCV 2026**.

**Clément Vermeylen**, Renaud Vandeghen, Leonardo R. Brandão, Robert J. Klaassen, Patricia E. Longmuir, Marc Van Droogenbroeck, Anthony Cioppa
University of Liège (Montefiore Institute), SickKids (University of Toronto), CHEO Research Institute and University of Ottawa

📄 [Paper link coming soon]

## Overview

Detecting physical contact in sports videos matters for player safety and injury prevention, yet it remains largely unexplored. Action spotting, on the other hand, is well studied in single-view settings, but rarely with synchronised multi-camera input. This work tackles both gaps at once.

1. **MVCollision**, a new dataset for two-view collision spotting in sports
2. **Three baselines** of very different designs, benchmarked on this dataset

## The MVCollision dataset

| Sport | Videos | Main view | Aux. view | Multi-view coverage | Player-player | Player-ground | Player-equipment | Total events |
|---|---|---|---|---|---|---|---|---|
| Ice skating | 10 | 3h03 | 1h59 | 65.0% | 27 | 941 | 0 | 968 |
| Ball hockey | 11 | 5h20 | 3h05 | 57.8% | 36 | 287 | 248 | 571 |
| Karate | 12 | 3h14 | 3h13 | 99.5% | 675 | 177 | 193 | 1,045 |
| Physical education | 14 | 3h01 | 1h42 | 56.4% | 26 | 195 | 375 | 596 |
| **Total** | **47** | **14h38** | **10h02** | **68.5%** | **764** | **1,600** | **816** | **3,180** |

The videos were recorded in a school in Ontario, Canada, with two static cameras per session (a main view and a partial auxiliary view), synchronised in post-processing at frame level. The 47 video files correspond to 23 sessions. Each collision is annotated with a single timestamp, the first frame where the contact becomes visible, and assigned to one of three classes.

- **Player-player**, physical contact between two or more players
- **Player-ground**, a player falling or making contact with the ground or a wall
- **Player-equipment**, contact between a player and a ball, stick, frisbee or other equipment

## Approaches

### Approach 1. Multi-view T-DEED (`Approach 1/`)

Adaptation of [T-DEED](https://github.com/arturxe2/T-DEED), a state-of-the-art model for precise event spotting, to two-view input. Each view is processed independently by the full T-DEED model (RegNetY backbone and SGP-Mixer temporal encoder-decoder), and the two feature sequences are merged just before the prediction head with one of three late-fusion mechanisms (mean, concatenation followed by a fully connected layer, bidirectional cross-attention with gating). Variants also test merging the three classes into one and initialising from T-DEED trained on SoccerNet Ball Action Spotting.

### Approach 2. Hybrid T-DEED with pose and depth (`Approach 2/T-DEED-Hybride-GCN/`)

Raw frames are replaced by structured, appearance-invariant representations.

- 17 COCO keypoints per player estimated with **ViTPose**, and a metric depth map estimated with **Depth Anything 3**
- Each player encoded with the spatial graph of **ST-GCN**, optionally enriched with their mean depth
- Player interactions modelled by a **graph convolutional network**, where players closer than a 3D distance threshold are connected
- Max-pooling into a scene-level vector, which replaces the visual backbone in the T-DEED encoder-decoder
- The two views processed independently, then fused by concatenation and a fully connected layer

### Approach 3. Training-free rule-based detection (`Approach 3/`)

Deterministic geometric rules applied to the same pose and depth representations, with no learned model.

- **Player-ground** (`player-ground/`). A fall is detected when at least two of three posture criteria are met (bounding box aspect ratio, skeleton span ratio, torso angle).
- **Player-player** (`player-player/`). Each body is modelled as 12 3D capsules built from the keypoints lifted with depth. A contact is detected when capsules of two players are closer than the sum of their radii plus a tolerance margin.
- Detections from both views are merged, then filtered with non-maximum suppression.

Approaches 2 and 3 do not address the player-equipment class, since equipment would require dedicated detectors.

## Results

Per-class AP@30 and Avg-mAP (mean AP over temporal tolerances of 10, 15 and 30 frames) on the test set.

| Configuration | Player-equipment | Player-ground | Player-player | Avg-mAP |
|---|---|---|---|---|
| A1, baseline T-DEED (single view) | 2.05 | 4.42 | 3.52 | 2.89 |
| A1, multi-view mean fusion | 1.84 | 4.41 | 3.60 | 2.64 |
| A1, multi-view concat + FC | 0.05 | 4.22 | 1.31 | 1.46 |
| A1, multi-view cross-attention | 2.02 | 5.97 | 0.04 | 2.25 |
| A1, class fusion (single merged class) | 3.47 (merged class) | | | 2.97 |
| A1, SoccerNet BAS initialisation | 3.47 | 0.76 | 1.34 | 3.17 |
| A2, pose only | / | 2.67 | 1.57 | 1.68 |
| A2, pose + multi-view | / | 3.29 | 2.08 | **3.50** |
| A2, pose + multi-view + depth + GCN | / | 2.04 | 3.72 | 3.42 |
| A3, rule-based | / | **6.39** | 1.21 | 2.73 |

### Key findings

- **The task is hard and remains open.** No baseline exceeds 3.50 Avg-mAP, although T-DEED reaches 73.23 mAP on FineDiving, which has a comparable number of events.
- **Generalisation is the bottleneck, not model capacity.** Trained and evaluated on the same videos, approaches 1 and 2 reach almost 80 Avg-mAP. The failure comes from the high visual diversity across sports and recording environments.
- **A second view helps once it is structured.** Adding the auxiliary view roughly doubles the pose-based pipeline (1.68 to 3.50 Avg-mAP), while it brings no gain on raw frames.
- **Simple geometry works for falls.** The training-free method gives the best player-ground score (6.39 AP@30), but occlusions and depth scale errors produce many false positives on player-player contacts.

## Repository structure

```
Approach 1/                      Multi-view T-DEED and its experimental variants
Approach 2/T-DEED-Hybride-GCN/   Hybrid T-DEED with ST-GCN, depth and interaction GCN
Approach 3/
  player-player/                 Contact detection with 3D capsules
  player-ground/                 Fall detection from posture
```

## Usage

Approaches 1 and 2 follow the original T-DEED workflow.

```bash
pip install -r requirements.txt
python3 train_tdeed.py --model Ontario_small
```

Approach 3 runs the full pipeline for every sport, then evaluates the predictions.

```bash
python run_all.py
python evaluate.py
```

Paths to videos, poses and depth maps are set in the configuration files and scripts. They point to the university cluster and must be adapted to your environment.

## Acknowledgements

Approaches 1 and 2 build on the official [T-DEED implementation](https://github.com/arturxe2/T-DEED) by Artur Xarles et al. (CVsports @ CVPR 2024), itself based on E2E-Spot. Their licences are kept in the corresponding folders.
