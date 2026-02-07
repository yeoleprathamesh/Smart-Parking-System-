import cv2
import numpy as np
import time
import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Tuple, Dict, List

# -----------------------------
# CONFIG (EDIT THESE)
# -----------------------------
VIDEO_PATH = r"sample.mp4"        # <-- your video file path here
STATIONARY_SECONDS = 30           # test: 20-40, real: 60-180

# Tracking stability (simple)
MOVE_EPS_PX = 12                  # movement smaller than this => considered stationary
MATCH_DIST_PX = 90                # bigger => fewer new IDs
MAX_MISSED_SECONDS = 6.0          # keep IDs alive during occlusion
ALERT_COOLDOWN_S = 20             # don't spam alerts for same object

# Blob filtering
MIN_AREA = 900
MAX_AREA = 120000

# Merge settings (main fix for "multiple IDs for same car")
MERGE_GAP_PX = 55                 # increase if still splitting, 35-80 typical
IOU_MERGE_THRESH = 0.05           # low => aggressive merging

# CSV logging
CSV_FILE = "traffic_obstacle_log.csv"
LOG_EVERY_N_FRAMES = 5            # logs every N frames to keep CSV smaller


# -----------------------------
# Tracking data structure
# -----------------------------
@dataclass
class Track:
    track_id: int
    centroid: Tuple[int, int]
    last_seen: float
    stationary_since: float
    last_moved: float
    alerted_at: float = 0.0


# -----------------------------
# Geometry helpers
# -----------------------------
def mask_from_poly(frame_shape, poly):
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)
    return mask

def point_in_poly(pt, poly):
    return cv2.pointPolygonTest(np.array(poly, dtype=np.int32), pt, False) >= 0

def centroid_from_bbox(b):
    x, y, w, h = b
    return (x + w // 2, y + h // 2)

def bbox_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

def close_enough(a, b, gap=MERGE_GAP_PX) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    return not (ax2 + gap < bx or bx2 + gap < ax or ay2 + gap < by or by2 + gap < ay)

def merge_two(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = min(ax, bx)
    y1 = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return (x1, y1, x2 - x1, y2 - y1)

def merge_bboxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    boxes = boxes[:]
    if len(boxes) <= 1:
        return boxes

    merged_any = True
    while merged_any and len(boxes) > 1:
        merged_any = False
        used = [False] * len(boxes)
        new_boxes: List[Tuple[int, int, int, int]] = []

        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            used[i] = True

            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                other = boxes[j]
                if bbox_iou(cur, other) > IOU_MERGE_THRESH or close_enough(cur, other):
                    cur = merge_two(cur, other)
                    used[j] = True
                    merged_any = True

            new_boxes.append(cur)

        boxes = new_boxes

    return boxes


# -----------------------------
# Main
# -----------------------------
def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fgbg = cv2.createBackgroundSubtractorMOG2(
        history=400, varThreshold=36, detectShadows=True
    )

    tracks: Dict[int, Track] = {}
    next_id = 1

    roi_mask = None
    NO_ENCROACH_ROI = None
    last_time = time.time()
    frame_count = 0

    # -----------------------------
    # CSV setup
    # -----------------------------
    file_exists = os.path.isfile(CSV_FILE)
    csv_fp = open(CSV_FILE, mode="a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fp)

    if not file_exists:
        csv_writer.writerow([
            "timestamp",
            "track_id",
            "x",
            "y",
            "stationary_seconds",
            "status"
        ])

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Video ended.")
                break

            frame_count += 1
            now = time.time()
            dt = max(0.001, now - last_time)
            last_time = now

            # Auto-wide ROI using frame size
            if NO_ENCROACH_ROI is None:
                h, w = frame.shape[:2]
                NO_ENCROACH_ROI = [
                    (int(0.03 * w), int(0.50 * h)),
                    (int(0.97 * w), int(0.50 * h)),
                    (int(0.97 * w), int(0.98 * h)),
                    (int(0.03 * w), int(0.98 * h))
                ]
                roi_mask = mask_from_poly(frame.shape, NO_ENCROACH_ROI)
                print("✅ Using wide ROI:", NO_ENCROACH_ROI)

            # Foreground extraction
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fg = fgbg.apply(gray)

            # Cleanup + shadow suppression
            fg = cv2.medianBlur(fg, 5)
            fg[fg == 127] = 0  # remove MOG2 shadows (helps rainy videos)

            fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            fg = cv2.dilate(fg, np.ones((5, 5), np.uint8), iterations=1)

            # Apply ROI mask
            fg_roi = cv2.bitwise_and(fg, fg, mask=roi_mask)

            contours, _ = cv2.findContours(fg_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Build bounding boxes
            bboxes: List[Tuple[int, int, int, int]] = []
            for c in contours:
                area = cv2.contourArea(c)
                if area < MIN_AREA or area > MAX_AREA:
                    continue

                x, y, w, h = cv2.boundingRect(c)
                ctr = (x + w // 2, y + h // 2)

                if not point_in_poly(ctr, NO_ENCROACH_ROI):
                    continue

                bboxes.append((x, y, w, h))

            # ✅ Merge boxes so 1 car becomes 1 detection
            bboxes = merge_bboxes(bboxes)

            # Centroid detections
            detections = [centroid_from_bbox(b) for b in bboxes]

            # Match detections to tracks
            used_tracks = set()
            for ctr in detections:
                best_id = None
                best_d = 1e18

                for tid, tr in tracks.items():
                    d = (ctr[0] - tr.centroid[0]) ** 2 + (ctr[1] - tr.centroid[1]) ** 2
                    if d < best_d:
                        best_d = d
                        best_id = tid

                if best_id is not None and best_d < (MATCH_DIST_PX ** 2) and best_id not in used_tracks:
                    tr = tracks[best_id]
                    used_tracks.add(best_id)

                    moved = (abs(ctr[0] - tr.centroid[0]) + abs(ctr[1] - tr.centroid[1])) > MOVE_EPS_PX
                    tr.centroid = ctr
                    tr.last_seen = now

                    if moved:
                        tr.last_moved = now
                        tr.stationary_since = now
                else:
                    tracks[next_id] = Track(
                        track_id=next_id,
                        centroid=ctr,
                        last_seen=now,
                        stationary_since=now,
                        last_moved=now
                    )
                    used_tracks.add(next_id)
                    next_id += 1

            # Remove stale tracks
            stale_ids = [tid for tid, tr in tracks.items() if now - tr.last_seen > MAX_MISSED_SECONDS]
            for tid in stale_ids:
                del tracks[tid]

            # Draw ROI
            cv2.polylines(frame, [np.array(NO_ENCROACH_ROI, dtype=np.int32)], True, (0, 255, 255), 2)
            cv2.putText(frame, "NO-ENCROACHMENT ZONE", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            # Draw merged boxes
            for (x, y, w, h) in bboxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

            # Draw tracks + alerts + CSV logging
            for tid, tr in tracks.items():
                stationary_time = now - tr.stationary_since

                if stationary_time >= STATIONARY_SECONDS:
                    status = "OBSTACLE"
                elif stationary_time > 2:
                    status = "STATIONARY"
                else:
                    status = "MOVING"

                # Visual overlay
                cv2.circle(frame, tr.centroid, 6, (0, 255, 0), -1)
                cv2.putText(frame, f"ID:{tid} st:{int(stationary_time)}s",
                            (tr.centroid[0] + 10, tr.centroid[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Alert
                if status == "OBSTACLE":
                    if now - tr.alerted_at >= ALERT_COOLDOWN_S:
                        print(f"[ALERT] Possible stall/encroachment: Track {tid} stationary {int(stationary_time)}s")
                        tr.alerted_at = now
                    cv2.circle(frame, tr.centroid, 12, (0, 0, 255), 2)

                # CSV log every N frames (keeps file smaller)
                if frame_count % LOG_EVERY_N_FRAMES == 0:
                    csv_writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        tid,
                        tr.centroid[0],
                        tr.centroid[1],
                        int(stationary_time),
                        status
                    ])

            cv2.imshow("Stall/Obstacle Detector (Video)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        csv_fp.close()
        print(f"✅ Saved CSV log to: {CSV_FILE}")

if __name__ == "__main__":
    main()
import pandas as pd

df = pd.read_csv("traffic_obstacle_log.csv")
df.to_excel("traffic_obstacle_log.xlsx", index=False)

print("✅ Excel file saved as traffic_obstacle_log.xlsx")
