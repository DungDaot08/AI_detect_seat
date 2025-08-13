import sys
sys.path.insert(0, './YOLOX')
import cv2
import numpy as np
import time
import requests
import torch
from YOLOX.yolox.data.data_augment import preproc
from YOLOX.yolox.data.datasets import COCO_CLASSES
from YOLOX.yolox.exp.build import get_exp_by_name
from YOLOX.yolox.utils import postprocess
import mediapipe as mp

# ========= CONFIG =========
VIDEO_PATH = "D:/Detect-seat/images/fps2.mp4"
SAVE_PATH = "output_seat_state_only.mp4"
THRESHOLD_CONF = 0.5
API_URL = "http://localhost:8000/seats/{seat_id}"

# ========= INIT YOLOX =========
class YOLOXDetector:
    def __init__(self, model="yolox-m", ckpt="yolox_m.pth"):
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.exp = get_exp_by_name(model)
        self.test_size = self.exp.test_size
        self.model = self.exp.get_model()
        self.model.to(self.device)
        self.model.eval()
        ckpt_data = torch.load(ckpt, map_location=self.device)
        self.model.load_state_dict(ckpt_data["model"])

    def detect_persons(self, frame, conf=0.5):
        img, ratio = preproc(frame, self.test_size, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        img_tensor = torch.from_numpy(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            outputs = postprocess(outputs, self.exp.num_classes, conf, self.exp.nmsthre)

        results = []
        if outputs[0] is not None:
            output = outputs[0].cpu().numpy()
            boxes = output[:, 0:4] / ratio
            scores = output[:, 4] * output[:, 5]
            cls_ids = output[:, 6]
            for box, score, cls_id in zip(boxes, scores, cls_ids):
                if int(cls_id) == 0 and score >= conf:  # person class
                    x1, y1, x2, y2 = box.astype(int)
                    results.append((x1, y1, x2, y2, float(score)))
        return results

detector = YOLOXDetector()

# ========= INIT MEDIAPIPE =========
mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(static_image_mode=True, model_complexity=1,
                              enable_segmentation=False, min_detection_confidence=THRESHOLD_CONF)

# ========= SEATS =========
seats = [
    {"id": 1, "counter_id": 1, "rect": (300, 270, 80, 80), "occupied": False, "type": "officer",
     "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 2, "counter_id": 1, "rect": (420, 270, 80, 80), "occupied": False, "type": "client",
     "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 3, "counter_id": 2, "rect": (300, 155, 80, 80), "occupied": False, "type": "officer",
     "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 4, "counter_id": 2, "rect": (420, 155, 80, 80), "occupied": False, "type": "client",
     "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
]

# ========= UTILS =========
def run_mediapipe(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(image_rgb)
    if results.pose_landmarks:
        keypoints = [(lm.x, lm.y, lm.visibility) for lm in results.pose_landmarks.landmark]
        return np.array(keypoints)
    return None

def angle_between_points(a, b, c):
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def is_standing(keypoints):
    idx = mp_pose.PoseLandmark
    points_idx = {
        "shoulder": idx.LEFT_SHOULDER.value,
        "hip": idx.LEFT_HIP.value,
        "knee": idx.LEFT_KNEE.value,
        "ankle": idx.LEFT_ANKLE.value
    }
    valid_points = {}
    for name, i in points_idx.items():
        x, y, conf = keypoints[i]
        if conf > THRESHOLD_CONF:
            valid_points[name] = np.array([x, y])
    if len(valid_points) < 3:
        return None
    from itertools import combinations
    for triplet in combinations(valid_points.keys(), 3):
        a, b, c = valid_points[triplet[0]], valid_points[triplet[1]], valid_points[triplet[2]]
        if angle_between_points(a, b, c) > 150:
            return True
    return False

def iou(boxA, boxB):
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return 0
    inter = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union

def send_seat_update(seat_id, occupied):
    try:
        res = requests.put(API_URL.format(seat_id=seat_id), json={"status": occupied}, timeout=1)
        print(f"✅ API cập nhật ghế {seat_id}: {'Occupied' if occupied else 'Empty'} | Status: {res.status_code}")
    except Exception as e:
        print(f"❌ API lỗi ghế {seat_id}: {e}")

# ========= VIDEO =========
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(SAVE_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    current_time = time.time()
    detections = detector.detect_persons(frame, conf=THRESHOLD_CONF)
    person_in_seat = {seat["id"]: False for seat in seats}

    for x1, y1, x2, y2, conf in detections:
        w, h = x2 - x1, y2 - y1
        ratio = h / w if w > 0 else 0
        if ratio > 2.3:
            label = "Standing"
        elif ratio < 1.2:
            label = "Sitting"
        else:
            person_img = frame[y1:y2, x1:x2]
            if person_img.size == 0:
                continue
            keypoints = run_mediapipe(person_img)
            if keypoints is None:
                label = "Sitting"
            else:
                pose_result = is_standing(keypoints)
                label = "Standing" if pose_result else "Sitting"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        for seat in seats:
            if iou((x1, y1, w, h), seat["rect"]) > 0.3:
                is_occupied_now = label == "Sitting"
                person_in_seat[seat["id"]] = True
                if is_occupied_now != seat["last_state"]:
                    if seat["change_candidate"] != is_occupied_now:
                        seat["change_candidate"] = is_occupied_now
                        seat["change_candidate_frame_count"] = 1
                    else:
                        seat["change_candidate_frame_count"] += 1
                        if seat["change_candidate_frame_count"] >= 8 and \
                           current_time - seat["last_change_time"] >= 3:
                            seat["occupied"] = is_occupied_now
                            seat["last_state"] = is_occupied_now
                            seat["last_change_time"] = current_time
                            seat["change_candidate"] = None
                            seat["change_candidate_frame_count"] = 0
                            send_seat_update(seat["id"], is_occupied_now)
                else:
                    seat["change_candidate"] = None
                    seat["change_candidate_frame_count"] = 0

    # handle no person
    for seat in seats:
        if not person_in_seat[seat["id"]]:
            is_occupied_now = False
            if is_occupied_now != seat["last_state"]:
                if seat["change_candidate"] != is_occupied_now:
                    seat["change_candidate"] = is_occupied_now
                    seat["change_candidate_frame_count"] = 1
                else:
                    seat["change_candidate_frame_count"] += 1
                    if seat["change_candidate_frame_count"] >= 8 and \
                       current_time - seat["last_change_time"] >= 5:
                        seat["occupied"] = is_occupied_now
                        seat["last_state"] = is_occupied_now
                        seat["last_change_time"] = current_time
                        seat["change_candidate"] = None
                        seat["change_candidate_frame_count"] = 0
                        send_seat_update(seat["id"], is_occupied_now)
            else:
                seat["change_candidate"] = None
                seat["change_candidate_frame_count"] = 0

    for seat in seats:
        x, y, w, h = seat["rect"]
        color = (0, 255, 0) if seat["occupied"] else (0, 0, 255)
        label = f"Seat {seat['id']}: {'Occupied' if seat['occupied'] else 'Empty'}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    out.write(frame)
    cv2.imshow("Seat Status", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"✅ Output saved to {SAVE_PATH}")
