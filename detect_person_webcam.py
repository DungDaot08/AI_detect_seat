import sys
sys.path.insert(0, './YOLOX')

import cv2
import numpy as np
import time
import requests
import subprocess
import threading
import queue
import torch

from YOLOX.yolox.data.data_augment import preproc
from YOLOX.yolox.data.datasets import COCO_CLASSES
from YOLOX.yolox.exp.build import get_exp_by_name
from YOLOX.yolox.utils import postprocess
import mediapipe as mp

# ===== CONFIG =====
THRESHOLD_CONF = 0.5
#CAMERA_INDEX = "rtsp://admin:HG123456@123.27.38.44:554/Streaming/Channels/101"
CAMERA_INDEX = 0
API_URL = "https://detect-seat.onrender.com/seats/{seat_id}"
FFMPEG_BIN = "ffmpeg"
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
RECONNECT_DELAY = 5
FPS = 1

# ===== YOLOX INIT =====
class YOLOXDetector:
    def __init__(self, model='yolox-l', ckpt='yolox_l.pth'):
        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        self.exp = get_exp_by_name(model)
        self.test_size = self.exp.test_size
        self.model = self.exp.get_model()
        self.model.to(self.device)
        self.model.eval()
        ckpt_data = torch.load(ckpt, map_location=self.device)
        self.model.load_state_dict(ckpt_data["model"])
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

    def detect(self, img_bgr):
        img, ratio = preproc(img_bgr, self.test_size, self.mean, self.std)
        img_tensor = torch.from_numpy(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            outputs = postprocess(outputs, self.exp.num_classes, self.exp.test_conf, self.exp.nmsthre)
        boxes_out = []
        if outputs[0] is not None:
            dets = outputs[0].cpu().numpy()
            dets[:, 0:4] /= ratio  # scale back
            for x1, y1, x2, y2, obj_conf, cls_conf, cls_id in dets:
                score = obj_conf * cls_conf
                if score >= THRESHOLD_CONF:
                    boxes_out.append({
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),
                        "conf": float(score),
                        "cls": int(cls_id)
                    })
        return boxes_out

detector = YOLOXDetector(model='yolox-l', ckpt='yolox_l.pth')

# ===== Mediapipe pose =====
mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(static_image_mode=False, model_complexity=0,
                             enable_segmentation=False, min_detection_confidence=THRESHOLD_CONF)

# ===== Seats config =====
seats = [
    {"id": 9, "counter_id": 5, "rect": (690, 20, 210, 150), "occupied": False, "type": "client", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 10, "counter_id": 5, "rect": (1060, 0, 240, 180), "occupied": False, "type": "officer", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 7, "counter_id": 4, "rect": (640, 150, 260, 150), "occupied": False, "type": "client", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 8, "counter_id": 4, "rect": (1070, 140, 220, 160), "occupied": False, "type": "officer", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 5, "counter_id": 3, "rect": (560, 330, 350, 190), "occupied": False, "type": "client", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 6, "counter_id": 3, "rect": (1140, 260, 280, 180), "occupied": False, "type": "officer", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 3, "counter_id": 2, "rect": (400, 540, 390, 250), "occupied": False, "type": "client", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 4, "counter_id": 2, "rect": (1150, 470, 360, 220), "occupied": False, "type": "officer", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 1, "counter_id": 1, "rect": (360, 870, 430, 210), "occupied": False, "type": "client", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
    {"id": 2, "counter_id": 1, "rect": (1240, 750, 400, 260), "occupied": False, "type": "officer", "last_state": False, "last_change_time": 0, "change_candidate": None, "change_candidate_frame_count": 0},
]

# ===== Utils =====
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
    key_indices = {
        "shoulder": idx.LEFT_SHOULDER.value,
        "hip": idx.LEFT_HIP.value,
        "knee": idx.LEFT_KNEE.value,
    }
    points = {}
    if keypoints is not None:
        for name, i in key_indices.items():
            x, y, conf = keypoints[i]
            if conf > THRESHOLD_CONF:
                points[name] = np.array([x, y])
    if len(points) < 3:
        return None
    from itertools import combinations
    for a, b, c in combinations(points.keys(), 3):
        angle = angle_between_points(points[a], points[b], points[c])
        if angle > 160:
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

def send_seat_update(seat_id, occupied, tenxa):
    url = f"{API_URL.format(seat_id=seat_id)}?tenxa={tenxa}"
    try:
        res = requests.put(url, json={"status": occupied}, timeout=1)
        print(f"✅ Seat {seat_id} updated: {'Occupied' if occupied else 'Empty'}")
    except Exception as e:
        print(f"❌ Failed to update seat {seat_id}: {e}")

def start_ffmpeg():
    cmd = [
        FFMPEG_BIN,
        "-rtsp_transport", "tcp",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-i", CAMERA_INDEX,
        "-vf", f"fps={FPS},scale={FRAME_WIDTH}:{FRAME_HEIGHT}",
        "-an",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-"
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)

# ===== Frame thread =====
frame_queue = queue.Queue(maxsize=1)
frame_size = FRAME_WIDTH * FRAME_HEIGHT * 3

def read_frame_thread():
    global process
    while True:
        raw_frame = process.stdout.read(frame_size)
        if len(raw_frame) != frame_size:
            print(f"⚠️ Frame read error: restarting ffmpeg...")
            process.terminate()
            time.sleep(RECONNECT_DELAY)
            process = start_ffmpeg()
            continue
        try:
            frame_queue.put(raw_frame, block=False)
        except queue.Full:
            frame_queue.get_nowait()
            frame_queue.put_nowait(raw_frame)

process = start_ffmpeg()
threading.Thread(target=read_frame_thread, daemon=True).start()

# ===== Main loop =====
while True:
    try:
        raw_frame = frame_queue.get(timeout=1)
        frame = np.frombuffer(raw_frame, np.uint8).reshape((FRAME_HEIGHT, FRAME_WIDTH, 3)).copy()
    except queue.Empty:
        continue

    current_time = time.time()
    try:
        detections = detector.detect(frame)
    except Exception as e:
        print(f"⚠️ YOLOX error: {e}")
        continue

    person_in_seat = {seat["id"]: False for seat in seats}

    for det in detections:
        if det["cls"] != 0:  # only person
            continue
        x1, y1, x2, y2 = det["bbox"]
        conf = det["conf"]
        if conf < THRESHOLD_CONF:
            continue
        w, h = x2 - x1, y2 - y1
        ratio = h / w if w > 0 else 0
        label = "Standing" if ratio > 2.4 else "Sitting"
        if 1.5 <= ratio <= 2.4:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            keypoints = run_mediapipe(crop)
            label = "Standing" if is_standing(keypoints) else "Sitting"

        for seat in seats:
            if iou((x1, y1, w, h), seat["rect"]) > 0.3:
                is_occupied = label == "Sitting"
                person_in_seat[seat["id"]] = True
                if is_occupied != seat["last_state"]:
                    if seat["change_candidate"] != is_occupied:
                        seat["change_candidate"] = is_occupied
                        seat["change_candidate_frame_count"] = 1
                    else:
                        seat["change_candidate_frame_count"] += 1
                        if seat["change_candidate_frame_count"] >= 5 and current_time - seat["last_change_time"] >= 5:
                            seat["occupied"] = is_occupied
                            seat["last_state"] = is_occupied
                            seat["last_change_time"] = current_time
                            seat["change_candidate"] = None
                            seat["change_candidate_frame_count"] = 0
                            send_seat_update(seat["id"], is_occupied, tenxa="phuonghagiang1")

    for seat in seats:
        if not person_in_seat[seat["id"]]:
            is_occupied = False
            if is_occupied != seat["last_state"]:
                if seat["change_candidate"] != is_occupied:
                    seat["change_candidate"] = is_occupied
                    seat["change_candidate_frame_count"] = 1
                else:
                    seat["change_candidate_frame_count"] += 1
                    if seat["change_candidate_frame_count"] >= 5 and current_time - seat["last_change_time"] >= 5:
                        seat["occupied"] = is_occupied
                        seat["last_state"] = is_occupied
                        seat["last_change_time"] = current_time
                        seat["change_candidate"] = None
                        seat["change_candidate_frame_count"] = 0
                        send_seat_update(seat["id"], is_occupied, tenxa="phuonghagiang1")

    for seat in seats:
        x, y, w, h = seat["rect"]
        color = (0, 255, 0) if seat["occupied"] else (0, 0, 255)
        label = f"Seat {seat['id']}: {'Occupied' if seat['occupied'] else 'Empty'}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    resized_frame = cv2.resize(frame, (640, 480))
    cv2.imshow("Seat Detection", resized_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

process.terminate()
cv2.destroyAllWindows()
