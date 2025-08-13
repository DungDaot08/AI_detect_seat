import sys
sys.path.insert(0, './YOLOX')
import torch
import numpy as np
import cv2

from YOLOX.yolox.data.data_augment import preproc
from YOLOX.yolox.data.datasets import COCO_CLASSES
from YOLOX.yolox.exp.build import get_exp_by_name
from YOLOX.yolox.utils import postprocess
from utils.visualize import vis

COCO_MEAN = (0.485, 0.456, 0.406)
COCO_STD = (0.229, 0.224, 0.225)


class Detector:
    """ Detector YOLOX cho ảnh/video """
    def __init__(self, model='yolox-l', ckpt='yolox_l.pth', resize_out=(1280, 720)):
        super(Detector, self).__init__()

        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

        self.exp = get_exp_by_name(model)
        self.test_size = self.exp.test_size
        self.model = self.exp.get_model()
        self.model.to(self.device)
        self.model.eval()

        checkpoint = torch.load(ckpt, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])

        self.resize_out = resize_out

    def detect(self, raw_img, visual=True, conf=0.5, only_person=True):
        info = {}
        img, ratio = preproc(raw_img, self.test_size, COCO_MEAN, COCO_STD)
        info['raw_img'] = raw_img
        info['img'] = img

        img = torch.from_numpy(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img)
            outputs = postprocess(
                outputs, self.exp.num_classes, self.exp.test_conf, self.exp.nmsthre
            )

        if outputs[0] is None:
            info.update({
                'boxes': None,
                'scores': None,
                'class_ids': None,
                'box_nums': 0
            })
            visual_img = raw_img.copy()
        else:
            outputs = outputs[0].cpu().numpy()
            info['boxes'] = outputs[:, 0:4] / ratio
            info['scores'] = outputs[:, 4] * outputs[:, 5]
            info['class_ids'] = outputs[:, 6]

            # Lọc theo confidence
            mask = info['scores'] >= conf

            # Lọc thêm nếu chỉ lấy người
            if only_person:
                person_class_id = COCO_CLASSES.index("person")
                mask = np.logical_and(mask, info['class_ids'] == person_class_id)

            info['boxes'] = info['boxes'][mask]
            info['scores'] = info['scores'][mask]
            info['class_ids'] = info['class_ids'][mask]
            info['box_nums'] = mask.sum()

            if visual:
                visual_img = vis(
                    info['raw_img'],
                    info['boxes'],
                    info['scores'],
                    info['class_ids'],
                    conf,
                    COCO_CLASSES
                )
            else:
                visual_img = raw_img.copy()

        if self.resize_out:
            visual_img = cv2.resize(visual_img, self.resize_out)

        return visual_img, info


if __name__ == '__main__':
    # Đường dẫn video
    video_path = "D:/Detect-seat/images/fps2.mp4"

    detector = Detector(model='yolox-l', ckpt='yolox_l.pth')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Không mở được video:", video_path)
        sys.exit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        visual_img, out = detector.detect(frame, conf=0.5, only_person=True)

        cv2.imshow("YOLOX Person Detection", visual_img)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
            break

    cap.release()
    cv2.destroyAllWindows()
