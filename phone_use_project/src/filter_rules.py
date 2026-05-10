import math
import numpy as np

COCO_PHONE_CLASS = 67
COCO_PERSON_CLASS = 0

def center_xyxy(box):
    x1,y1,x2,y2 = box
    return np.array([(x1+x2)/2, (y1+y2)/2], dtype=float)

def dist(a,b):
    return float(np.linalg.norm(np.array(a)-np.array(b)))

def norm_dist(a,b,w,h):
    return dist(a,b) / max(math.sqrt(w*w+h*h), 1.0)

def elbow_angle(shoulder, elbow, wrist):
    a = np.array(shoulder) - np.array(elbow)
    b = np.array(wrist) - np.array(elbow)
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-6
    cosv = np.clip(np.dot(a,b)/denom, -1, 1)
    return float(np.degrees(np.arccos(cosv)))

def frame_score(det_result, pose_result, image_shape):
    h, w = image_shape[:2]
    boxes = det_result.boxes
    if boxes is None or len(boxes) == 0:
        return 0.0, {'phone': False, 'person': False}
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    phone_idxs = np.where(cls == COCO_PHONE_CLASS)[0]
    person_idxs = np.where(cls == COCO_PERSON_CLASS)[0]
    if len(phone_idxs) == 0:
        return 0.0, {'phone': False, 'person': len(person_idxs) > 0}
    phone_i = phone_idxs[np.argmax(conf[phone_idxs])]
    phone_box = xyxy[phone_i]
    phone_c = center_xyxy(phone_box)
    phone_conf = float(conf[phone_i])

    # pose keypoints: COCO 17, wrists 9/10, elbows 7/8, shoulders 5/6, nose 0
    hand_phone = 0.0
    head_down = 0.0
    elbow_bend = 0.0
    face_phone = 0.0
    if pose_result.keypoints is not None and len(pose_result.keypoints.xy) > 0:
        kpts_all = pose_result.keypoints.xy.cpu().numpy()
        # choose pose closest to phone
        best = None; bestd = 999
        for kpts in kpts_all:
            wrists = [kpts[9], kpts[10]]
            dmin = min(norm_dist(phone_c, wr, w, h) for wr in wrists if wr[0] > 0 and wr[1] > 0) if len(wrists) else 999
            if dmin < bestd:
                bestd = dmin; best = kpts
        if best is not None:
            wrists = [best[9], best[10]]
            valid_wrists = [wr for wr in wrists if wr[0] > 0 and wr[1] > 0]
            if valid_wrists:
                dmin = min(norm_dist(phone_c, wr, w, h) for wr in valid_wrists)
                hand_phone = max(0.0, 1.0 - dmin / 0.18)
            nose = best[0]
            shoulders = [best[5], best[6]]
            valid_sh = [s for s in shoulders if s[0] > 0 and s[1] > 0]
            if nose[0] > 0 and valid_sh:
                sh_y = np.mean([s[1] for s in valid_sh])
                # nose below shoulder midpoint often implies bad pose; for phone viewing use relative phone under face
                face_phone = max(0.0, 1.0 - norm_dist(phone_c, nose, w, h) / 0.32)
                head_down = 1.0 if phone_c[1] > nose[1] else 0.4
            for side in [(5,7,9), (6,8,10)]:
                sh, el, wr = best[side[0]], best[side[1]], best[side[2]]
                if min(sh[0], el[0], wr[0]) > 0:
                    ang = elbow_angle(sh, el, wr)
                    elbow_bend = max(elbow_bend, max(0.0, 1.0 - abs(ang-70)/80))

    score = 0.30 * phone_conf + 0.25 * hand_phone + 0.20 * face_phone + 0.15 * head_down + 0.10 * elbow_bend
    ev = {'phone': True, 'person': len(person_idxs)>0, 'phone_conf': phone_conf,
          'hand_phone': hand_phone, 'face_phone': face_phone, 'head_down': head_down, 'elbow_bend': elbow_bend}
    return float(score), ev

def video_decision(frame_scores, pure_threshold=0.75, review_low=0.45):
    if not frame_scores:
        return 'reject', 0.0
    scores = np.array(frame_scores, dtype=float)
    top = float(np.mean(np.sort(scores)[-max(1, len(scores)//3):]))
    valid_ratio = float((scores > review_low).mean())
    final = 0.7 * top + 0.3 * valid_ratio
    if final >= pure_threshold:
        return 'pure', final
    if final >= review_low:
        return 'review', final
    return 'reject', final
