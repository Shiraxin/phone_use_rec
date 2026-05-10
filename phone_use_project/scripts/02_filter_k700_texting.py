import argparse, shutil
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO
from src.k700_index import find_texting_candidates
from src.video_utils import sample_frames, save_preview
from src.filter_rules import frame_score, video_decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--yolo_det', default='yolov8n.pt')
    ap.add_argument('--yolo_pose', default='yolov8n-pose.pt')
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--pure_threshold', type=float, default=0.75)
    ap.add_argument('--review_low', type=float, default=0.45)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for d in ['pure','review','reject','previews']:
        (out/d).mkdir(exist_ok=True, parents=True)

    det = YOLO(args.yolo_det)
    pose = YOLO(args.yolo_pose)
    cand = find_texting_candidates(args.dataset_root)
    print(f'Found texting candidates: {len(cand)}')
    rows = []
    for _, r in tqdm(cand.iterrows(), total=len(cand)):
        vp = Path(r['path'])
        frames = sample_frames(vp, args.frames)
        fs, evidences = [], []
        for fr in frames:
            dres = det.predict(fr, classes=[0,67], conf=0.20, verbose=False)[0]
            pres = pose.predict(fr, conf=0.20, verbose=False)[0]
            s, ev = frame_score(dres, pres, fr.shape)
            fs.append(s); evidences.append(ev)
        decision, score = video_decision(fs, args.pure_threshold, args.review_low)
        dst = out/decision/vp.name
        if not dst.exists():
            try: dst.symlink_to(vp.resolve())
            except Exception: shutil.copy2(vp, dst)
        if frames:
            save_preview(frames[len(frames)//2], out/'previews'/f'{vp.stem}_{decision}_{score:.2f}.jpg')
        rows.append({'path': str(dst), 'src_path': str(vp), 'split': r.get('split','unknown'), 'label': 1 if decision=='pure' else -1 if decision=='review' else 0, 'decision': decision, 'score': score})
    pd.DataFrame(rows).to_csv(out/'manifest.csv', index=False)
    print('Saved:', out/'manifest.csv')

if __name__ == '__main__':
    main()
