from pathlib import Path
import pandas as pd
from .video_utils import list_videos


def read_annotations(dataset_root):
    root = Path(dataset_root)
    csvs = list(root.rglob('*.csv'))
    rows = []
    for csv in csvs:
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        cols = [c.lower() for c in df.columns]
        if any('label' in c for c in cols) or any('class' in c for c in cols):
            label_col = df.columns[[('label' in c or 'class' in c) for c in cols].index(True)]
        else:
            label_col = df.columns[0]
        id_col = None
        for key in ['youtube_id', 'id', 'video_id']:
            for c in df.columns:
                if key in c.lower():
                    id_col = c
                    break
        if id_col is None and len(df.columns) > 1:
            id_col = df.columns[1]
        split = 'train' if 'train' in csv.name.lower() else 'val' if 'val' in csv.name.lower() else 'test' if 'test' in csv.name.lower() else 'unknown'
        for _, r in df.iterrows():
            label = str(r[label_col]).strip().replace('"','')
            vid = str(r[id_col]).strip()[:11] if id_col else ''
            rows.append({'video_id': vid, 'label': label, 'split': split, 'csv': str(csv)})
    return pd.DataFrame(rows).drop_duplicates()


def find_texting_candidates(dataset_root):
    root = Path(dataset_root)
    ann = read_annotations(root)
    ann = ann[ann['label'].str.lower().eq('texting')].copy()
    videos = list_videos(root)
    video_map = {p.stem[:11]: p for p in videos}
    ann['path'] = ann['video_id'].map(lambda x: str(video_map.get(str(x)[:11], '')))
    ann = ann[ann['path'] != '']
    return ann
