from pathlib import Path
import random
import cv2
import torch
from torch.utils.data import Dataset
import pandas as pd
from .video_utils import sample_frames

class PhoneVideoDataset(Dataset):
    def __init__(self, manifest, image_size=224, frames=16, train=True):
        self.df = pd.read_csv(manifest)
        self.df = self.df[self.df['label'].isin([0,1])].reset_index(drop=True)
        self.image_size = image_size
        self.frames = frames
        self.train = train
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        frames = sample_frames(r['path'], self.frames)
        if len(frames) == 0:
            x = torch.zeros(self.frames, 3, self.image_size, self.image_size)
        else:
            arr = []
            for fr in frames:
                fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                fr = cv2.resize(fr, (self.image_size, self.image_size))
                if self.train and random.random() < 0.5:
                    fr = cv2.flip(fr, 1)
                t = torch.from_numpy(fr).permute(2,0,1).float() / 255.0
                arr.append(t)
            while len(arr) < self.frames: arr.append(arr[-1])
            x = torch.stack(arr[:self.frames], dim=0)
        y = torch.tensor(int(r['label']), dtype=torch.long)
        return x, y
