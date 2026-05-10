import argparse, torch
from src.dataset import PhoneVideoDataset
from src.model import FrameBackboneTemporalHead
import pandas as pd, tempfile


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--video',required=True); ap.add_argument('--checkpoint',required=True); ap.add_argument('--frames',type=int,default=16); ap.add_argument('--image_size',type=int,default=224)
    args=ap.parse_args(); device='cuda' if torch.cuda.is_available() else 'cpu'
    ckpt=torch.load(args.checkpoint,map_location=device); margs=ckpt.get('args',{})
    model=FrameBackboneTemporalHead(margs.get('model','efficientnet_b0'),pretrained=False).to(device)
    model.load_state_dict(ckpt['model']); model.eval()
    with tempfile.NamedTemporaryFile(suffix='.csv',delete=False) as f:
        pd.DataFrame([{'path':args.video,'label':0}]).to_csv(f.name,index=False); ds=PhoneVideoDataset(f.name,args.image_size,args.frames,False)
    x,_=ds[0]; x=x.unsqueeze(0).to(device)
    with torch.no_grad(): prob=torch.softmax(model(x),dim=1)[0,1].item()
    print({'video':args.video,'playing_phone_prob':round(prob,4),'label':'playing_phone' if prob>=0.5 else 'not_playing_phone'})
if __name__=='__main__': main()
