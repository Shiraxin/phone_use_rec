import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.dataset import PhoneVideoDataset
from src.model import FrameBackboneTemporalHead
from src.train_utils import EMA, fgsm_attack, mixup_batch, soft_cross_entropy, metrics_from_logits


def evaluate(model, loader, device):
    model.eval(); all_logits=[]; all_y=[]; loss_sum=0; ce=nn.CrossEntropyLoss()
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            logits=model(x); loss=ce(logits,y)
            loss_sum += loss.item()*x.size(0); all_logits.append(logits.cpu()); all_y.append(y.cpu())
    logits=torch.cat(all_logits); y=torch.cat(all_y)
    m=metrics_from_logits(logits,y); m['loss']=loss_sum/len(loader.dataset)
    return m


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--val_manifest', required=True)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--image_size', type=int, default=224)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--model', default='efficientnet_b0', choices=['efficientnet_b0','resnet18'])
    ap.add_argument('--use_amp', action='store_true')
    ap.add_argument('--use_mixup', action='store_true')
    ap.add_argument('--mixup_alpha', type=float, default=0.2)
    ap.add_argument('--use_fgsm', action='store_true')
    ap.add_argument('--fgsm_epsilon', type=float, default=0.003)
    ap.add_argument('--out_dir', default='outputs')
    args=ap.parse_args()

    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    train_ds=PhoneVideoDataset(args.manifest,args.image_size,args.frames,train=True)
    val_ds=PhoneVideoDataset(args.val_manifest,args.image_size,args.frames,train=False)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=4,pin_memory=True)

    model=FrameBackboneTemporalHead(args.model).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    scaler=torch.amp.GradScaler('cuda', enabled=args.use_amp and device=='cuda')
    ce=nn.CrossEntropyLoss(label_smoothing=0.05)
    ema=EMA(model)
    best=0; history=[]

    for ep in range(1,args.epochs+1):
        model.train(); pbar=tqdm(train_loader,desc=f'Epoch {ep}/{args.epochs}')
        total_loss=0
        for x,y in pbar:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            if args.use_fgsm:
                x.requires_grad_(True)
            with torch.amp.autocast('cuda', enabled=args.use_amp and device=='cuda'):
                if args.use_mixup:
                    xm, ym = mixup_batch(x,y,args.mixup_alpha,2)
                    logits=model(xm); loss=soft_cross_entropy(logits,ym)
                else:
                    logits=model(x); loss=ce(logits,y)
            scaler.scale(loss).backward(retain_graph=args.use_fgsm)
            if args.use_fgsm and x.grad is not None:
                x_adv=fgsm_attack(x,args.fgsm_epsilon,x.grad)
                with torch.amp.autocast('cuda', enabled=args.use_amp and device=='cuda'):
                    loss_adv=ce(model(x_adv),y)
                    loss = 0.7*loss + 0.3*loss_adv
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); ema.update(model)
            total_loss += loss.item()*x.size(0); pbar.set_postfix(loss=loss.item())
        sched.step()
        val=evaluate(ema.shadow,val_loader,device)
        val['epoch']=ep; val['train_loss']=total_loss/len(train_ds); history.append(val)
        print(json.dumps(val,ensure_ascii=False,indent=2))
        if val['f1'] > best:
            best=val['f1']
            torch.save({'model':ema.shadow.state_dict(),'args':vars(args),'metrics':val}, out/'best.pt')
        torch.save({'model':model.state_dict(),'args':vars(args),'metrics':val}, out/'last.pt')
        (out/'history.json').write_text(json.dumps(history,ensure_ascii=False,indent=2))
    print('Best F1:', best)

if __name__=='__main__': main()
