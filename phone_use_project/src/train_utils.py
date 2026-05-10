import copy, torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay=decay; self.shadow=copy.deepcopy(model).eval()
        for p in self.shadow.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        for s,p in zip(self.shadow.parameters(), model.parameters()):
            s.data.mul_(self.decay).add_(p.data, alpha=1-self.decay)

def fgsm_attack(x, eps, grad):
    return torch.clamp(x + eps * grad.sign(), 0, 1).detach()

def mixup_batch(x, y, alpha=0.2, num_classes=2):
    if alpha <= 0: return x, torch.nn.functional.one_hot(y, num_classes).float()
    lam = torch.distributions.Beta(alpha, alpha).sample().to(x.device)
    idx = torch.randperm(x.size(0), device=x.device)
    y1 = torch.nn.functional.one_hot(y, num_classes).float()
    y2 = torch.nn.functional.one_hot(y[idx], num_classes).float()
    return lam*x + (1-lam)*x[idx], lam*y1 + (1-lam)*y2

def soft_cross_entropy(logits, targets):
    return -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()

def metrics_from_logits(logits, y):
    prob = torch.softmax(logits, dim=1)[:,1].detach().cpu().numpy()
    pred = (prob >= 0.5).astype(int)
    yy = y.detach().cpu().numpy()
    acc = accuracy_score(yy, pred)
    p,r,f,_ = precision_recall_fscore_support(yy, pred, average='binary', zero_division=0)
    try: auc = roc_auc_score(yy, prob)
    except Exception: auc = 0.0
    return {'acc':acc,'precision':p,'recall':r,'f1':f,'auc':auc}
