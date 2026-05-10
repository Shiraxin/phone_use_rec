import argparse, pandas as pd
from sklearn.model_selection import train_test_split

ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--out_prefix',default='data/phone_clean/manifest'); ap.add_argument('--test_size',type=float,default=0.2)
args=ap.parse_args()
df=pd.read_csv(args.manifest)
df=df[df['decision'].isin(['pure','reject'])].copy()
df['label']=df['decision'].map({'pure':1,'reject':0})
train,val=train_test_split(df,test_size=args.test_size,random_state=42,stratify=df['label'])
train.to_csv(args.out_prefix+'_train.csv',index=False); val.to_csv(args.out_prefix+'_val.csv',index=False)
print(len(train),len(val))
