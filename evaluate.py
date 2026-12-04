import argparse,json,difflib
from pathlib import Path
from models import load, encode, decode, PAD, BOS, EOS
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from train import rows

def edits(s,t):
    a,b=s.split(),t.split();return {(i,j,tuple(b[k:l])) for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal'}
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
@torch.inference_mode()
def predict_batch(model, texts):
    device=next(model.parameters()).device
    seqs=[encode(s) for s in texts]
    lengths=torch.tensor([min(768,len(x)+48) for x in seqs],device=device)
    src=pad_sequence([torch.tensor(x,device=device) for x in seqs],batch_first=True,padding_value=PAD)
    padding=src.eq(PAD)
    memory=model.net.encoder(model.embed(src),src_key_padding_mask=padding)
    t=torch.full((len(texts),1),BOS,dtype=torch.long,device=device)
    done=torch.zeros(len(texts),dtype=torch.bool,device=device)
    for step in range(int(lengths.max().item())):
        mask=torch.ones(t.size(1),t.size(1),device=device,dtype=torch.bool).triu(1)
        h=model.net.decoder(model.embed(t),memory,tgt_mask=mask,memory_key_padding_mask=padding)
        logits=model.out(h[:,-1]); logits[:,:2]=-torch.inf
        token=logits.argmax(-1)
        token=torch.where(done,torch.full_like(token,EOS),token)
        t=torch.cat([t,token[:,None]],dim=1)
        done=done | token.eq(EOS) | (lengths<=step+1)
        if bool(done.all()): break
    return [decode(row) for row in t[:,1:].tolist()]

def predictions(model,name,data,batch):
    with tqdm(total=len(data),desc=f'Evaluate {name}',unit='sample') as bar:
        for start in range(0,len(data),batch):
            chunk=data[start:start+batch]
            if name=='transformer':
                outputs=predict_batch(model,[r['source'] for r in chunk])
            else:
                outputs=[model.predict(r['source'])[0] for r in chunk]
            for r,p in zip(chunk,outputs):
                yield r,p
                bar.update(1)

def evaluate(name,batch=8):
    model=load(name); tp=fp=fn=dt=dfp=dfn=exact=ce=we=nc=nw=0; errors=[];data=rows('test')
    for r,p in predictions(model,name,data,batch):
        s,t=r['source'],r['target'];p=' '.join(p.split());a,b=edits(s,t),edits(s,p);tp+=len(a&b);fp+=len(b-a);fn+=len(a-b);aa={(i,j) for i,j,_ in a};bb={(i,j) for i,j,_ in b};dt+=len(aa&bb);dfp+=len(bb-aa);dfn+=len(aa-bb);exact+=p==t;ce+=distance(p,t);we+=distance(p.split(),t.split());nc+=len(t);nw+=len(t.split())
        if p!=t:errors.append(dict(source=s,target=t,prediction=p))
    def prf(a,b,c):return {'precision':a/max(1,a+b),'recall':a/max(1,a+c),'f1':2*a/max(1,2*a+b+c)}
    out={'samples':len(data),'sentence_accuracy':exact/max(1,len(data)),'CER':ce/max(1,nc),'WER':we/max(1,nw),**{'correction_'+k:v for k,v in prf(tp,fp,fn).items()},**{'detection_'+k:v for k,v in prf(dt,dfp,dfn).items()}}
    Path('results').mkdir(exist_ok=True);Path(f'results/{name}_metrics.json').write_text(json.dumps(out,indent=2));Path(f'results/{name}_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf8');print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['transformer','byt5','bartpho'],required=True);p.add_argument('--batch',type=int,default=8);args=p.parse_args();evaluate(args.model,max(1,args.batch))