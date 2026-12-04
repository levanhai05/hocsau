import math, torch
from torch import nn
from pathlib import Path
PAD,BOS,EOS=0,1,2

def encode(s): return [BOS]+[b+3 for b in s.encode('utf8')]+[EOS]
def decode(ids): return bytes(i-3 for i in ids if 3<=i<259).decode('utf8',errors='replace')
class Transformer(nn.Module):
    def __init__(self,d=128):
        super().__init__(); self.emb=nn.Embedding(259,d,padding_idx=PAD); self.pos=nn.Embedding(1024,d); self.net=nn.Transformer(d_model=d,nhead=4,num_encoder_layers=2,num_decoder_layers=2,dim_feedforward=256,dropout=.1,batch_first=True); self.out=nn.Linear(d,259)
    def embed(self,x): return self.emb(x)*math.sqrt(self.emb.embedding_dim)+self.pos(torch.arange(x.size(1),device=x.device))
    def forward(self,s,t):
        mask=torch.ones(t.size(1),t.size(1),device=t.device,dtype=torch.bool).triu(1)
        return self.out(self.net(self.embed(s),self.embed(t),tgt_mask=mask,src_key_padding_mask=s.eq(PAD),tgt_key_padding_mask=t.eq(PAD),memory_key_padding_mask=s.eq(PAD)))
    @torch.inference_mode()
    def predict(self,text):
        device=next(self.parameters()).device; s=torch.tensor([encode(text)],device=device); t=torch.tensor([[BOS]],device=device); scores=[]
        if s.size(1)>768: raise ValueError('Câu quá dài')
        for _ in range(min(768,s.size(1)+48)):
            prob=self(s,t)[0,-1].softmax(-1); prob[:2]=0; v,i=prob.max(0); scores.append(float(v)); token=int(i)
            if token==EOS: break
            t=torch.cat([t,i.reshape(1,1)],1)
        return decode(t[0].tolist()),math.exp(sum(math.log(max(x,1e-12)) for x in scores)/max(1,len(scores)))
class ByT5:
    def __init__(self,path,device):
        from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
        self.tokenizer=AutoTokenizer.from_pretrained(path); self.model=AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval(); self.device=device
    @torch.inference_mode()
    def predict(self,text):
        x=self.tokenizer(text,return_tensors='pt').to(self.device)
        if x.input_ids.size(1)>768: raise ValueError('Câu quá dài')
        o=self.model.generate(**x,max_new_tokens=min(768,x.input_ids.size(1)+48),num_beams=4,return_dict_in_generate=True,output_scores=True)
        ids=o.sequences[0,1:]; scores=torch.stack([s.log_softmax(-1)[0,i] for s,i in zip(o.scores,ids)]) if len(o.scores) else torch.tensor([0.])
        return self.tokenizer.decode(o.sequences[0],skip_special_tokens=True),float(scores.mean().exp())
class BartPho:
    def __init__(self,path,device):
        from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
        self.tokenizer=AutoTokenizer.from_pretrained(path); self.model=AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval(); self.device=device
    @torch.inference_mode()
    def predict(self,text):
        x=self.tokenizer(text,return_tensors='pt'); x.pop('token_type_ids',None); x=x.to(self.device)
        if x.input_ids.size(1)>512: raise ValueError('Câu quá dài')
        o=self.model.generate(**x,max_new_tokens=min(512,x.input_ids.size(1)+32),num_beams=4,return_dict_in_generate=True,output_scores=True)
        out=self.tokenizer.decode(o.sequences[0],skip_special_tokens=False)
        for t in ('<s>','</s>','<pad>'): out=out.replace(t,'')
        sc=getattr(o,'sequences_scores',None)
        return ' '.join(out.split()),(float(sc[0].exp()) if sc is not None else 1.0)
def load(name):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if name=='transformer':
        m=Transformer().to(device);m.load_state_dict(torch.load('checkpoints/transformer.pt',map_location=device,weights_only=True));return m.eval()
    if name=='bartpho':return BartPho('checkpoints/bartpho',device)
    return ByT5('checkpoints/byt5',device)