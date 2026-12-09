import numpy as np
import torch
from torch import nn
from collections import deque

class Predictor(nn.Module):
    def __init__(self, fixed=False):
        super().__init__(); self.fixed=fixed
        self.enc=nn.ModuleList([nn.GRU(4,32,batch_first=True) for _ in range(4)])
        self.gate=nn.Linear(128,4); self.fuse=nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Dropout(.1)); self.head=nn.Linear(128,6)
    def forward(self,x):
        z=torch.stack([m(x[:,:,i*4:(i+1)*4])[1][-1] for i,m in enumerate(self.enc)],1)
        if not self.fixed: z=z*torch.softmax(self.gate(z.flatten(1)),1).unsqueeze(-1)*4
        return torch.sigmoid(self.head(self.fuse(z.flatten(1))))

class DQN(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(48,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3))
    def forward(self,x): return self.net(x)

def tx_energy(d,bits=1024):
    return bits*(50e-9+np.where(d<np.sqrt(10e-12/1.3e-15),10e-12*d**2,1.3e-15*d**4))

def fairness(x):
    x=np.asarray(x); return float(x.sum()**2/(len(x)*(x*x).sum())) if np.any(x) else 0.

class Environment:
    """Interval-driven packet simulator; 100 ms intervals, serialized radio slots per gateway.
    Concurrent transmissions at different gateways interfere. All random exogenous arrays
    are generated before policy execution to enable paired comparisons.
    """
    def __init__(self,n=50,steps=1000,seed=1,scenario='low'):
        self.n=n; self.steps=steps; self.t=0; self.rng=np.random.default_rng(seed); r=self.rng
        self.pos=r.uniform(0,100,(n,2)); self.gpos=np.array([[20,20],[80,20],[50,80]])
        self.d=np.maximum(1,np.linalg.norm(self.pos[:,None]-self.gpos,axis=2)); self.initial=r.uniform(2,10,n)
        if scenario=='battery': self.initial[:max(1,n//4)]=r.uniform(.1,.5,max(1,n//4))
        self.b=self.initial.copy(); self.priority=r.integers(0,4,n); self.q=[deque() for _ in range(n)]; self.gq=[deque() for _ in range(3)]
        rate=np.full((steps,n),.35 if scenario=='low' else .7)
        if scenario=='burst': rate[(np.arange(steps)%100>=40)&(np.arange(steps)%100<60)]*=5
        self.arr=r.poisson(rate); self.fade=r.normal(0,2,(steps,n,3)); self.cap=np.full((steps,3),max(5,n//8),int)
        if scenario=='congestion': self.cap[steps//4:3*steps//4,0]=1
        self.generated=0; self.delivered=0; self.dropped=0; self.attempt=0; self.success=0; self.retries=0; self.delay=[]; self.ledger=np.zeros((n,6)); self.del_node=np.zeros(n); self.gen_node=np.zeros(n); self.dead=np.full(n,steps); self.last=np.zeros(n); self.lastg=np.zeros(3); self.lastsinr=np.full((n,3),20.); self.history=deque(maxlen=12); self.trace=[]; self.static=self.d.argmin(1); self.prev=self.static.copy(); self.last_reward=np.zeros(n)
    def observe(self):
        n=self.n; t=min(self.t,self.steps-1); q=np.array([len(x) for x in self.q]); g=np.array([len(x) for x in self.gq]); load=g/100
        x=np.zeros((n,3,16),np.float32)
        x[:,:,0]=self.b[:,None]/10; x[:,:,1]=self.last[:,None]/.01; x[:,:,2]=self.b[:,None]/self.initial[:,None]; x[:,:,3]=(self.b[:,None]<.5)
        x[:,:,4]=self.arr[t,:,None]/10; x[:,:,5]=q[:,None]/50; x[:,:,6]=self.priority[:,None]/3; x[:,:,7]=self.gen_node[:,None]/max(1,self.t+1)/10
        x[:,:,8]=np.clip(self.lastsinr/40,0,1); x[:,:,9]=self.d/150; x[:,:,10]=tx_energy(self.d)/.01; x[:,:,11]=(self.lastsinr>=10)
        x[:,:,12]=load; x[:,:,13]=self.lastg/100; x[:,:,14]=self.cap[t]/100; x[:,:,15]=np.arange(3)/2
        return np.clip(x,0,1)
    def window(self):
        x=self.observe(); self.history.append(x); a=[self.history[0]]*(12-len(self.history))+list(self.history); return np.stack(a,2).reshape(self.n*3,12,16)
    def target(self):
        x=self.observe(); b=x[:,:,0]; a=x[:,:,4]; c=x[:,:,12]; return np.stack([b,a,c,b<.05,a>.2,c>=.8],-1).reshape(-1,6).astype('float32')
    def step(self,gate,mode):
        t=self.t; n=self.n; before=self.b.copy(); delivered_before=self.del_node.copy(); energy=np.zeros((n,6)); alive=self.b>1e-5
        def debit(i,k,v):
            if self.b[i]+1e-12<v: return False
            self.b[i]-=v; energy[i,k]+=v; return True
        for i in range(n):
            a=int(self.arr[t,i]); self.generated+=a; self.gen_node[i]+=a
            if not alive[i]: self.dropped+=a; continue
            debit(i,5,2e-5); debit(i,0,a*2e-6); debit(i,3,a*1e-6)
            for _ in range(a):
                if len(self.q[i])<50: self.q[i].append((t,0))
                else: self.dropped+=1
            while self.q[i] and t-self.q[i][0][0]>[1,3,10,20][self.priority[i]]: self.q[i].popleft(); self.dropped+=1
        pending=[deque(sorted([i for i in range(n) if gate[i]==g and self.q[i] and mode[i]!=1 and alive[i]],key=lambda i:self.priority[i])) for g in range(3)]
        received=10**((10- (40.05+27*np.log10(self.d))+self.fade[t])/10)/1000
        self.lastg[:]=0
        for slot in range(max(map(len,pending),default=0)):
            active=[(g,p.popleft()) for g,p in enumerate(pending) if p]
            for g,i in active:
                power=.5 if mode[i]==2 else 1.; count=min(len(self.q[i]),4 if mode[i]==3 else 1); bits=1024*count-(count-1)*128
                retry=self.q[i][0][1]>0; cost=bits*50e-9+(float(tx_energy(self.d[i,g],bits))-bits*50e-9)*power
                if not debit(i,4 if retry else 1,cost): continue
                self.attempt+=1; self.retries+=int(retry)
                interference=sum(received[j,g]*(.5 if mode[j]==2 else 1.) for _,j in active if j!=i)
                sinr=10*np.log10(received[i,g]*power/(10**((-174+60-30)/10)+interference)); self.lastsinr[i,g]=sinr
                if sinr>=10 and len(self.gq[g])+count<=100:
                    self.success+=1; debit(i,2,64*50e-9)
                    for _ in range(count): self.gq[g].append((i,self.q[i].popleft()[0],slot))
                    self.lastg[g]+=count
                else:
                    born,k=self.q[i].popleft()
                    if k<2: self.q[i].appendleft((born,k+1))
                    else: self.dropped+=1
        for g in range(3):
            for k in range(min(len(self.gq[g]),self.cap[t,g])):
                i,born,slot=self.gq[g].popleft(); self.delivered+=1; self.del_node[i]+=1; self.delay.append((t-born)*100+min(99,2+slot*1.024+k*.5))
        self.ledger+=energy; self.last=energy.sum(1); self.dead[(self.b<=1e-5)&(self.dead==self.steps)]=t+1; self.prev=gate.copy(); self.t+=1
        self.last_reward=(self.del_node-delivered_before)-self.last*100-0.1*np.array([len(q) for q in self.q]); self.trace.append([self.t,self.b.mean()/10*100,self.delivered/max(1,self.generated)*100,*[len(q)/100 for q in self.gq]])
    def metrics(self):
        lifetime=np.sort(self.dead)[max(0,int(np.ceil(.2*self.n))-1)]; return dict(battery=self.b.mean()*10,battery_initial=100*self.b.sum()/self.initial.sum(),pdr=100*self.delivered/max(1,self.generated),delay=np.mean(self.delay) if self.delay else np.nan,throughput=self.delivered/(self.steps*.1),ssr=100*self.success/max(1,self.attempt),lifetime=lifetime,censored=int((self.b<=1e-5).sum()<np.ceil(.2*self.n)),epp=self.ledger.sum()/self.delivered if self.delivered else np.nan,fairness=fairness(self.del_node/np.maximum(1,self.gen_node)),energy_fairness=fairness(self.ledger.sum(1)/self.initial),retransmission=100*self.retries/max(1,self.attempt),generated=self.generated,delivered=self.delivered,dropped=self.dropped,pending=sum(map(len,self.q))+sum(map(len,self.gq)))

def choose(e,x,method,model=None,rl=None):
    n=e.n; now=x[:,-1].reshape(n,3,16); mode=np.zeros(n,int); energy=now[:,:,10]; link=now[:,:,8]; congestion=now[:,:,12]; b=now[:,:,0]; traffic=now[:,:,4]
    if method=='SGR': return e.static.copy(),mode
    if method=='EAR': return (energy/(b+.01)+(1-link)*.1).argmin(1),mode
    if method=='CAER': return (congestion+(1-link)*.1).argmin(1),mode
    if method=='QAR': return (congestion*.5+1-link).argmin(1),mode
    if method=='RLER':
        with torch.no_grad(): return rl(torch.tensor(now.reshape(n,48))).argmax(1).numpy(),mode
    with torch.no_grad(): p=model(torch.tensor(x)).numpy().reshape(n,3,6)
    if method!='no_battery': b=np.minimum(b,p[:,:,0])
    if method!='no_traffic': traffic=p[:,:,1]
    if method!='no_congestion': congestion=np.maximum(congestion,p[:,:,2])
    weights=np.array([[.1,.4,.1,.4],[.2,.4,.15,.25],[.35,.25,.2,.2],[.55,.1,.2,.15]])[e.priority]
    if method=='no_energy': weights[:,0]=0
    cost=weights[:,0,None]*energy*(1+traffic*5)/(b+.02)+weights[:,1,None]*(congestion+1-link)+weights[:,2,None]*congestion+weights[:,3,None]*(1-link)
    gate=cost.argmin(1); ix=np.arange(n)
    if method!='no_actions':
        mode[(e.priority>=2)&(b[ix,gate]<.05)&(now[ix,gate,5]<.1)]=1
        for i in range(n):
            if mode[i]==1 and e.q[i] and e.t-e.q[i][0][0]>=3: mode[i]=0
        mode[(mode==0)&(e.priority>=2)&(link[ix,gate]>.45)]=2
        mode[(mode==0)&(e.priority==3)&(now[ix,gate,5]>=.04)]=3
    return gate,mode
