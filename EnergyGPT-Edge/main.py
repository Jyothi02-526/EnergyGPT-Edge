import argparse, pathlib, random
import numpy as np, pandas as pd, torch
from torch import nn
from energygpt_edge.core import Environment,Predictor,DQN,choose
from scipy.stats import wilcoxon,t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def train(out,epochs,steps):
    data=[]
    for seed in range(10):
        e=Environment(30,steps,1000+seed,['low','burst','congestion','dense','battery'][seed%5]); xs=[]; ys=[]
        while e.t<e.steps-1:
            x=e.window(); g,m=choose(e,x,['SGR','EAR','CAER','QAR'][seed%4]); e.step(g,m); xs.append(x); ys.append(e.target())
        data.append((np.concatenate(xs),np.concatenate(ys)))
    def merge(ds): return tuple(torch.tensor(np.concatenate([d[i] for d in ds])) for i in range(2))
    x,y=merge(data[:7]); v,w=merge(data[7:9]); test,truth=merge(data[9:]); models=[]; logs=[]
    for fixed in [False,True]:
        model=Predictor(fixed); opt=torch.optim.AdamW(model.parameters(),lr=.001); best=float('inf'); stale=0
        def loss(p,y): return nn.functional.mse_loss(p[:,:3],y[:,:3])+nn.functional.binary_cross_entropy(p[:,3:],y[:,3:])
        for epoch in range(epochs):
            model.train()
            for ids in torch.randperm(len(x)).split(256):
                l=loss(model(x[ids]),y[ids]); opt.zero_grad(); l.backward(); opt.step()
            model.eval()
            with torch.no_grad(): val=float(loss(model(v),w))
            logs.append(dict(fixed=fixed,epoch=epoch+1,validation_loss=val))
            if val<best: best=val; state={k:z.clone() for k,z in model.state_dict().items()}; stale=0
            else: stale+=1
            if stale>=7: break
        model.load_state_dict(state); model.eval(); torch.save(state,out/f'predictor_{fixed}.pt'); models.append(model)
    pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
    with torch.no_grad(): p=models[0](test).numpy()
    pd.DataFrame(np.column_stack([truth.numpy(),p]),columns=[f'{s}_{i}' for s in ['actual','predicted'] for i in range(6)]).to_csv(out/'predictions.csv',index=False)
    return models

def train_rl(out,steps):
    model=DQN(); target=DQN(); target.load_state_dict(model.state_dict()); opt=torch.optim.Adam(model.parameters(),lr=.001); replay=[]; rng=np.random.default_rng(777)
    for episode in range(5):
        e=Environment(30,steps,2000+episode,['low','burst','congestion','dense','battery'][episode]); x=e.window()
        while e.t<e.steps:
            s=x[:,-1].reshape(e.n,48); g,_=choose(e,x,'RLER',rl=model); mask=rng.random(e.n)<max(.1,.8-episode*.15); g[mask]=rng.integers(0,3,mask.sum()); e.step(g,np.zeros(e.n,int)); nx=e.window(); ns=nx[:,-1].reshape(e.n,48)
            replay.extend(zip(s,g,e.last_reward,ns,np.full(e.n,e.t==e.steps))); replay=replay[-20000:]; x=nx
            if len(replay)>=64:
                batch=[replay[i] for i in rng.choice(len(replay),64,replace=False)]; a,b,c,d,f=map(np.array,zip(*batch)); q=model(torch.tensor(a)).gather(1,torch.tensor(b)[:,None]).squeeze(1)
                with torch.no_grad(): z=torch.tensor(c,dtype=torch.float32)+.95*target(torch.tensor(d)).max(1).values*torch.tensor(~f)
                loss=nn.functional.smooth_l1_loss(q,z); opt.zero_grad(); loss.backward(); opt.step()
            if e.t%20==0: target.load_state_dict(model.state_dict())
    model.eval(); torch.save(model.state_dict(),out/'dqn.pt'); return model

def run(args):
    torch.set_num_threads(1); torch.manual_seed(42); random.seed(42); out=pathlib.Path(args.output); out.mkdir(parents=True,exist_ok=True)
    sizes,steps,reps,epochs={'demo':([20],100,1,3),'standard':([50,100],1000,3,25),'full':([50,100,150,200],1000,10,50)}[args.mode]; steps=args.steps or steps
    models=train(out,epochs, min(steps,200)); rl=train_rl(out,min(steps,200)); rows=[]; traces=[]
    methods=['SGR','EAR','CAER','QAR','RLER','EnergyGPT-Edge']; variants=['no_battery','no_traffic','no_congestion','fixed_fusion','no_energy','no_feedback','no_actions']
    if args.mode=='full' or args.ablation: methods+=variants
    for n in sizes:
        for scenario in ['low','burst','congestion','dense','battery']:
            for seed in range(reps):
                for method in methods:
                    e=Environment(n,steps,3000+seed,scenario); first=None
                    while e.t<steps:
                        x=e.window()
                        if first is None: first=x.copy()
                        g,m=choose(e,first if method=='no_feedback' else x,method,models[int(method=='fixed_fusion')],rl); e.step(g,m)
                    row=dict(nodes=n,scenario=scenario,seed=seed,method=method,**e.metrics()); rows.append(row)
                    if seed==0: traces.extend([[n,scenario,method,*r] for r in e.trace])
                print(n,scenario,seed,flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'runs.csv',index=False); pd.DataFrame(traces,columns=['nodes','scenario','method','interval','battery','pdr','gateway0','gateway1','gateway2']).to_csv(out/'traces.csv',index=False)
    metrics=['battery','battery_initial','pdr','delay','throughput','ssr','lifetime','epp','fairness','energy_fairness','retransmission']; summary=df.groupby(['nodes','scenario','method'])[metrics].agg(['mean','std','count']); summary.to_csv(out/'summary.csv')
    stats=[]
    for (n,s),group in df.groupby(['nodes','scenario']):
        for metric in metrics:
            pivot=group.pivot(index='seed',columns='method',values=metric)
            for method in methods:
                if method=='EnergyGPT-Edge': continue
                d=(pivot['EnergyGPT-Edge']-pivot[method]).dropna().values
                if len(d)<2: continue
                from scipy.stats import rankdata
                nz=d[d!=0]; ranks=rankdata(abs(nz)); effect=float((ranks[nz>0].sum()-ranks[nz<0].sum())/ranks.sum()) if len(nz) else 0
                p=wilcoxon(d).pvalue if len(nz) else 1.; half=t.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d)); stats.append(dict(nodes=n,scenario=s,metric=metric,method=method,p=p,effect=effect,mean_difference=d.mean(),ci_low=d.mean()-half,ci_high=d.mean()+half))
    st=pd.DataFrame(stats)
    if len(st):
        order=np.argsort(st.p.values); adj=np.empty(len(st)); adj[order]=np.minimum(1,np.maximum.accumulate(st.p.values[order]*(len(st)-np.arange(len(st))))); st['holm_p']=adj
    st.to_csv(out/'statistics.csv',index=False)
    for metric in metrics:
        fig,ax=plt.subplots(figsize=(10,5)); a=df.groupby('method')[metric].agg(['mean','std']); ax.bar(a.index,a['mean'],yerr=a['std'].fillna(0)); ax.set_ylabel(metric); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=600); fig.savefig(out/f'{metric}.pdf'); plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['demo','standard','full'],default='demo'); p.add_argument('--output',default='outputs'); p.add_argument('--steps',type=int); p.add_argument('--ablation',action='store_true'); run(p.parse_args())
