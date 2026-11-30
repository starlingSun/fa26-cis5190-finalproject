"""Tune on validation, refit on development data, then measure held-out accuracy."""
import argparse
import json
from os import path
from pyexpat import model
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from preprocess import extract_headline, get_label
from model import Model, transforms, style_features

ROOT = Path(__file__).resolve().parent


def load_data(paths):
    frames = []
    for path in paths:
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        d['headline'] = d.url.map(extract_headline)
        d['label'] = d.url.map(get_label)
        d['origin'] = Path(path).name
        frames.append(d[['url', 'headline', 'label', 'origin']])
    d = pd.concat(frames, ignore_index=True)
    n_raw = len(d)
    d = d[d.label.notna() & d.headline.ne('')].copy()
    n_valid = len(d)
    conflicts = d.groupby('headline').label.nunique()
    d = d[~d.headline.isin(conflicts[conflicts > 1].index)]
    n_conflict = n_valid - len(d)
    d = d.drop_duplicates('headline').reset_index(drop=True)
    d['label'] = d.label.astype(int)
    return d, dict(raw=n_raw, invalid_or_empty=n_raw-n_valid, conflicting_rows=n_conflict,
                   duplicate_rows=n_valid-n_conflict-len(d), clean=len(d),
                   class_counts={str(k): int(v) for k,v in d.label.value_counts().items()})


def fit_view(X, y, idx, C, nb):
    z = X[idx]
    r = np.ones(z.shape[1])
    if nb:
        pos = np.asarray(z[y[idx] == 1].sum(axis=0)).ravel()
        neg = np.asarray(z[y[idx] == 0].sum(axis=0)).ravel()
        r = np.log((pos+1)/(sum(y[idx]==1)+1)) - np.log((neg+1)/(sum(y[idx]==0)+1))
    m = LinearSVC(C=C, dual=True, random_state=42, max_iter=4000)
    m.fit(z.multiply(r).tocsr(), y[idx])
    return m.coef_[0]*r, float(m.intercept_[0])


def fit_parts(X, style, y, idx, configs):
    parts = [fit_view(X[i], y, idx, *cfg) for i,cfg in enumerate(configs)]
    scaler = StandardScaler().fit(style[idx])
    m = LogisticRegression(C=1, max_iter=1000).fit(scaler.transform(style[idx]), y[idx])
    c = m.coef_[0]/scaler.scale_
    return parts+[(c, float(m.intercept_[0]-c.dot(scaler.mean_)))]


def scores(parts, X, style, idx):
    return np.column_stack([X[i][idx].dot(c)+b for i,(c,b) in enumerate(parts[:3])] +
                           [style[idx].dot(parts[3][0])+parts[3][1]])


def neural_baseline(text, y, tr, val, fit, test):
    """Local surrogate only: a small one-hidden-layer MLP on hashed word counts."""
    v = HashingVectorizer(n_features=2048, alternate_sign=False, norm='l2')
    x = torch.tensor(v.transform(text).toarray(), dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.long)
    def run(idx, eval_idx, epochs):
        torch.manual_seed(42)
        net = torch.nn.Sequential(torch.nn.Linear(2048, 64), torch.nn.ReLU(),
                                  torch.nn.Linear(64, 2))
        opt = torch.optim.Adam(net.parameters(), lr=.002, weight_decay=.0001)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(42)
        for _ in range(epochs):
            for batch in torch.tensor(idx)[torch.randperm(len(idx), generator=gen)].split(128):
                opt.zero_grad(); loss = loss_fn(net(x[batch]), target[batch]); loss.backward(); opt.step()
        with torch.no_grad():
            return float((net(x[eval_idx]).argmax(1) == target[eval_idx]).float().mean())
    return dict(model='Local neural baseline', validation=run(tr,val,12), test=run(fit,test,12))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--starter', default=str(ROOT / 'data' / 'url_train.csv'))
    p.add_argument('--extra', nargs='*', default=[str(ROOT / 'data' / 'extra_links.csv')])
    p.add_argument('--out', default=str(ROOT / 'results'))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data, stats = load_data([a.starter]+a.extra)
    y = data.label.to_numpy(); text = data.headline.tolist()
    starter = np.flatnonzero(data.origin.eq(Path(a.starter).name))
    extra = np.flatnonzero(~data.origin.eq(Path(a.starter).name))
    dev, test = train_test_split(starter, test_size=.2, random_state=42, stratify=y[starter])
    tr, val = train_test_split(dev, test_size=.25, random_state=42, stratify=y[dev])
    tr = np.r_[tr,extra]
    X = [v.transform(text).tocsr() for v in transforms()]; s = style_features(text)
    configs = []
    grid = [[(.05,True),(.2,True),(1,True),(4,True),(.1,False),(1,False),(4,False)],
            [(.1,False),(1,False),(4,False),(16,False)],
            [(.1,False),(1,False),(4,False),(16,False)]]
    search = []
    for i, options in enumerate(grid):
        best = (-1,None)
        for C, nb in options:
            c,b=fit_view(X[i],y,tr,C,nb)
            acc=accuracy_score(y[val],X[i][val].dot(c)+b>=0)
            search.append(dict(view=i,C=C,nb=nb,validation=float(acc)))
            if acc>best[0]: best=(acc,(C,nb))
        configs.append(best[1]); print('view',i,best,flush=True)
    parts=fit_parts(X,s,y,tr,configs)
    v=scores(parts,X,s,val)
    scale=np.maximum(v.std(axis=0),1e-6)
    best=(-1,None,None)
    for w0 in (0,.25,.5,.75,1):
        for w1 in (0,.25,.5,.75,1):
            for w2 in (0,.25,.5,.75,1):
                for w3 in (0,.15,.3,.45,.6,1):
                    w=np.array([w0,w1,w2,w3]); total=w.sum()
                    if total==0: continue
                    w=w/total/scale; z=v.dot(w)
                    for threshold in (-.15,-.075,0,.075,.15):
                        acc=np.mean((z>=threshold)==y[val])
                        if acc>best[0]: best=(acc,w.copy(),threshold)
    print('blend',best,flush=True)
    fit=np.r_[tr,val]; parts=fit_parts(X,s,y,fit,configs)
    t=scores(parts,X,s,test); w=best[1]; threshold=best[2]
    majority=int(np.bincount(y[fit]).argmax())
    names=['Word n-grams','Character n-grams','Within-word character n-grams','Style only']
    results=[dict(model='Majority class',validation=float(np.mean(y[val]==majority)),test=float(np.mean(y[test]==majority)))]
    results.append(neural_baseline(text,y,tr,val,fit,test))
    for i,name in enumerate(names):
        results.append(dict(model=name,validation=float(accuracy_score(y[val],v[:,i]>=0)),test=float(accuracy_score(y[test],t[:,i]>=0))))
    pred=(t.dot(w)>=threshold).astype(int)
    results.append(dict(model='Selected blend',validation=float(best[0]),test=float(accuracy_score(y[test],pred))))
    result=dict(dataset=stats,split=dict(train=len(tr),validation=len(val),test=len(test)),
                configs=configs,blend=w.tolist(),threshold=threshold,results=results,
                confusion_matrix=confusion_matrix(y[test],pred,labels=[0,1]).tolist(),
                classification_report=classification_report(y[test],pred,labels=[0,1],output_dict=True),grid=search)
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k not in ('grid','classification_report')},indent=2),flush=True)
    data['split']='train'; data.loc[val,'split']='validation'; data.loc[test,'split']='test'
    data.to_csv(ROOT / 'data' / 'dataset.csv', index=False)
    held=data.iloc[test].copy(); held['prediction']=pred; held['margin']=t.dot(w)-threshold; held.to_csv(out/'heldout_predictions.csv',index=False)
    def save_model(parts, name):
        model=Model()
        with torch.no_grad():
            for i,(c,b) in enumerate(parts[:3]):
                model.coef[i].copy_(torch.tensor(c,dtype=torch.float32)); model.intercept[i]=b
            model.style_coef.copy_(torch.tensor(parts[3][0],dtype=torch.float32)); model.intercept[3]=parts[3][1]
            model.blend.copy_(torch.tensor(w,dtype=torch.float32)); model.threshold.fill_(threshold)
        path = ROOT / name if name == 'model.pt' else out / name
        torch.save(model.state_dict(), path)
    save_model(parts,'evaluated_model.pt')
    # Once the protocol and settings are frozen, use all labeled rows for deployment.
    # Do not report a held-out score for these refitted weights.
    save_model(fit_parts(X,s,y,np.arange(len(y)),configs),'model.pt')

if __name__=='__main__': main()
