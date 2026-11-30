import argparse
import json
import tempfile
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from model import get_model
from preprocess import prepare_data, extract_headline

ROOT=Path(__file__).resolve().parent

def load(weights):
    model=get_model(); model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)); model.eval(); return model


def predict(model, texts, batch_size=128):
    result=[]
    with torch.inference_mode():
        for i in range(0,len(texts),batch_size): result.extend(model.predict(texts[i:i+batch_size]))
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights', default=str(ROOT / 'results' / 'evaluated_model.pt')); p.add_argument('--rows',type=int,default=10000); p.add_argument('--demo',action='store_true'); a=p.parse_args()
    model=load(a.weights)
    if a.demo:
        examples=['/senate-committee-approves-new-spending-bill','/best-running-shoes-for-women','/coach-slams-officiating-after-teams-stunning-loss','/how-to-choose-a-mattress']
        texts=[extract_headline(x) for x in examples]
        for raw, label, score in zip(examples,model.predict(texts),model.decision_function(texts)):
            print(raw,'=>',label, f'(margin {score:+.3f})')
        return
    d = pd.read_csv(ROOT / 'results' / 'heldout_predictions.csv'); raw=['/'+x.replace(' ','-') for x in d.headline]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.csv'; pd.DataFrame({'url':raw}).to_csv(path,index=False)
        X,y=prepare_data(path); assert X==d.headline.tolist() and y==[]
        path=Path(tmp)/'edge.csv'; pd.DataFrame({'url':['/some-headline-2026','', '/','/word42-keep','/same','/same']}).to_csv(path,index=False)
        xx,yy=prepare_data(path); assert xx==['some headline','','','keep','same','same'] and yy==[]
        assert len(model.predict(xx))==6
    start=time.perf_counter(); pred=predict(model,X); elapsed=time.perf_counter()-start
    truth=d.label.map({0:'Fox News',1:'NBC'}).tolist()
    acc=float(np.mean(np.array(pred)==truth)); expected=d.prediction.map({0:'Fox News',1:'NBC'}).tolist()
    if Path(a.weights).name=='evaluated_model.pt': assert pred==expected
    long=(X*((a.rows+len(X)-1)//len(X)))[:a.rows]; start=time.perf_counter(); out=predict(model,long); sec=time.perf_counter()-start
    assert len(out)==a.rows and set(out)<= {'NBC','Fox News'}
    result={'checkpoint':Path(a.weights).name,'holdout_rows':len(X),'holdout_accuracy':acc,'holdout_seconds':elapsed,'benchmark_rows':a.rows,'benchmark_seconds':sec,'edge_cases_passed':True}
    if Path(a.weights).name!='evaluated_model.pt': result.pop('holdout_accuracy'); result['warning']='Full-data checkpoint; held-out rows were used in training.'
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
