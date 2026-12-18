#  Mariam Ahmed Mohamed 223102757
#  Toaa Khaled Khalil Kilany 223106085
#   Ali Emad Said 223102707
"""Section 2 consolidation and comparable selected-model benchmark."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from item_prediction import ItemModel, load_data, KEY

ROOT = Path(__file__).resolve().parents[2]
S = ROOT/'results'/'section2'
C2 = S/'case2'
C3 = S/'case3'
I2 = S/'item_based'/'case2'
OUT = S/'final_comparison'
OUT.mkdir(parents=True, exist_ok=True)

def read(folder, name):
    return pd.read_csv(folder/name)

def select(df):
    return df[df.Split.eq('Validation')].sort_values(['MAE','RMSE','K','Beta','Method']).iloc[0]

def normalize(df, model, stage):
    df = df.rename(columns={'TotalTestRatings':'TotalRatings'}).copy()
    df['Model']=model; df['Stage']=stage
    return df

def metrics(p, actual):
    ok=np.isfinite(p); err=p[ok]-actual[ok]
    return dict(TotalRatings=len(p), SuccessfulPredictions=int(ok.sum()), MAE=np.abs(err).mean() if ok.any() else np.nan, RMSE=np.sqrt(np.mean(err**2)) if ok.any() else np.nan, CoveragePercent=100*ok.mean())

def benchmark(train, data, selected, user_p, item_p):
    # Same sparse arithmetic, target rows only, same evaluation observations.
    # Measured stages exclude file I/O and evidence serialization for BOTH models.
    start=perf_counter(); model=ItemModel(train)
    raters={m: np.sort(g.UserID.to_numpy()) for m,g in train.groupby("MovieID")}
    build=perf_counter()-start
    actual=data.Rating.to_numpy(float)
    for kind, chosen, saved in [('UserCF',selected[0],user_p),('ItemCF',selected[1],item_p)]:
        beta=int(chosen.Beta); k=int(chosen.K)
        if kind=='UserCF':
            assert chosen.Method=='MeanCenteredCosine', 'Benchmark kernel implements mean-centered cosine only.'
            mask=model.mask.T.tocsr(); center=model.center.T.tocsr(); square=model.square.T.tocsr()
            entities=model.users; index=model.ui; targets=sorted(data.UserID.unique())
        else:
            mask=model.mask; center=model.center; square=model.square
            entities=model.movies; index=model.mi; targets=sorted(data.MovieID.unique())
        cache={}; eligible_pairs=0; start=perf_counter()
        for target in targets:
            j=index[target]; obs=mask[:,j]; v=center[:,j]
            n=(mask.T@obs).toarray().ravel().astype(int)
            num=(center.T@v).toarray().ravel()
            den=np.sqrt((mask.T@square[:,j]).toarray().ravel()*(square.T@obs).toarray().ravel())
            valid=(n>=2)&(den>0); valid[j]=False
            sim=np.full(len(entities),np.nan); np.divide(num,den,out=sim,where=valid)
            sim=np.clip(sim,-1,1); eligible_pairs+=int(valid.sum())
            if beta: sim*=np.minimum(n/beta,1.)
            cache[target]=sim
        sim_seconds=perf_counter()-start
        start=perf_counter(); p=[]
        for r in data.itertuples(index=False):
            if kind=='UserCF':
                scores=cache[r.UserID]; ids=raters[r.MovieID]
                ix=np.array([index[u] for u in ids],dtype=int)
                dev=np.array([model.profiles[u][r.MovieID]-model.means[u] for u in ids])
            else:
                scores=cache[r.MovieID]; hist=model.profiles[r.UserID]; ids=np.array(sorted(hist),dtype=int)
                ix=np.array([index[m] for m in ids],dtype=int)
                dev=np.array([hist[m]-model.means[r.UserID] for m in ids])
            weights=scores[ix]; ok=np.isfinite(weights)&(weights>0)
            ids,weights,dev=ids[ok],weights[ok],dev[ok]
            order=np.lexsort((ids,-weights))[:k]; w=weights[order]
            p.append(np.clip(model.means[r.UserID]+np.dot(w,dev[order])/w.sum(),1,5) if len(w) else np.nan)
        pred_seconds=perf_counter()-start; p=np.array(p)
        ref=data[KEY].merge(saved[KEY+['PredictedRating']],on=KEY,validate='one_to_one',how='left').PredictedRating.to_numpy()
        # Near-identical floating-point ties can change neighbor order across kernels.
        agree=np.isclose(p,ref,atol=1e-7,rtol=0,equal_nan=True)
        yield dict(Model=kind,Method=chosen.Method,Beta=beta,K=k,EvaluationRatings=len(data),TargetEntities=len(targets),CandidatePairEvaluations=len(targets)*(len(entities)-1),DefinedPairEvaluations=eligible_pairs,SharedBuildSeconds=build,SimilaritySeconds=sim_seconds,PredictionSeconds=pred_seconds,CacheScoreBytes=sum(v.nbytes for v in cache.values()),MatchingSavedPredictions=int(agree.sum()),BenchmarkMAE=metrics(p,actual)['MAE'],Note='Target-only directed pair slots; not full all-pairs cost. Shared build measured once; excludes I/O; one run.')

def main():
    u=read(C2,'discount_metrics.csv'); u['K']=10
    n=read(C3,'neighborhood_metrics.csv')
    i=read(I2,'item_discount_metrics.csv'); i['Method']='AdjustedCosine'
    allm=pd.concat([normalize(u,'UserCF','Discount sweep'),normalize(n,'UserCF','Neighborhood sweep'),normalize(i,'ItemCF','Discount sweep')],ignore_index=True)
    keys=['Split','Model','Method','Beta','K']
    for _,g in allm.groupby(keys):
        assert np.allclose(g[['MAE','RMSE','CoveragePercent']],g[['MAE','RMSE','CoveragePercent']].iloc[0],equal_nan=True), 'Conflicting duplicate configuration'
    allm=allm.drop_duplicates(keys)
    rows=[]; best=[]
    for (model,method),g in allm.groupby(['Model','Method']):
        base=g[(g.Beta==0)&(g.K==10)]
        chosen=select(g[g.Beta>0]); best.append(chosen)
        final=g[(g.Beta==chosen.Beta)&(g.K==chosen.K)]
        rows.extend([base.assign(Stage='Baseline'),final.assign(Stage='Selected')])
    comparison=pd.concat(rows,ignore_index=True)
    best=pd.DataFrame(best); bu=select(best[best.Model.eq('UserCF')]); bi=select(best[best.Model.eq('ItemCF')])
    up=read(C3,'neighborhood_predictions.csv'); dp=read(C2,'discount_predictions.csv'); dp['K']=10
    ip=read(I2,'item_discount_predictions.csv')
    def get(df,r):
        return df[(df.Beta==r.Beta)&(df.K==r.K)&(df.Method==r.Method if 'Method' in df else True)].copy()
    user=get(up,bu)
    if user.empty: user=get(dp,bu)
    item=get(ip,bi)
    pair=user[KEY+['ActualRating','PredictedRating']].merge(item[KEY+['ActualRating','PredictedRating']],on=KEY,how='outer',suffixes=('_User','_Item'),indicator=True,validate='one_to_one')
    assert pair['_merge'].eq('both').all() and np.allclose(pair.ActualRating_User,pair.ActualRating_Item)
    matched=[]
    for split,g in pair.groupby('Split'):
        common=g.dropna(subset=['PredictedRating_User','PredictedRating_Item'])
        for model,col in [('UserCF','PredictedRating_User'),('ItemCF','PredictedRating_Item')]:
            matched.append(dict(Split=split,Model=model,CommonPairs=len(common),**metrics(common[col].to_numpy(),common.ActualRating_User.to_numpy())))
    ur=read(C2,'replacement_summary.csv').assign(Model='UserCF',Population='30 target users').rename(columns={'ReplacementPercent':'MeanReplacementPercent'})
    ir=read(I2,'item_replacement_summary.csv').assign(Model='ItemCF',Method='AdjustedCosine',Population='20 selected target items')
    stability=pd.concat([ur,ir],ignore_index=True)
    train,data=load_data()
    costs=pd.DataFrame(benchmark(train,data,[bu,bi],user,item))
    if not costs.MatchingSavedPredictions.eq(len(data)).all():
        print('WARNING: benchmark kernel differs on some predictions; do not use it as exact original-model runtime without investigating ties.')
    outputs={'all_configurations.csv':allm,'four_method_comparison.csv':comparison,'validation_selected_configurations.csv':best,'selected_matched_metrics.csv':pd.DataFrame(matched),'neighbor_stability.csv':stability,'selected_model_cost.csv':costs}
    for name,df in outputs.items(): df.to_csv(OUT/name,index=False)
    test=comparison[comparison.Split.eq('Test')].copy()
    for col in ['MAE','RMSE','CoveragePercent']:
        ax=test.pivot(index='Method',columns='Stage',values=col).plot.bar(rot=15,figsize=(9,5),title=f'Section 2 test {col}')
        ax.set_ylabel(col); ax.figure.tight_layout(); ax.figure.savefig(OUT/f'{col}.png',dpi=160); plt.close(ax.figure)
    print('\nFOUR METHOD TEST COMPARISON\n',test[['Method','Stage','Beta','K','MAE','RMSE','CoveragePercent']].round(4).to_string(index=False))
    print('\nSELECTED MATCHED METRICS\n',pd.DataFrame(matched).round(4).to_string(index=False))
    print('\nCOMPARABLE BENCHMARK\n',costs.round(4).to_string(index=False))
    print('\nResults:',OUT,'\nSECTION 2 FINAL COMPARISON COMPLETED')

if __name__=='__main__': main()
