#  Mariam Ahmed Mohamed 223102757
#  Toaa Khaled Khalil Kilany 223106085
#   Ali Emad Said 223102707
"""Section 2 Part 2: actual prediction evidence and consolidated comparison."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from item_prediction import load_data, load_user_baseline, KEY, OUT, metrics

ROOT = Path(__file__).resolve().parents[2]
C2 = OUT.parent / 'case2'
DEST = OUT.parent / 'analysis'
FIG = DEST / 'figures'
sys.path.insert(0, str(ROOT/'section2_neighborhood_cf'/'user_based'))
import prediction as pred


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train, data = load_data()
    baseline, best = load_user_baseline(data)
    beta = int(pd.read_csv(C2/'best_item_beta_validation.csv').SelectedBeta.iloc[0])
    p = pd.read_csv(C2/'item_discount_predictions.csv')
    ev = pd.read_csv(C2/'item_discount_prediction_neighbors.csv')
    pairs = p.merge(baseline,on=KEY+['ActualRating'],validate='many_to_one')
    pairs['ItemError'] = (pairs.ActualRating-pairs.PredictedRating).abs()
    pairs['UserError'] = (pairs.ActualRating-pairs.UserPrediction).abs()
    pairs['ErrorDifference'] = pairs.ItemError-pairs.UserError
    pairs['PredictionDifference'] = (pairs.PredictedRating-pairs.UserPrediction).abs()
    # Case 1: choose two examples in each direction, favor distinct users.
    g = pairs[(pairs.Split=='Test') & (pairs.Beta==0)].dropna(subset=['ErrorDifference'])
    cases = []
    for better, sub in [('ItemCF',g[g.ErrorDifference < -1e-10]),('UserCF',g[g.ErrorDifference > 1e-10])]:
        sub = sub.sort_values(['PredictionDifference','UserID','MovieID'],ascending=[False,True,True]).drop_duplicates('UserID').head(2).copy()
        sub['BetterModel'] = better
        cases.append(sub)
    examples = pd.concat(cases,ignore_index=True)
    profiles, means = pred.build_user_profiles(train)
    s = pd.read_csv(ROOT/'results'/'section2'/'case1'/'all_similarities.csv')
    method = str(best.Method); ub = int(best.Beta); uk = int(best.K)
    s['Similarity'] = s[method] * (np.minimum(s.CommonRatings/ub,1) if ub else 1)
    groups = {u:t[['NeighborUserID','Similarity']].copy() for u,t in s.groupby('TargetUserID')}
    overlap = s.set_index(['TargetUserID','NeighborUserID']).CommonRatings
    orig = s.set_index(['TargetUserID','NeighborUserID'])[method]
    details=[]; summaries=[]
    old_k=pred.TOP_K; pred.TOP_K=uk
    try:
        for ex in examples.itertuples(index=False):
            u,m=ex.UserID,ex.MovieID
            item = ev[(ev.Split=='Test') & (ev.Beta==0) & (ev.UserID==u) & (ev.MovieID==m)].sort_values('Rank')
            neighbors,_=pred.select_eligible_neighbors(u,m,method,groups,profiles)
            val,used=pred.predict_rating(u,m,neighbors,profiles,means,method)
            assert np.isclose(val,ex.UserPrediction,atol=1e-9,rtol=1e-9)
            for row in item.itertuples(index=False):
                details.append(dict(UserID=u,MovieID=m,Model='ItemCF',Rank=row.Rank,NeighborID=row.NeighborMovieID,Rating=row.NeighborRating,CenteringMean=means[u],OriginalSimilarity=row.OriginalSimilarity,Weight=row.Similarity,Overlap=row.CommonRaters,Contribution=row.Similarity*(row.NeighborRating-means[u])))
            for rank,row in enumerate(neighbors.itertuples(index=False),1):
                n=row.NeighborUserID; rating=profiles[n][m]; center=0 if method=='RawCosine' else means[n]
                details.append(dict(UserID=u,MovieID=m,Model='UserCF',Rank=rank,NeighborID=n,Rating=rating,CenteringMean=center,OriginalSimilarity=orig.loc[(u,n)],Weight=row.Similarity,Overlap=overlap.loc[(u,n)],Contribution=row.Similarity*(rating-center)))
            assert len(item)>0
            item_value=np.clip(means[u]+sum(item.Similarity*(item.NeighborRating-means[u]))/sum(item.Similarity.abs()),1,5)
            assert np.isclose(item_value,ex.PredictedRating,atol=1e-9,rtol=1e-9)
    finally:
        pred.TOP_K=old_k
    detail=pd.DataFrame(details)
    for (u,m,model),g in detail.groupby(['UserID','MovieID','Model']):
        summaries.append(dict(UserID=u,MovieID=m,Model=model,Neighbors=len(g),TargetMean=means[u],MeanOverlap=g.Overlap.mean(),MeanNeighborRating=g.Rating.mean(),WeightedDeviation=g.Contribution.sum()/g.Weight.abs().sum(),WeightSum=g.Weight.abs().sum()))
    evidence_summary=pd.DataFrame(summaries)
    # Consolidated comparison uses validation-selected configurations.
    final=pd.read_csv(C2/'selected_item_vs_user_metrics.csv')
    item_base=pd.read_csv(OUT/'item_prediction_metrics.csv')
    item_base=item_base[item_base.Model=='ItemCF'].assign(Stage='Item baseline')
    final=final.assign(Stage=np.where(final.Model=='ItemCF','Item selected','User selected'))
    consolidated=pd.concat([item_base,final],ignore_index=True)
    test=pairs[(pairs.Split=='Test') & (pairs.Beta==beta)].copy()
    common=test.dropna(subset=['PredictedRating','UserPrediction'])
    matched=pd.DataFrame([dict(Model=name,CommonPairs=len(common),**metrics(common,col)) for name,col in [('ItemCF','PredictedRating'),('UserCF','UserPrediction')]])
    for name,df in {'item_user_detailed_examples.csv':examples,'item_user_neighbor_evidence.csv':detail,'item_user_evidence_summary.csv':evidence_summary,'section2_consolidated_metrics.csv':consolidated,'section2_selected_matched_metrics.csv':matched}.items():
        df.to_csv(DEST/name,index=False)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(FIG/name,dpi=180); plt.close(fig)
    dm=pd.read_csv(C2/'item_discount_metrics.csv')
    for col in ['MAE','RMSE','CoveragePercent']:
        fig,ax=plt.subplots()
        for split,g in dm.groupby('Split'):
            g=g.sort_values('Beta'); ax.plot(g.Beta,g[col],marker='o',label=split)
        ax.set(xlabel='Beta',ylabel=col,title='Item CF: '+col); ax.legend(); ax.grid(alpha=.25); save(fig,'item_'+col+'.png')
    rs=pd.read_csv(C2/'item_replacement_summary.csv')
    for col in ['MeanReplacementPercent','MeanCommonRaters']:
        fig,ax=plt.subplots()
        for name,g in rs.groupby('PopularityGroup'):
            g=g.sort_values('Beta'); ax.plot(g.Beta,g[col],marker='o',label=name)
        ax.set(xlabel='Beta',ylabel=col,title='Item neighbor evidence'); ax.legend(); save(fig,col+'.png')
    pop=pd.read_csv(C2/'item_discount_popularity_metrics.csv'); pop=pop[(pop.Split=='Test') & pop.Beta.isin([0,beta])]
    fig,ax=plt.subplots(); pop.pivot(index='PopularityGroup',columns='Beta',values='MAE').plot.bar(ax=ax,rot=0); ax.set(ylabel='MAE',title='Test MAE by training popularity'); save(fig,'popularity_MAE.png')
    for col in ['MAE','RMSE','CoveragePercent']:
        fig,ax=plt.subplots(); consolidated[consolidated.Split=='Test'].set_index('Stage')[col].plot.bar(ax=ax,rot=0); ax.set(ylabel=col,title='Section 2 test comparison'); save(fig,'comparison_'+col+'.png')
    fig,ax=plt.subplots(); examples.assign(Pair=examples.UserID.astype(str)+' / '+examples.MovieID.astype(str)).set_index('Pair')[['ActualRating','PredictedRating','UserPrediction']].plot.bar(ax=ax,rot=15); ax.set(ylabel='Rating',title='Individual prediction differences'); save(fig,'prediction_examples.png')
    print('\n--- DETAILED EXAMPLES ---\n',examples.round(4).to_string(index=False))
    print('\n--- ACTUAL NEIGHBOR EVIDENCE ---\n',evidence_summary.round(4).to_string(index=False))
    print('\n--- CONSOLIDATED SECTION 2 ---\n',consolidated.round(4).to_string(index=False))
    print('\n--- SELECTED MATCHED TEST PAIRS ---\n',matched.round(4).to_string(index=False))
    print('Results:',DEST,'\nFigures:',len(list(FIG.glob('*.png'))))
    print('ITEM DETAILED ANALYSIS COMPLETED')

if __name__=='__main__': main()
