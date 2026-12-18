#  Mariam Ahmed Mohamed 223102757
#  Toaa Khaled Khalil Kilany 223106085
#   Ali Emad Said 223102707
"""Section 2 Part 2: adjusted cosine prediction on common evaluation pairs."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'dataset' / 'processed'
CASE3 = ROOT / 'results' / 'section2' / 'case3'
OUT = ROOT / 'results' / 'section2' / 'item_based' / 'case1'
KEY = ['Split', 'UserID', 'MovieID']
TOP_K = 10
MIN_COMMON = 2

class ItemModel:
    """Sparse products implement the adjusted cosine formula on co-raters only."""
    def __init__(self, train):
        assert not train.duplicated(['UserID','MovieID']).any()
        self.users = np.sort(train.UserID.unique())
        self.movies = np.sort(train.MovieID.unique())
        self.ui = {u:i for i,u in enumerate(self.users)}
        self.mi = {m:i for i,m in enumerate(self.movies)}
        self.means = train.groupby('UserID').Rating.mean().to_dict()
        self.profiles = {u: dict(zip(g.MovieID,g.Rating)) for u,g in train.groupby('UserID')}
        r = train.UserID.map(self.ui).to_numpy()
        c = train.MovieID.map(self.mi).to_numpy()
        v = train.Rating.to_numpy(float)-train.UserID.map(self.means).to_numpy(float)
        shape = (len(self.users),len(self.movies))
        self.mask = csr_matrix((np.ones(len(v)),(r,c)),shape=shape)
        self.center = csr_matrix((v,(r,c)),shape=shape)
        self.square = self.center.power(2)
        self.cache = {}
    def similarities(self, movie):
        if movie not in self.cache:
            j = self.mi[movie]
            observed = self.mask[:,j]
            centered = self.center[:,j]
            overlap = (self.mask.T @ observed).toarray().ravel().astype(int)
            numerator = (self.center.T @ centered).toarray().ravel()
            norm_i_sq = (self.mask.T @ self.square[:,j]).toarray().ravel()
            norm_j_sq = (self.square.T @ observed).toarray().ravel()
            denominator = np.sqrt(norm_i_sq * norm_j_sq)
            sim = np.full(len(self.movies),np.nan)
            valid = (overlap >= MIN_COMMON) & (denominator > 0)
            np.divide(numerator,denominator,out=sim,where=valid)
            sim = np.clip(sim,-1,1)
            sim[j] = np.nan
            self.cache[movie] = (sim,overlap)
        return self.cache[movie]
    def predict(self, user, movie, beta=0, k=TOP_K):
        sim, overlap = self.similarities(movie)
        history = self.profiles[user]
        ids = np.array(sorted(history),dtype=int)
        idx = np.array([self.mi[m] for m in ids])
        scores = sim[idx].copy()
        if beta > 0:
            scores *= np.minimum(overlap[idx]/beta,1.0)
        valid = np.isfinite(scores) & (scores > 0) & (ids != movie)
        ids, idx, scores = ids[valid], idx[valid], scores[valid]
        order = np.lexsort((ids,-scores))[:k]
        chosen, weights = ids[order], scores[order]
        eligible = len(ids)
        evidence = [(int(m),float(s),int(overlap[j]),float(history[m]),float(sim[j])) for m,s,j in zip(chosen,weights,idx[order])]
        if not len(chosen):
            return np.nan, eligible, evidence
        deviations = np.array([history[m]-self.means[user] for m in chosen])
        prediction = self.means[user] + np.sum(weights*deviations)/np.sum(np.abs(weights))
        return float(np.clip(prediction,1,5)),eligible,evidence

def load_data():
    train = pd.read_csv(DATA/'train.csv')
    targets = pd.read_csv(DATA/'target_users.csv')
    validation = pd.read_csv(DATA/'validation.csv')
    validation = validation[validation.UserID.isin(targets.UserID)].copy()
    test = pd.read_csv(DATA/'target_test.csv')
    assert targets.UserID.nunique() == len(targets) == 30
    assert set(test.UserID) == set(targets.UserID)
    assert set(validation.UserID).issubset(set(targets.UserID))
    data = pd.concat([validation.assign(Split='Validation'),test.assign(Split='Test')],ignore_index=True)
    assert not data.duplicated(KEY).any()
    assert not data.merge(train,on=['UserID','MovieID']).shape[0]
    return train,data

def generate(model,data,beta=0,k=TOP_K):
    rows,evidence_rows = [],[]
    for row in data.itertuples(index=False):
        value,eligible,evidence = model.predict(row.UserID,row.MovieID,beta,k)
        base = dict(Split=row.Split,UserID=row.UserID,MovieID=row.MovieID,Beta=beta,K=k)
        rows.append(dict(**base,ActualRating=row.Rating,PredictedRating=value,EligibleNeighbors=eligible,UsedNeighbors=len(evidence)))
        for rank,(movie,weight,n,rating,original) in enumerate(evidence,1):
            evidence_rows.append(dict(**base,Rank=rank,NeighborMovieID=movie,Similarity=weight,CommonRaters=n,NeighborRating=rating,OriginalSimilarity=original))
    return pd.DataFrame(rows),pd.DataFrame(evidence_rows)

def metrics(data,column='PredictedRating'):
    valid = data.dropna(subset=[column])
    error = valid.ActualRating-valid[column]
    return dict(TotalRatings=len(data),SuccessfulPredictions=len(valid),MissingPredictions=len(data)-len(valid),MAE=error.abs().mean(),RMSE=np.sqrt((error**2).mean()),CoveragePercent=100*len(valid)/len(data) if len(data) else np.nan)

def load_user_baseline(data):
    previous = pd.read_csv(CASE3/'neighborhood_predictions.csv')
    summary = pd.read_csv(CASE3/'neighborhood_metrics.csv')
    best = summary[summary.Split.eq('Validation')].sort_values(['MAE','RMSE','K','Method']).iloc[0]
    previous = previous[(previous.Method==best.Method)&(previous.Beta==best.Beta)&(previous.K==best.K)].copy()
    previous = previous[KEY+['ActualRating','PredictedRating']].rename(columns={'PredictedRating':'UserPrediction'})
    assert not previous.duplicated(KEY).any()
    check = data.merge(previous,on=KEY,how='outer',indicator=True,validate='one_to_one')
    assert check['_merge'].eq('both').all() and np.allclose(check.Rating,check.ActualRating)
    print(f'User baseline: {best.Method}, beta={best.Beta}, k={best.K}')
    return previous,best

def compare(predictions,baseline,best):
    pairs = predictions.merge(baseline,on=KEY+['ActualRating'],validate='one_to_one')
    assert len(pairs)==len(predictions)
    pairs['ItemAbsoluteError'] = (pairs.ActualRating-pairs.PredictedRating).abs()
    pairs['UserAbsoluteError'] = (pairs.ActualRating-pairs.UserPrediction).abs()
    pairs['PredictionDifference'] = (pairs.PredictedRating-pairs.UserPrediction).abs()
    pairs['ErrorDifference'] = pairs.ItemAbsoluteError-pairs.UserAbsoluteError
    records,matched = [],[]
    for split,g in pairs.groupby('Split'):
        for name,column in [('ItemCF','PredictedRating'),('UserCF','UserPrediction')]:
            records.append(dict(Split=split,Model=name,Method='AdjustedCosine' if name=='ItemCF' else best.Method,Beta=0 if name=='ItemCF' else best.Beta,K=TOP_K if name=='ItemCF' else best.K,**metrics(g,column)))
        common=g.dropna(subset=['PredictedRating','UserPrediction'])
        for name,column in [('ItemCF','PredictedRating'),('UserCF','UserPrediction')]:
            matched.append(dict(Split=split,Model=name,CommonPairs=len(common),**metrics(common,column)))
    return pairs,pd.DataFrame(records),pd.DataFrame(matched)

def verify_rankings(model):
    old=pd.read_csv(OUT/'all_item_similarities.csv')
    for movie,g in old.groupby('TargetMovieID'):
        scores,counts=model.similarities(movie)
        idx=[model.mi[m] for m in g.NeighborMovieID]
        assert np.array_equal(counts[idx],g.CommonRaters.to_numpy())
        assert np.allclose(scores[idx],g.AdjustedCosine.to_numpy(),equal_nan=True,atol=1e-10,rtol=1e-10)
    print('Adjusted cosine ranking cross-check passed.')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train,data=load_data()
    baseline,best=load_user_baseline(data)
    model=ItemModel(train)
    verify_rankings(model)
    # Start with an empty cache so the measured baseline includes on-demand similarities.
    model.cache.clear()
    start=perf_counter()
    predictions,evidence=generate(model,data)
    elapsed=perf_counter()-start
    assert predictions.UsedNeighbors.le(TOP_K).all()
    assert predictions.UsedNeighbors.le(predictions.EligibleNeighbors).all()
    assert predictions.PredictedRating.dropna().between(1,5).all()
    assert predictions.PredictedRating.isna().equals(predictions.UsedNeighbors.eq(0))
    pairs,summary,matched=compare(predictions,baseline,best)
    examples=pairs[pairs.Split.eq('Test')].dropna(subset=['PredictionDifference']).sort_values(['PredictionDifference','UserID','MovieID'],ascending=[False,True,True]).head(10)
    runtime=pd.DataFrame([dict(Beta=0,K=TOP_K,EvaluationSeconds=elapsed,DistinctEvaluationMovies=len(model.cache),EvaluationRatings=len(data))])
    outputs={'item_rating_predictions.csv':predictions,'item_prediction_neighbors.csv':evidence,'item_vs_user_predictions.csv':pairs,'item_prediction_metrics.csv':summary,'item_matched_pair_metrics.csv':matched,'item_prediction_difference_examples.csv':examples,'item_prediction_runtime.csv':runtime}
    for name,frame in outputs.items(): frame.to_csv(OUT/name,index=False)
    print('\n--- EVALUATION SUMMARY ---\n',summary.round(4).to_string(index=False))
    print('\n--- MATCHED PAIR METRICS ---\n',matched.round(4).to_string(index=False))
    print('\n--- LARGEST TEST PREDICTION DIFFERENCES ---\n',examples.round(4).to_string(index=False))
    print('\nEvaluation runtime (includes on-demand similarity):',round(elapsed,4))
    print('Results saved to:',OUT)
    print('ITEM-BASED PREDICTION COMPLETED')

if __name__=='__main__': main()
