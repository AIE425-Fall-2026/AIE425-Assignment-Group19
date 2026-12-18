#  Mariam Ahmed Mohamed 223102757
#  Toaa Khaled Khalil Kilany 223106085
#   Ali Emad Said 223102707
"""Section 2 Part 2 Case 2: item significance weighting and matched evaluation."""
from time import perf_counter
import numpy as np
import pandas as pd
from item_prediction import ItemModel, load_data, load_user_baseline, generate, metrics, KEY, OUT, TOP_K

RESULTS = OUT.parent / 'case2'
BETAS = [0, 5, 10, 20, 40]


def rank_items(pairs, beta):
    g = pairs.copy()
    g['Beta'] = beta
    g['Similarity'] = g.AdjustedCosine if beta == 0 else g.AdjustedCosine * np.minimum(g.CommonRaters / beta, 1.0)
    g = g[np.isfinite(g.Similarity) & (g.Similarity > 0)].sort_values(
        ['TargetMovieID', 'Similarity', 'NeighborMovieID'], ascending=[True, False, True])
    g = g.groupby('TargetMovieID').head(TOP_K).copy()
    g['Rank'] = g.groupby('TargetMovieID').cumcount() + 1
    return g


def rank_experiment():
    pairs = pd.read_csv(OUT / 'all_item_similarities.csv', float_precision='round_trip')
    targets = pd.read_csv(OUT / 'target_items.csv')
    assert len(targets) == 20 and targets.MovieID.nunique() == 20
    assert not pairs.duplicated(['TargetMovieID', 'NeighborMovieID']).any()
    ranks = {b: rank_items(pairs, b) for b in BETAS}
    old = pd.read_csv(OUT / 'top10_item_neighbors.csv')
    cols = ['TargetMovieID', 'NeighborMovieID', 'Rank']
    pd.testing.assert_frame_equal(ranks[0][cols].sort_values(cols).reset_index(drop=True), old[cols].sort_values(cols).reset_index(drop=True), check_dtype=False)
    records = []
    for b in BETAS:
        for t in targets.itertuples(index=False):
            a = ranks[0][ranks[0].TargetMovieID == t.MovieID]
            z = ranks[b][ranks[b].TargetMovieID == t.MovieID]
            before, after = set(a.NeighborMovieID), set(z.NeighborMovieID)
            assert len(before) == len(after)  # positive discount does not change eligibility
            replaced = len(before - after)
            records.append(dict(Beta=b, MovieID=t.MovieID, PopularityGroup=t.PopularityGroup,
                BaselineNeighbors=len(before), DiscountedNeighbors=len(after), PreservedNeighbors=len(before & after),
                ReplacedNeighbors=replaced, ReplacementPercent=100*replaced/len(before) if before else np.nan,
                MeanCommonRaters=z.CommonRaters.mean(), MeanOriginalSimilarity=z.AdjustedCosine.mean(), MeanDiscountedSimilarity=z.Similarity.mean()))
    changes = pd.DataFrame(records)
    summary = changes.groupby(['Beta','PopularityGroup'],as_index=False).agg(
        TargetItems=('MovieID','size'), MeanReplacementPercent=('ReplacementPercent','mean'),
        MeanCommonRaters=('MeanCommonRaters','mean'), MeanSelectedNeighbors=('DiscountedNeighbors','mean'))
    return pd.concat(ranks.values(),ignore_index=True),changes,summary


def popularity_groups(train):
    # Use the same top 10% convention as Section 1, but training counts only.
    counts = train.groupby('MovieID').size().rename('TrainingRatingCount').reset_index()
    n = int(np.ceil(len(counts)*0.1))
    counts = counts.sort_values(['TrainingRatingCount','MovieID'],ascending=[False,True]).reset_index(drop=True)
    popular = set(counts.head(n).MovieID)
    infrequent = set(counts[~counts.MovieID.isin(popular)].sort_values(['TrainingRatingCount','MovieID']).head(n).MovieID)
    counts['PopularityGroup'] = np.where(counts.MovieID.isin(popular),'Popular',np.where(counts.MovieID.isin(infrequent),'Infrequent','Middle'))
    return counts


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    train,data = load_data()
    user,best_user = load_user_baseline(data)
    rankings,changes,rank_summary = rank_experiment()
    popularity = popularity_groups(train)
    start = perf_counter()
    model = ItemModel(train)
    build_seconds = perf_counter()-start
    start = perf_counter()
    for movie in sorted(data.MovieID.unique()):
        model.similarities(movie)
    similarity_seconds = perf_counter()-start
    predictions, evidence, runtime = [],[],[]
    for beta in BETAS:
        start = perf_counter()
        p,e = generate(model,data,beta,TOP_K)
        elapsed = perf_counter()-start
        assert p.UsedNeighbors.le(TOP_K).all() and p.UsedNeighbors.le(p.EligibleNeighbors).all()
        assert p.PredictedRating.isna().equals(p.UsedNeighbors.eq(0))
        assert p.PredictedRating.dropna().between(1,5).all()
        predictions.append(p); evidence.append(e)
        runtime.append(dict(Beta=beta,K=TOP_K,ModelBuildSeconds=build_seconds,SharedSimilaritySeconds=similarity_seconds,PredictionSeconds=elapsed,DistinctEvaluationMovies=len(model.cache)))
        print('Completed beta =',beta,flush=True)
    predictions = pd.concat(predictions,ignore_index=True)
    evidence = pd.concat(evidence,ignore_index=True)
    old = pd.read_csv(OUT/'item_rating_predictions.csv')
    cols = KEY+['ActualRating','PredictedRating','EligibleNeighbors','UsedNeighbors']
    pd.testing.assert_frame_equal(predictions[predictions.Beta.eq(0)][cols].sort_values(KEY).reset_index(drop=True),old[cols].sort_values(KEY).reset_index(drop=True),check_dtype=False,atol=1e-9,rtol=1e-9)
    print('Case 1 baseline verification passed.')
    records = [dict(Split=s,Beta=b,K=TOP_K,**metrics(g)) for (s,b),g in predictions.groupby(['Split','Beta'])]
    summary = pd.DataFrame(records)
    # Choose using validation only; zero included so an unhelpful discount need not be forced.
    chosen = summary[summary.Split.eq('Validation')].sort_values(['MAE','RMSE','Beta']).iloc[0]
    best_beta = int(chosen.Beta)
    best_discount = int(summary[(summary.Split.eq('Validation')) & (summary.Beta.gt(0))].sort_values(['MAE','RMSE','Beta']).iloc[0].Beta)
    pairs = predictions.merge(user,on=KEY+['ActualRating'],validate='many_to_one')
    assert len(pairs)==len(predictions)
    matched = []
    for (s,b),g in pairs.groupby(['Split','Beta']):
        common = g.dropna(subset=['PredictedRating','UserPrediction'])
        for name,col in [('ItemCF','PredictedRating'),('UserCF','UserPrediction')]:
            matched.append(dict(Split=s,Beta=b,Model=name,CommonPairs=len(common),**metrics(common,col)))
    matched = pd.DataFrame(matched)
    base = predictions[predictions.Beta.eq(0)][KEY+['ActualRating','PredictedRating']].rename(columns={'PredictedRating':'BaselinePrediction'})
    paired = predictions.merge(base,on=KEY+['ActualRating'],validate='many_to_one').merge(popularity,on='MovieID',validate='many_to_one')
    groups = []
    for (s,b,category),g in paired.groupby(['Split','Beta','PopularityGroup']):
        common = g.dropna(subset=['PredictedRating','BaselinePrediction'])
        a = metrics(common,'BaselinePrediction'); z = metrics(common)
        groups.append(dict(Split=s,Beta=b,PopularityGroup=category,DistinctMovies=g.MovieID.nunique(),**metrics(g),CommonPairs=len(common),BaselineMatchedMAE=a['MAE'],DiscountedMatchedMAE=z['MAE'],MatchedMAEImprovement=a['MAE']-z['MAE']))
    group_metrics = pd.DataFrame(groups)
    selection = pd.DataFrame([dict(SelectedBeta=best_beta,BestPositiveBeta=best_discount,K=TOP_K,ValidationMAE=chosen.MAE,ValidationRMSE=chosen.RMSE,Criterion='Minimum validation MAE; RMSE then smaller beta break ties')])
    final = summary[summary.Beta.eq(best_beta)].assign(Model='ItemCF',Method='AdjustedCosine')
    user_final = pd.DataFrame([dict(Split=s,Model='UserCF',Method=best_user.Method,Beta=best_user.Beta,K=best_user.K,**metrics(g,'UserPrediction')) for s,g in user.groupby('Split')])
    final = pd.concat([final,user_final],ignore_index=True)
    outputs = {'discounted_item_neighbors.csv':rankings,'item_neighbor_replacement.csv':changes,'item_replacement_summary.csv':rank_summary,'item_discount_predictions.csv':predictions,'item_discount_prediction_neighbors.csv':evidence,'item_discount_metrics.csv':summary,'item_discount_matched_metrics.csv':matched,'item_discount_popularity_metrics.csv':group_metrics,'item_popularity_groups.csv':popularity,'best_item_beta_validation.csv':selection,'selected_item_vs_user_metrics.csv':final,'item_discount_runtime.csv':pd.DataFrame(runtime)}
    for name,frame in outputs.items(): frame.to_csv(RESULTS/name,index=False)
    for title,frame in [('NEIGHBOR REPLACEMENT',rank_summary),('VALIDATION AND TEST METRICS',summary),('VALIDATION SELECTION',selection),('SELECTED ITEM VS USER CF',final),('MATCHED TEST PAIRS',matched[matched.Split.eq('Test') & matched.Beta.eq(best_beta)]),('POPULARITY EFFECT ON TEST',group_metrics[group_metrics.Split.eq('Test') & group_metrics.Beta.isin([0,best_discount])]),('RUNTIME',pd.DataFrame(runtime))]:
        print('\n--- '+title+' ---\n'+frame.round(4).to_string(index=False))
    print('Results saved to:',RESULTS)
    print('ITEM SIGNIFICANCE WEIGHTING COMPLETED')

if __name__=='__main__':
    main()
