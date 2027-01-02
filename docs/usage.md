# hajimu_ml の仕様と使用例

`エラー情報 / error_info()` はエラーがなければ `[]`、あれば
`["hajimu_ml", 種別, コード, 説明]` を返します。種別は "operation"、個別コードのない場合は空文字列です。
通常のAPIを次に呼び出す前に取得してください。`last_error()` と同様、照会だけではエラーは消えません。

[READMEに戻る](../README.md)

## 決定木と森林 / Trees and forests

|日本語|English|目的 / Task|
|---|---|---|
|決定木学習|tree_fit(X,y,depth)|多クラス分類 / classification|
|回帰木学習|regression_tree_fit(X,y,depth)|回帰 / regression|
|ランダムフォレスト学習|random_forest_fit(X,y,trees,depth,seed)|多クラス分類 / classification|
|回帰森林学習|regression_forest_fit(X,y,trees,depth,seed)|回帰 / regression|

数値の特徴量と目的変数を2行以上渡し、予測には一括予測 / predict_batch(model,X) を使います。
分類はジニ不純度、回帰は二乗誤差で分割します。標準化なし。分類確率は返しません。
Trees search distinct numeric thresholds using Gini impurity or squared error, with minimum
leaf size 1. Equal-gain candidates favor the first encountered. Zero gain splits are allowed
for interactions. Forests bootstrap n rows per tree, sample floor(sqrt(d)) features per node,
and return majority class (smallest label breaks ties) or mean regression prediction.
Depth 1..32, trees 1..256, integer seed 0..2147483647, d <= 1024. Training budget:
n * d * depth * trees <= 100000000; at most 2000000 serialized parameter values.

## 交差検証 / Cross-validation

交差検証 / cross_validate(X,y,folds,seed,spec) は
`[行ごとの分割番号,元の行順の検証予測,分割ごとのスコア,全行スコア]` を返します。
分類は層化した正解率、回帰はシャッフル分割の RMSE。各行の予測にはその行を学習に使いません。
Returns [zero-based fold IDs, out-of-fold predictions, fold scores, pooled score].
Pooled accuracy or RMSE is calculated across all held-out rows, not the mean of fold scores.
Use 2..50 folds, at least one validation row and two training rows per fold. The work budget
includes all folds. Classification stratifies numeric labels; regression shuffles. Not intended
for temporal or grouped splits. Logistic training needs both classes in every training fold.

- 分類 / classification: `["tree",depth]`, `["forest",trees,depth]`, `["logistic",steps,rate]`
- 回帰 / regression: `["regtree",depth]`, `["regforest",trees,depth]`, `["ridge",lambda]`

Ridge and logistic scaling is fitted within each fold. Do not fit PCA on the full dataset
before CV. PCA is not part of the automatic CV pipeline. Refit the chosen model separately.

```jp
取り込む "./hajimu_ml.hjp" として M
変数 x = [[0],[1],[2],[3],[10],[11],[12],[13]]
変数 y = [0,0,0,0,1,1,1,1]
変数 cv = M["交差検証"](x,y,4,9,["forest",31,4])
表示(cv[3])
変数 forest = M["random_forest_fit"](x,y,31,4,9)
表示(M["モデル保存"](forest,"forest.model"))
表示(M["一括予測"](M["load_model"]("forest.model"),[[1],[11]]))
```

## 主成分分析 / PCA

主成分分析 / pca_fit(X,k) は訓練時の列平均を引き、共分散の主軸を求めます。
主成分変換 / pca_transform(model,X) は k 列へ射影、主成分逆変換 /
pca_inverse_transform(model,Z) は元の列数へ近似復元します。寄与率 /
pca_explained_variance_ratio(model) は選択した各成分の全分散に対する割合です。
Fit only on training rows. Centered, unscaled covariance PCA uses symmetric Jacobi rotations.
Axes are ordered by decreasing variance. Ratios are not cumulative; truncation can lose information.
Requires n >= 2, d <= 128, 1 <= k <= min(d,n-1) and nonzero total variance.

```jp
取り込む "./hajimu_ml.hjp" として M
変数 pc = M["主成分分析"]([[0,0],[1,2],[2,4]],1)
表示(M["寄与率"](pc))
表示(M["save_model"](pc,"pca.model"))
変数 z = M["pca_transform"](M["モデル読込"]("pca.model"),[[3,6]])
表示(M["主成分逆変換"](pc,z))
```

## 学習から評価まで / Training workflow

### モデル保存と追加手法 / Persistence and clustering

モデル保存 / save_model(model,path) は一時ファイルに書き、成功時に置換して真を返します。
モデル読込 / load_model(path) は検証済みの配列を返します。失敗時は直後に エラー / last_error を確認します。
Save and restore linear_fit, ridge_fit, logistic_fit, centroid_fit, kmeans_fit, all four tree
estimators and PCA. CV returns evaluation arrays, not a trained model.
The versioned text format starts with `hajimu-ml 1`, then a type tag and three length-prefixed
numeric vectors (means, scales, parameters). Limit 64 MiB per file, 2 million entries per vector.
Unknown formats, invalid shapes and trailing data are rejected. No executable code is loaded.
Legacy [slope,intercept] arrays are treated as linear models; do not pass scale_fit pairs.
Feature names are not stored: keep the training column order. knn remains a one-shot call.

重心分類学習 / centroid_fit(X,y) は2種類以上の数値ラベルで多クラス分類を学習します。
Nearest-centroid classification uses Euclidean distance to each standardized class mean;
ties favor the smaller numeric label. 平均法学習 / kmeans_fit(X,k,maxSteps) は教師なし分類です。
K-means starts from row 1 and chooses the farthest remaining point at each initialization step.
It requires k distinct points. Ties prefer the first center; empty clusters retain their centers.
Stops on stable assignments or after maxSteps (1..100000). Cluster IDs start at 0 and are
not class labels. Work limit: rows * (features+1) * k * (maxSteps+k) <= 100000000.
Both models use predict_batch; parameters repeat [standardized coordinates...,label].

```jp
取り込む "./hajimu_ml.hjp" として M
変数 points = [[0],[1],[10],[11]]
変数 clusters = M["kmeans_fit"](points,2,20)
表示(M["モデル保存"](clusters,"clusters.model"))
変数 restored = M["load_model"]("clusters.model")
表示(M["一括予測"](restored,[[1],[10]]))
```

### 回帰と二値分類 / Regression and binary classification

X は有限数の二次元配列、y は行に対応する数値配列。分割後、訓練側だけで学習します。
X is a nonempty rectangular numeric matrix (up to one million cells), y a matching numeric vector.
Split before fitting. Both estimators require at least two training rows and standardize each
feature internally using training means and population deviations (scale 1 for constants).

|日本語|English|仕様 / Contract|
|---|---|---|
|訓練分割|train_test_split(X,y,testCount,seed)|[Xtrain,Xtest,ytrain,ytest], 1 <= testCount < n, integer seed 0..2147483647|
|リッジ回帰|ridge_fit(X,y,lambda)|多変量回帰 / QR least squares with nonnegative L2 penalty on standardized weights, not intercept|
|ロジスティック回帰|logistic_fit(X,y,steps,rate)|二値分類 / full-batch gradient descent on mean log loss, both 0 and 1 required|
|一括予測|predict_batch(model,X)|回帰値またはクラス / regression values or classes (probability >= 0.5 gives 1)|
|確率予測|predict_proba(model,X)|陽性確率 / class 1 probabilities, logistic only|
|二値評価|binary_report(actual,predicted)|[TN,FP,FN,TP,precision,recall,F1], zero for undefined ratios|

```jp
取り込む "./hajimu_ml.hjp" として M
変数 parts = M["訓練分割"]([[0],[1],[2],[3],[4],[5]],[1,3,5,7,9,11],2,42)
変数 reg = M["ridge_fit"](parts[0],parts[2],0)
変数 pred = M["一括予測"](reg,parts[1])
表示(M["mae"](parts[3],pred))
変数 cls = M["ロジスティック回帰"]([[-2],[-1],[1],[2]],[0,0,1,1],200,0.2)
表示(M["binary_report"]([0,1],M["predict_batch"](cls,[[-3],[3]])))
```

モデルは [種別,平均配列,尺度配列,係数配列]。予測時は同じ列順で未標準化の行を渡します。
Ridge and logistic models are reusable arrays [tag,means,scales,weights], tagged ridge-v1 or logistic-v1,
intercept last. Pass raw features in the original order. Legacy linear_fit and predict
still use [slope,intercept]. Split is shuffled, not stratified or time-aware.
For ordinary least squares use lambda=0 with full rank; otherwise use a positive penalty.
For logistic regression use 1..100000 steps and a positive learning rate; convergence
is not guaranteed. Check validation metrics before using a model.
計算量制限 / Work limits: p = features + 1; ridge p <= 257 and n*p*p <= 100000000;
logistic n*p*steps <= 100000000. Errors return null; inspect エラー / last_error immediately.

連携テスト / Optional CSV and SQLite integration test after building both local plugins:
`python3 tests/dataframe_pipeline.py /path/to/nihongo ../dataframe/hajimu_dataframe.hjp`。

## 従来の API / Legacy API

単回帰と予測、RMSE、k近傍分類。外部依存なし。knn の学習データは行ごとの数値配列、ラベルは数値。同票は最近傍を優先。

C++17 と make でビルド。失敗時は直後の `エラー()` / `last_error()` で確認してください。

```jp
取り込む "hajimu_ml" として P
変数 model = P["linear_fit"]([1,2,3],[3,5,7])
表示(P["predict"](model,4))
表示(P["rmse"]([1,2],[3,4]))
表示(P["近傍分類"]([[0,0],[1,1],[9,9]],[0,0,1],[8,9],1))
P["knn"]([[0]],[1],[1],2)
表示(P["last_error"]() != "")
P["単回帰"]([1,1],[2,3])
表示(P["エラー"]() != "")
```

検証: `python3 stress.py ml /path/to/nihongo`。

## 標準化と評価

数値の一次元配列を列ごとに渡します。標準化学習/scale_fit は [平均, 母標準偏差] を返し、定数列では尺度を1にします。標準化/transform と標準化解除/inverse_transform の引数は (列, モデル) です。学習用の列だけでモデルを作り、検証用の列には再学習せず同じモデルを使います。

正解率/accuracy、平均絶対誤差/mae、決定係数/r2 は (実測値, 予測値) の順です。実測値が定数なら決定係数は未定義です。近傍分類は上位k件だけを保持します。

```jp
変数 scale_model = P["標準化学習"]([10,14])
変数 scaled = P["transform"]([10,12,16],scale_model)
表示(scaled[0])
表示(scaled[2])
表示(P["inverse_transform"](scaled,scale_model)[2])
表示(P["正解率"]([1,2,1,2],[1,2,0,0]))
表示(P["r2"]([1,2,3],[1,2,3]))
表示(P["mae"]([1,2,3],[0,2,5]))
表示(P["knn"]([[1],[1],[2]],[4,5,5],[1],2))
表示(P["scale_fit"]([7,7])[1])
```

大きな基準値の周りに小さな差がある列は、基準値を引いてから分散・共分散を計算します。入力の精度は倍精度浮動小数点数です。入力時点で同じ値に丸められた差を復元することはできません。

## 数値範囲の扱い

MAEとRMSEは誤差の仮数・指数を調整してから平均するため、個々の誤差を
先に行数で割って0に丸めることや、実測と予測の差だけが一時的に範囲外になることを避けます。
標準化でも (値−中心)/尺度 の最終結果が有限なら、中間の差での桁あふれを回避します。
最終結果自体が表現範囲を超えた場合は引き続きエラーです。最小の非正規化数、
最大の有限数、通常のデータと微小・巨大な数字が混在する合成データを回帰試験します。
これは浮動小数点演算の範囲を超える精密算術や設計上の寸法保証ではありません。
