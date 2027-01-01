#define PACKAGE_VERSION "0.3.0"
#include "common.hpp"
#include <algorithm>
#include <map>
#include <queue>
// 大きな共通オフセットが分散を丸めてしまわないよう、2のべきで
// 正規化してから先頭値との差を保持する。平均を元の単位に丸め直すのは返却時だけ。
struct Column {
    const Value& input;
    int count;
    int exponent = 0;
    double origin = 0, meanOffset = 0, squares = 0;
    explicit Column(const Value& data):input(data),count(len(data)){
        check(count>0,"データが空です");
        double largest=0;
        for(int i=0;i<count;i++) largest=max(largest,abs(num(at(input,i))));
        frexp(largest,&exponent);
        origin=scalbn(num(at(input,0)),-exponent);
        double sum=0,compensation=0;
        for(int i=0;i<count;i++){
            double offset=scalbn(num(at(input,i)),-exponent)-origin;
            double corrected=offset-compensation,next=sum+corrected;
            compensation=(next-sum)-corrected;
            sum=next;
        }
        meanOffset=sum/count;
        for(int i=0;i<count;i++){
            double v=centered(i);
            squares=fma(v,v,squares);
        }
    }
    // 入力は借用済み。再走査しても列長に比例する作業領域は確保しない。
    double centered(int i)const{return (scalbn(num(at(input,i)),-exponent)-origin)-meanOffset;}
    double mean()const{return scalbn(origin+meanOffset,exponent);}
    double deviation()const{return scalbn(sqrt(squares/count),exponent);}
};
static Value fit(int,Args a){
    int n=len(a[0]);
    check(n>=2 && len(a[1])==n,"同じ長さの2点以上のデータが必要です");
    Column x(a[0]),y(a[1]);
    check(x.squares>0,"説明変数の分散が不正です");
    double product=0;
    for(int i=0;i<n;i++) product=fma(x.centered(i),y.centered(i),product);
    double normalized=product/x.squares;
    double slope=scalbn(normalized,y.exponent-x.exponent);
    // 切片を2つの丸め済みの平均から引き算せず、基準点と中心から復元する。
    double bias=fma(-slope,num(at(a[0],0)),num(at(a[1],0)))+
                scalbn(fma(-normalized,x.meanOffset,y.meanOffset),y.exponent);
    check(isfinite(slope)&&isfinite(bias),"計算範囲外です");
    auto model=hajimu_array();
    hajimu_array_push(&model,hajimu_number(slope));
    hajimu_array_push(&model,hajimu_number(bias));
    return model;
}
static Value predict(int,Args a){
    check(len(a[0])==2,"モデルは[傾き, 切片]です");
    double y=fma(num(at(a[0],0)),num(a[1]),num(at(a[0],1)));
    check(isfinite(y),"計算範囲外です");
    return hajimu_number(y);
}
// 誤差を仮数と指数に分け、最大指数に合わせた単位で正の総和を作る。
// 各誤差を先に n や sqrt(n) で割ると、非零の非正規化数が0へ丸められる。
// 逆に異符号の巨大な実測・予測値は差自体が double の上限を超え得る。
// 最後に平均/二乗平均平方根を元の単位へ戻し、真の結果が範囲外なら拒否する。
template<bool squared> static double averageError(int n,Args a){
    bool nonzero=false;
    int top=0;
    double total=0,correction=0;
    for(int i=0;i<n;i++){
        double x=num(at(a[0],i)),y=num(at(a[1],i)),diff=x-y;
        int bonus=0;
        if(!isfinite(diff)){diff=x*0.5-y*0.5;bonus=1;}
        if(diff==0) continue;
        int exponent=0;
        const double mantissa=frexp(abs(diff),&exponent);
        exponent+=bonus;
        if(!nonzero){top=exponent;nonzero=true;}
        else if(exponent>top){
            int shift=(top-exponent)*(squared?2:1);
            total=scalbn(total,shift);correction=scalbn(correction,shift);
            top=exponent;
        }
        double term=scalbn(mantissa,exponent-top);
        if constexpr(squared) term*=term;
        double next=total+term;
        correction+=abs(total)>=abs(term)?(total-next)+term:(term-next)+total;
        total=next;
    }
    if(!nonzero) return 0;
    double ratio=(total+correction)/n;
    if constexpr(squared) ratio=sqrt(ratio);
    double value=scalbn(ratio,top);
    check(isfinite(value),"評価値が計算範囲外です");
    return value;
}
static Value rmse(int,Args a){
    int n=len(a[0]);
    check(n>0 && len(a[1])==n,"実測値と予測値の数を揃えてください");
    return hajimu_number(averageError<true>(n,a));
}
// 同距離なら学習データの順、同票なら最も近いクラスを優先。
static Value classify(int,Args a){
    int n=len(a[0]),d=len(a[2]),k=integer(a[3],1,n);
    check(d>0 && n>0 && len(a[1])==n,"ラベル数または特徴量が不正です");
    // 最近傍候補だけ保持し、訓練行数に比例する一時配列を作らない。
    priority_queue<pair<double,int>> nearest;
    for(int i=0;i<n;i++){
        const auto& row=at(a[0],i);
        check(len(row)==d,"特徴量の数を揃えてください");
        double distance=0;
        for(int j=0;j<d;j++) distance=hypot(distance,num(at(row,j))-num(at(a[2],j)));
        check(isfinite(distance),"計算範囲外です");
        num(at(a[1],i));
        nearest.emplace(distance,i);
        if(int(nearest.size())>k) nearest.pop();
    }
    vector<pair<double,int>> scores(k);
    for(int i=k-1;i>=0;i--){
        scores[i]=nearest.top();
        nearest.pop();
    }
    map<double,int> votes;
    for(int i=0;i<k;i++) ++votes[num(at(a[1],scores[i].second))];
    int best=0;
    double label=0;
    for(int i=0;i<k;i++){
        double current=num(at(a[1],scores[i].second));
        if(votes[current]>best){best=votes[current];label=current;}
    }
    return hajimu_number(label);
}
// 一列ずつ学習し、検証データには同じモデルを再利用する。
static Value scaleFit(int,Args a){
    int n=len(a[0]);
    check(n>0,"学習データが空です");
    Column values(a[0]);
    double scale=values.squares==0?1:values.deviation();
    check(isfinite(scale) && scale>0,"標準偏差が計算範囲外です");
    auto model=hajimu_array();
    hajimu_array_push(&model,hajimu_number(values.mean()));
    hajimu_array_push(&model,hajimu_number(scale));
    return model;
}
template<bool inverse> static Value transformColumn(int,Args a){
    check(len(a[1])==2,"標準化モデルは[平均,尺度]です");
    double mean=num(at(a[1],0)),scale=num(at(a[1],1));
    check(scale>0,"尺度は正数が必要です");
    vector<double> values;
    for(int i=0;i<len(a[0]);i++){
        double x=num(at(a[0],i));
        double result;
        if constexpr(inverse) result=fma(x,scale,mean);
        else {
            double diff=x-mean;
            // 同じ有限の尺度で割ると表現できる結果は、差だけの桁溢れで拒否しない。
            result=isfinite(diff)?diff/scale:x/scale-mean/scale;
        }
        check(isfinite(result),"変換結果が計算範囲外です");
        values.push_back(result);
    }
    auto out=hajimu_array();
    for(double v:values) hajimu_array_push(&out,hajimu_number(v));
    return out;
}
enum class Metric { Accuracy, MAE, R2 };
template<Metric mode> static Value measure(int,Args a){
    int n=len(a[0]);
    check(n>0 && len(a[1])==n,"実測値と予測値の数を揃えてください");
    if constexpr(mode==Metric::MAE) return hajimu_number(averageError<false>(n,a));
    double total=0;
    if constexpr(mode==Metric::R2){
        Column actual(a[0]);
        check(actual.squares>0,"決定係数には異なる実測値が必要です");
        for(int i=0;i<n;i++){
            double x=num(at(a[0],i)),y=num(at(a[1],i));
            // 近い値の差は先に取り、桁あふれする場合だけ正規化してから引く。
            double diff=x-y;
            double residual=isfinite(diff)?scalbn(diff,-actual.exponent):
                scalbn(x,-actual.exponent)-scalbn(y,-actual.exponent);
            total=hypot(total,residual);
        }
        double ratio=total/sqrt(actual.squares);
        total=fma(-ratio,ratio,1.0);
    } else for(int i=0;i<n;i++){
        double x=num(at(a[0],i)),y=num(at(a[1],i));
        if constexpr(mode==Metric::Accuracy) total+=x==y;
    }
    if constexpr(mode==Metric::Accuracy) total/=n;
    check(isfinite(total),"評価値が計算範囲外です");
    return hajimu_number(total);
}
#include "workflow.hpp"
#include "cv.hpp"
PLUGIN("hajimu_ml",
    API("決定木学習","tree_fit",trainTrees<0>,3),
    API("ランダムフォレスト学習","random_forest_fit",trainTrees<1>,5),
    API("回帰木学習","regression_tree_fit",trainTrees<2>,3),
    API("回帰森林学習","regression_forest_fit",trainTrees<3>,5),
    API("交差検証","cross_validate",crossValidate,5),
    API("主成分分析","pca_fit",pcaFit,2),
    API("主成分変換","pca_transform",project<0>,2),
    API("主成分逆変換","pca_inverse_transform",project<1>,2),
    API("寄与率","pca_explained_variance_ratio",project<2>,1),
    API("モデル保存","save_model",saveModel,2),API("モデル読込","load_model",loadModel,1),
    API("重心分類学習","centroid_fit",centroidFit,2),API("平均法学習","kmeans_fit",kmeansFit,3),
    API("訓練分割","train_test_split",split,4),
    API("リッジ回帰","ridge_fit",train<false>,3),
    API("ロジスティック回帰","logistic_fit",train<true>,4),
    API("一括予測","predict_batch",batch<false>,2),
    API("確率予測","predict_proba",batch<true>,2),
    API("二値評価","binary_report",report,2),
    API("標準化学習","scale_fit",scaleFit,1),
    API("標準化","transform",transformColumn<false>,2),
    API("標準化解除","inverse_transform",transformColumn<true>,2),
    API("正解率","accuracy",measure<Metric::Accuracy>,2),
    API("平均絶対誤差","mae",measure<Metric::MAE>,2),
    API("決定係数","r2",measure<Metric::R2>,2),
    API("近傍分類","knn",classify,4),API("二乗平均平方根誤差","rmse",rmse,2),API("単回帰","linear_fit",fit,2),API("予測","predict",predict,2))
