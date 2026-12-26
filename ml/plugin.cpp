#define PACKAGE_VERSION "0.2.0"
#include "common.hpp"
#include <algorithm>
#include <map>
#include <queue>
static Value fit(int,Args a){
    int n=len(a[0]);
    check(n>=2 && len(a[1])==n,"同じ長さの2点以上のデータが必要です");
    // 逐次平均を使い、大きなオフセットによる桁落ちを抑える。
    double mx=0,my=0,xx=0,xy=0;
    for(int i=0;i<n;i++){
        double x=num(at(a[0],i)),y=num(at(a[1],i)),dx=x-mx;
        mx+=dx/(i+1);
        my+=(y-my)/(i+1);
        xx+=dx*(x-mx);
        xy+=dx*(y-my);
    }
    check(xx>0 && isfinite(xx),"説明変数の分散が不正です");
    double slope=xy/xx,bias=my-slope*mx;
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
static Value rmse(int,Args a){
    int n=len(a[0]);
    check(n>0 && len(a[1])==n,"実測値と予測値の数を揃えてください");
    double total=0;
    for(int i=0;i<n;i++)
        total=hypot(total,(num(at(a[0],i))-num(at(a[1],i)))/sqrt(double(n)));
    check(isfinite(total),"計算範囲外です");
    return hajimu_number(total);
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
    double mean=0, sum=0;
    for(int i=0;i<n;i++){
        double x=num(at(a[0],i)),delta=x-mean;
        mean+=delta/(i+1);
        sum+=delta*(x-mean);
    }
    check(isfinite(mean) && isfinite(sum) && sum>=0,"標準偏差が計算範囲外です");
    auto model=hajimu_array();
    hajimu_array_push(&model,hajimu_number(mean));
    hajimu_array_push(&model,hajimu_number(sum==0?1:sqrt(sum/n)));
    return model;
}
template<bool inverse> static Value transformColumn(int,Args a){
    check(len(a[1])==2,"標準化モデルは[平均,尺度]です");
    double mean=num(at(a[1],0)),scale=num(at(a[1],1));
    check(scale>0,"尺度は正数が必要です");
    vector<double> values;
    for(int i=0;i<len(a[0]);i++){
        double x=num(at(a[0],i));
        double result=inverse?fma(x,scale,mean):(x-mean)/scale;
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
    double total=0,mean=0,variance=0;
    for(int i=0;i<n;i++){
        double x=num(at(a[0],i)),y=num(at(a[1],i));
        if constexpr(mode==Metric::Accuracy) total+=x==y;
        else if constexpr(mode==Metric::MAE) total+=abs(x-y)/n;
        else {
            double delta=x-mean;
            mean+=delta/(i+1);
            variance+=delta*(x-mean);
            total=hypot(total,x-y);
        }
    }
    if constexpr(mode==Metric::R2){
        check(variance>0 && isfinite(variance),"決定係数には異なる実測値が必要です");
        double ratio=total/sqrt(variance);
        total=1-ratio*ratio;
    }
    if constexpr(mode==Metric::Accuracy) total/=n;
    check(isfinite(total),"評価値が計算範囲外です");
    return hajimu_number(total);
}
PLUGIN("hajimu_ml",
    API("標準化学習","scale_fit",scaleFit,1),
    API("標準化","transform",transformColumn<false>,2),
    API("標準化解除","inverse_transform",transformColumn<true>,2),
    API("正解率","accuracy",measure<Metric::Accuracy>,2),
    API("平均絶対誤差","mae",measure<Metric::MAE>,2),
    API("決定係数","r2",measure<Metric::R2>,2),
    API("近傍分類","knn",classify,4),API("二乗平均平方根誤差","rmse",rmse,2),API("単回帰","linear_fit",fit,2),API("予測","predict",predict,2))
