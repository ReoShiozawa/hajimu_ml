#include "common.hpp"
#include <algorithm>
#include <map>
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
    vector<pair<double,int>> scores;
    for(int i=0;i<n;i++){
        const auto& row=at(a[0],i);
        check(len(row)==d,"特徴量の数を揃えてください");
        double distance=0;
        for(int j=0;j<d;j++) distance=hypot(distance,num(at(row,j))-num(at(a[2],j)));
        check(isfinite(distance),"計算範囲外です");
        num(at(a[1],i));
        scores.emplace_back(distance,i);
    }
    partial_sort(scores.begin(),scores.begin()+k,scores.end());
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
PLUGIN("hajimu_ml",API("近傍分類","knn",classify,4),API("二乗平均平方根誤差","rmse",rmse,2),API("単回帰","linear_fit",fit,2),API("予測","predict",predict,2))
