#include "output.hpp"
#include <set>
#include "trees.hpp"
#include "pca.hpp"

static bool isCenters(const Model& m){
    return m.tag=="centroid-v1" || m.tag=="kmeans-v1";
}
static void validateModel(const Model& m){
    size_t d=m.mean.size(),n=m.weights.size();
    if(m.tag=="linear-v1"){
        check(!d && m.scale.empty() && n==2,"単回帰モデルが不正です");
        return;
    }
    check(d && d==m.scale.size(),"特徴量数が不正です");
    for(double s:m.scale) check(s>0,"尺度は正数です");
    if(isTree(m) || m.tag=="pca-v1"){
        for(size_t j=0;j<d;j++)
            check(m.scale[j]==1 && (!isTree(m) || m.mean[j]==0),"未使用の変換値が不正です");
    }
    if(isTree(m)) validateTrees(m);
    else if(m.tag=="pca-v1") validatePca(m);
    else if(isCenters(m)){
        check(n && n%(d+1)==0,"重心の形式が不正です");
        set<double> labels;
        for(size_t i=d;i<n;i+=d+1){
            double label=m.weights[i];
            if(m.tag=="kmeans-v1") check(label==double(i/(d+1)),"クラスタ番号が不正です");
            check(labels.insert(label).second,"ラベルが重複しています");
        }
    }else check((m.tag=="logistic-v1" || m.tag=="ridge-v1") && n==d+1,"モデル種別または係数数が不正です");
}
static Model parseModel(const Value& value){
    if(len(value)==2) return {"linear-v1",{},{},numbers(value,2)};
    check(len(value)==4,"モデル形式が不正です");
    Model m;
    m.tag=str(at(value,0));
    int i=1;
    for(auto v:{&m.mean,&m.scale,&m.weights}){
        auto& src=at(value,i++);
        check(len(src)<=2000000,"モデルが大きすぎます");
        *v=numbers(src,len(src));
    }
    validateModel(m);
    return m;
}
static Value saveModel(int,Args a){
    auto m=parseModel(a[0]);
    ostringstream out;
    out.imbue(locale::classic());
    out<<"hajimu-ml 1 "<<m.tag<<'\n'<<setprecision(17);
    for(auto v:{&m.mean,&m.scale,&m.weights}){
        out<<v->size();
        for(double x:*v) out<<' '<<x;
        out<<'\n';
    }
    check(out.good() && out.tellp()<=streamoff(64*1024*1024),"モデル保存失敗");
    return writeFile(str(a[1]),out.str());
}
static Value loadModel(int,Args a){
    ifstream in(fs::u8path(str(a[0])),ios::binary|ios::ate);
    check(in && in.tellg()>=0 && in.tellg()<=streamoff(64*1024*1024),"モデル読込失敗");
    in.seekg(0);
    in.imbue(locale::classic());
    Model m;
    string magic,version;
    check(bool(in>>magic>>version>>m.tag) && magic=="hajimu-ml" && version=="1","未対応の形式です");
    for(auto v:{&m.mean,&m.scale,&m.weights}){
        int n;
        check(bool(in>>n) && n>=0 && n<=2000000,"モデルの長さが不正です");
        v->resize(n);
        for(double& x:*v)
            if(!(in>>x) || !isfinite(x)) throw runtime_error("モデルの数値が不正です");
    }
    in>>ws;
    check(in.eof() && !in.bad(),"モデル末尾が不正です");
    validateModel(m);
    return modelValue(m);
}
// Each block holds d standardized coordinates followed by its label.
// The corresponding training row's last slot is the unused intercept.
static pair<size_t,double> nearestCenter(const Vec& row,const Vec& centers){
    size_t best=0;
    double distance=numeric_limits<double>::infinity();
    for(size_t i=0;i<centers.size();i+=row.size()){
        double current=0;
        for(size_t j=0;j+1<row.size();j++) current=hypot(current,row[j]-centers[i+j]);
        if(current<distance){best=i;distance=current;}
    }
    return {best,finiteResult(distance)};
}
static Value centroidFit(int,Args a){
    auto x=matrixOf(a[0]);
    auto labels=numbers(a[1],x.size());
    Model m;
    m.tag="centroid-v1";
    fitScale(x,m.mean,m.scale);
    size_t p=x.front().size();
    map<double,Vec> sums;
    for(size_t i=0;i<x.size();i++){
        auto& sum=sums[labels[i]];
        if(sum.empty()) sum.resize(p);
        for(size_t j=0;j<p;j++) sum[j]+=x[i][j];
    }
    check(sums.size()>=2,"2クラス以上必要です");
    for(auto& [label,sum]:sums){
        for(size_t j=0;j+1<p;j++) m.weights.push_back(sum[j]/sum.back());
        m.weights.push_back(label);
    }
    return modelValue(m);
}
static Value kmeansFit(int,Args a){
    auto x=matrixOf(a[0]);
    int k=integer(a[1],1,x.size()),steps=integer(a[2],1,100000);
    size_t p=x.front().size();
    check(double(x.size())*p*k*(steps+k)<=100000000,"クラスタリングの計算量上限です");
    Model m;
    m.tag="kmeans-v1";
    fitScale(x,m.mean,m.scale);
    // Deterministic farthest-first initialization, first row breaks ties.
    auto& centers=m.weights;
    centers=x.front();
    centers.back()=0;
    for(int c=1;c<k;c++){
        size_t best=0;
        double farthest=0;
        for(size_t i=0;i<x.size();i++){
            double distance=nearestCenter(x[i],centers).second;
            if(distance>farthest){best=i;farthest=distance;}
        }
        check(farthest>0,"異なる点が不足しています");
        centers.insert(centers.end(),x[best].begin(),x[best].end());
        centers.back()=c;
    }
    vector<size_t> previous(x.size(),centers.size());
    for(int it=0;it<steps;it++){
        Vec sums(centers.size());
        bool changed=false;
        for(size_t i=0;i<x.size();i++){
            auto offset=nearestCenter(x[i],centers).first;
            changed|=previous[i]!=offset;
            previous[i]=offset;
            for(size_t j=0;j<p;j++) sums[offset+j]+=x[i][j];
        }
        if(!changed) break;
        for(size_t i=0;i<centers.size();i+=p){
            double count=sums[i+p-1];
            if(count) for(size_t j=0;j+1<p;j++) centers[i+j]=sums[i+j]/count;
        }
    }
    return modelValue(m);
}
