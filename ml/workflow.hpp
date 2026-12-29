#include <random>
#include <numeric>
using Vec=vector<double>;
using Matrix=vector<Vec>;
static Value arrayOf(const Vec& v){
    auto out=hajimu_array();
    for(double x:v) hajimu_array_push(&out,hajimu_number(x));
    return out;
}
static Vec numbers(const Value& row,int d){
    check(len(row)==d,"列数が一致しません");
    Vec v;
    for(int j=0;j<d;j++) v.push_back(num(at(row,j)));
    return v;
}
static Matrix matrixOf(const Value& x){
    int n=len(x);
    check(n>0,"行が必要です");
    int d=len(at(x,0));
    check(d>0 && n<=1000000/d,"特徴量は1列以上、100万セル以内です");
    Matrix rows;
    for(int i=0;i<n;i++) rows.push_back(numbers(at(x,i),d));
    return rows;
}
static Value split(int,Args a){
    auto x=matrixOf(a[0]);
    int n=x.size(),test=integer(a[2],1,n-1);
    auto y=numbers(a[1],n);
    mt19937 rng(integer(a[3]));
    vector<int> order(n);
    iota(order.begin(),order.end(),0);
    // Rejection sampling keeps the permutation identical across C++ libraries.
    for(int i=n;i>1;i--){
        uint32_t r,limit=mt19937::max()-mt19937::max()%i;
        do {r=rng();} while(r>=limit);
        swap(order[i-1],order[r%i]);
    }
    auto out=hajimu_array();
    for(int part=0;part<4;part++){
        auto rows=hajimu_array();
        for(int j=part%2?n-test:0;j<(part%2?n:n-test);j++){
            int i=order[j];
            hajimu_array_push(&rows,part<2?arrayOf(x[i]):hajimu_number(y[i]));
        }
        hajimu_array_push(&out,rows);
    }
    return out;
}
static double finiteResult(double x){
    if(!isfinite(x)) throw runtime_error("計算範囲外です");
    return x;
}
static void standardize(Vec& row,const Vec& mean,const Vec& scale){
    for(size_t j=0;j<row.size();j++)
        row[j]=finiteResult((row[j]-mean[j])/scale[j]);
    row.push_back(1);
}
// Append each observation to an upper triangular QR factor using Givens rotations.
// The last column holds the transformed target; the intercept is not penalized.
static Vec ridge(const Matrix& x,const Vec& y,double penalty){
    int p=x.front().size();
    check(penalty>=0,"正則化は非負です");
    check(p<=257 && x.size()*p*p<=100000000,"回帰の計算量上限です");
    Matrix r(p,Vec(p+1));
    for(int j=0;j<p-1;j++) r[j][j]=sqrt(penalty);
    for(size_t i=0;i<x.size();i++){
        Vec row=x[i];
        row.push_back(y[i]);
        for(int j=0;j<p;j++){
            if(!row[j]) continue;
            double h=hypot(r[j][j],row[j]),c=r[j][j]/h,s=row[j]/h;
            r[j][j]=h;
            for(int k=j+1;k<=p;k++){
                double old=r[j][k];
                r[j][k]=c*old+s*row[k];
                row[k]=c*row[k]-s*old;
            }
        }
    }
    Vec weights(p);
    for(int j=p-1;j>=0;j--){
        check(r[j][j]>1e-12*sqrt(double(x.size())),"線形従属です。正の正則化を指定してください");
        double v=r[j][p];
        for(int k=j+1;k<p;k++) v-=weights[k]*r[j][k];
        weights[j]=finiteResult(v/r[j][j]);
    }
    return weights;
}
static double score(const Vec& row,const Vec& weights){
    return finiteResult(inner_product(row.begin(),row.end(),weights.begin(),0.0));
}
static double sigmoid(double z){
    double e=exp(-abs(z));
    return z<0?e/(1+e):1/(1+e);
}
static int binary(double v){
    if(v!=0 && v!=1) throw runtime_error("ラベルは0または1です");
    return int(v);
}
static Vec logistic(const Matrix& x,const Vec& y,int steps,double rate){
    int p=x.front().size();
    check(rate>0 && x.size()*p*steps<=100000000,"学習率または計算量が不正です");
    size_t positives=0;
    for(double v:y) positives+=binary(v);
    check(positives && positives<y.size(),"両クラスが必要です");
    Vec w(p),grad(p);
    for(int it=0;it<steps;it++){
        fill(grad.begin(),grad.end(),0);
        for(size_t i=0;i<x.size();i++){
            double error=sigmoid(score(x[i],w))-y[i];
            for(int j=0;j<p;j++) grad[j]+=x[i][j]*error;
        }
        for(int j=0;j<p;j++) w[j]=finiteResult(w[j]-rate*(grad[j]/x.size()));
    }
    return w;
}
static void fitScale(Matrix& x,Vec& mean,Vec& scale){
    int n=x.size(),d=x.front().size();
    mean.resize(d);
    scale.resize(d);
    for(int j=0;j<d;j++){
        for(auto& row:x) mean[j]+=(row[j]-x[0][j])/n;
        mean[j]=finiteResult(mean[j]+x[0][j]);
        for(auto& row:x) scale[j]=hypot(scale[j],row[j]-mean[j]);
        scale[j]=scale[j]?finiteResult(scale[j]/sqrt(double(n))):1;
        check(scale[j]>0,"尺度が小さすぎます");
    }
    for(auto& row:x) standardize(row,mean,scale);
}
struct Model {
    string tag;
    Vec mean,scale,weights;
};
static Value modelValue(const Model& m){
    if(m.tag=="linear-v1") return arrayOf(m.weights);
    auto out=hajimu_array();
    hajimu_array_push(&out,textValue(m.tag));
    for(auto v:{&m.mean,&m.scale,&m.weights}) hajimu_array_push(&out,arrayOf(*v));
    return out;
}
template<bool classification> static Value train(int,Args a){
    Matrix x=matrixOf(a[0]);
    check(x.size()>=2,"2行以上必要です");
    auto y=numbers(a[1],x.size());
    Model m;
    m.tag=classification?"logistic-v1":"ridge-v1";
    fitScale(x,m.mean,m.scale);
    m.weights=classification?logistic(x,y,integer(a[2],1,100000),num(a[3])):ridge(x,y,num(a[2]));
    return modelValue(m);
}
#include "models.hpp"
template<int mode> static Value project(int,Args a){
    auto m=parseModel(a[0]);
    check(m.tag=="pca-v1","PCAモデルが必要です");
    int d=m.mean.size(),p=d+1,k=m.weights.size()/p;
    if constexpr(mode==2){
        Vec ratios;
        for(int i=0;i<k;i++) ratios.push_back(m.weights[i*p+d]);
        return arrayOf(ratios);
    }
    auto x=matrixOf(a[1]);
    check(int(x.front().size())==(mode?k:d) && x.size()*d<=1000000,"PCAの列数または行数が不正です");
    for(auto& row:x){
        Vec out=mode?m.mean:Vec(k);
        for(int i=0;i<k;i++) for(int j=0;j<d;j++){
            double v=m.weights[i*p+j];
            if(mode) out[j]=finiteResult(fma(row[i],v,out[j]));
            else out[i]=finiteResult(fma(row[j]-m.mean[j],v,out[i]));
        }
        row=std::move(out);
    }
    auto result=hajimu_array();
    for(auto& row:x) hajimu_array_push(&result,arrayOf(row));
    return result;
}
template<bool probability> static Value batch(int,Args a){
    auto model=parseModel(a[0]);
    bool classifier=model.tag=="logistic-v1",linear=model.tag=="linear-v1";
    check(!probability || classifier,"ロジスティック回帰が必要です");
    auto x=matrixOf(a[1]);
    size_t d=x.front().size();
    check(d==(linear?1:model.mean.size()),"列数が一致しません");
    check(model.tag!="pca-v1","pca_transformを使用してください");
    if(isTree(model)){
        check(x.size()*model.weights[0]*33<=100000000,"予測の計算量上限です");
        Vec pred;
        for(auto& row:x) pred.push_back(treePredict(model,row));
        return arrayOf(pred);
    }
    check(x.size()*model.weights.size()<=100000000,"予測の計算量上限です");
    Vec result;
    for(auto& row:x){
        if(linear){
            result.push_back(finiteResult(fma(row[0],model.weights[0],model.weights[1])));
            continue;
        }
        standardize(row,model.mean,model.scale);
        if(isCenters(model)){
            result.push_back(model.weights[nearestCenter(row,model.weights).first+d]);
            continue;
        }
        double z=score(row,model.weights);
        result.push_back(probability?sigmoid(z):classifier?double(z>=0):z);
    }
    return arrayOf(result);
}
static Value report(int,Args a){
    int n=len(a[0]);
    check(n>0 && len(a[1])==n,"ラベル数が不正です");
    Vec counts(4);
    for(int i=0;i<n;i++) counts[2*binary(num(at(a[0],i)))+binary(num(at(a[1],i)))]++;
    double tp=counts[3],fp=counts[1],fn=counts[2];
    counts.push_back(tp?tp/(tp+fp):0);
    counts.push_back(tp?tp/(tp+fn):0);
    counts.push_back(tp?2*tp/(2*tp+fp+fn):0);
    return arrayOf(counts);
}
