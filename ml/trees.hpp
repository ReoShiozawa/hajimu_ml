static bool isTree(const Model& m){
    return m.tag=="tree-v1" || m.tag=="forest-v1" ||
           m.tag=="regtree-v1" || m.tag=="regforest-v1";
}
static bool regressionTree(const Model& m){
    return m.tag=="regtree-v1" || m.tag=="regforest-v1";
}
// Preorder triples: [feature, threshold, right offset] or [-1, prediction, 0].
// Validate exact subtree boundaries before following any offsets from disk.
static size_t validateNode(const Model& m,size_t pos,int depth){
    auto& w=m.weights;
    check(depth<=32 && pos+3<=w.size(),"木の構造が不正です");
    if(w[pos]==-1){
        check(w[pos+2]==0,"葉が不正です");
        return pos+3;
    }
    check(w[pos]>=0 && w[pos]<m.mean.size() && trunc(w[pos])==w[pos],"分岐列が不正です");
    size_t right=validateNode(m,pos+3,depth+1);
    check(w[pos+2]==double(right),"分岐先が不正です");
    return validateNode(m,right,depth+1);
}
static void validateTrees(const Model& m){
    auto& w=m.weights;
    check(!w.empty() && w[0]>=1 && w[0]<=256 && trunc(w[0])==w[0],"木の本数が不正です");
    if(m.tag=="tree-v1" || m.tag=="regtree-v1") check(w[0]==1,"木は1本です");
    size_t pos=1;
    for(int t=0;t<w[0];t++){
        check(pos<w.size(),"木が不足しています");
        auto end=validateNode(m,pos+1,0);
        check(w[pos]==double(end),"木の長さが不正です");
        pos=end;
    }
    check(pos==w.size(),"木に余分なデータがあります");
}
static double majority(const map<double,int>& votes){
    return max_element(votes.begin(),votes.end(),[](auto& a,auto& b){return a.second<b.second;})->first;
}
static double treePredict(const Model& m,const Vec& row){
    auto& w=m.weights;
    map<double,int> votes;
    double sum=0;
    for(size_t tree=1;tree<w.size();tree=size_t(w[tree])){
        size_t p=tree+1;
        while(w[p]!=-1) p=row[size_t(w[p])]<=w[p+1]?p+3:size_t(w[p+2]);
        if(regressionTree(m)) sum+=w[p+1]/w[0];
        else ++votes[w[p+1]];
    }
    return regressionTree(m)?finiteResult(sum):majority(votes);
}
struct TreeBuilder {
    const Matrix& x;
    const Vec& y;
    Vec& w;
    mt19937 rng;
    bool regression,forest;
    int depthLimit;
    double magnitude;
    int draw(int n){
        uint32_t v,limit=mt19937::max()-mt19937::max()%n;
        do {v=rng();} while(v>=limit);
        return int(v%n);
    }
    void build(vector<int> ids,int depth){
        int n=ids.size(),d=x[0].size();
        map<double,int> counts;
        double total=0,squares=0;
        bool pure=true;
        for(int i:ids){
            pure&=y[i]==y[ids[0]];
            if(regression) total+=y[i]/magnitude;
            else squares+=2.0*(counts[y[i]]++)+1;
        }
        size_t pos=w.size();
        check(pos+3<=2000000,"木のサイズ上限です");
        double leaf=pure?y[ids[0]]:regression?(total/n)*magnitude:majority(counts);
        w.insert(w.end(),{-1,finiteResult(leaf),0});
        if(pure || depth==depthLimit) return;
        vector<int> features(d);
        iota(features.begin(),features.end(),0);
        int take=forest?max(1,int(sqrt(d))):d;
        int best=-1;
        double threshold=0,bestGain=-1;
        for(int f=0;f<take;f++){
            if(forest) swap(features[f],features[f+draw(d-f)]);
            int j=features[f];
            sort(ids.begin(),ids.end(),[&](int a,int b){return x[a][j]<x[b][j];});
            map<double,int> left;
            double l=0,r=squares;
            // Update Gini class-count squares or normalized target sums in one scan.
            for(int i=1;i<n;i++){
                double label=y[ids[i-1]];
                if(regression) l+=label/magnitude;
                else{
                    int before=left[label]++;
                    l+=2.0*before+1;
                    r-=2.0*(counts.at(label)-before)-1;
                }
                double a=x[ids[i-1]][j],b=x[ids[i]][j];
                if(a==b) continue;
                double gain=regression?l*l/i+(total-l)*(total-l)/(n-i):l/i+r/(n-i);
                if(gain>bestGain){
                    bestGain=gain;best=j;
                    double mid=a/2+b/2;
                    threshold=mid>=a && mid<b?mid:a;
                }
            }
        }
        if(best<0) return;
        w[pos]=best;w[pos+1]=threshold;
        auto cut=partition(ids.begin(),ids.end(),[&](int i){return x[i][best]<=threshold;});
        vector<int> rhs(cut,ids.end());
        ids.erase(cut,ids.end());
        build(std::move(ids),depth+1);
        w[pos+2]=double(w.size());
        build(std::move(rhs),depth+1);
    }
};
static Model grow(const Matrix& x,const Vec& y,bool regression,bool forest,int depth,int trees,unsigned seed,int repeats=1){
    int n=x.size(),d=x[0].size();
    check(n>=2 && d<=1024 && double(n)*d*depth*trees*repeats<=100000000,"木の学習行数または計算量が不正です");
    Model m;
    m.tag=regression?(forest?"regforest-v1":"regtree-v1"):(forest?"forest-v1":"tree-v1");
    m.mean.assign(d,0);m.scale.assign(d,1);
    m.weights.push_back(trees);
    double magnitude=0;
    for(double v:y) magnitude=max(magnitude,abs(v));
    TreeBuilder builder{x,y,m.weights,mt19937(seed),regression,forest,depth,magnitude?magnitude:1};
    for(int t=0;t<trees;t++){
        vector<int> ids(n);
        for(int i=0;i<n;i++) ids[i]=forest?builder.draw(n):i;
        size_t pos=m.weights.size();
        m.weights.push_back(0);
        builder.build(std::move(ids),0);
        m.weights[pos]=double(m.weights.size());
    }
    return m;
}
template<int mode> static Value trainTrees(int,Args a){
    auto x=matrixOf(a[0]);
    auto y=numbers(a[1],x.size());
    constexpr bool forest=mode%2;
    int depth=integer(a[forest?3:2],1,32);
    return modelValue(grow(x,y,mode>=2,forest,depth,forest?integer(a[2],1,256):1,forest?integer(a[4]):0));
}
