static Value crossValidate(int,Args a){
    auto x=matrixOf(a[0]);
    int n=x.size(),d=x.front().size();
    auto y=numbers(a[1],n);
    int folds=integer(a[2],2,min(50,n)),seed=integer(a[3]);
    check(n-(n+folds-1)/folds>=2,"各訓練区間に2行以上必要です");
    auto& spec=a[4];
    string method=str(at(spec,0));
    bool ridgeFit=method=="ridge",logit=method=="logistic";
    bool forest=method=="forest" || method=="regforest";
    bool regression=ridgeFit || method=="regtree" || method=="regforest";
    check(ridgeFit || logit || forest || method=="tree" || method=="regtree","未知の学習方法です");
    check(len(spec)==(forest || logit?3:2),"学習設定が不正です");
    int trees=forest?integer(at(spec,1),1,256):1;
    int depth=ridgeFit || logit?0:integer(at(spec,forest?2:1),1,32);
    int steps=logit?integer(at(spec,1),1,100000):0;
    if(logit || ridgeFit)
        check(double(n)*(d+1)*folds*(logit?steps:d+1)<=100000000,"交差検証の計算量上限です");
    mt19937 rng(seed);
    vector<int> order(n);
    iota(order.begin(),order.end(),0);
    for(int i=n;i>1;i--){
        uint32_t r,limit=mt19937::max()-mt19937::max()%i;
        do {r=rng();} while(r>=limit);
        swap(order[i-1],order[r%i]);
    }
    if(!regression)
        stable_sort(order.begin(),order.end(),[&](int i,int j){return y[i]<y[j];});
    Vec fold(n),oof(n),scores;
    for(int i=0;i<n;i++) fold[order[i]]=i%folds;
    double pooled=0;
    for(int f=0;f<folds;f++){
        Matrix train;
        Vec labels;
        vector<int> test;
        for(int i=0;i<n;i++){
            if(fold[i]==f) test.push_back(i);
            else {train.push_back(x[i]);labels.push_back(y[i]);}
        }
        Model m;
        if(logit || ridgeFit){
            fitScale(train,m.mean,m.scale);
            m.weights=logit?logistic(train,labels,steps,num(at(spec,2))):ridge(train,labels,num(at(spec,1)));
        }else m=grow(train,labels,regression,forest,depth,trees,rng(),folds);
        double metric=0;
        for(int i:test){
            if(logit || ridgeFit){
                Vec row=x[i];
                standardize(row,m.mean,m.scale);
                double z=score(row,m.weights);
                oof[i]=logit?double(z>=0):z;
            }else oof[i]=treePredict(m,x[i]);
            if(regression){
                double diff=oof[i]-y[i];
                metric=hypot(metric,diff/sqrt(double(test.size())));
                pooled=hypot(pooled,diff/sqrt(double(n)));
            }else{
                metric+=oof[i]==y[i];
                pooled+=oof[i]==y[i];
            }
        }
        scores.push_back(finiteResult(regression?metric:metric/test.size()));
    }
    double value=finiteResult(regression?pooled:pooled/n);
    auto out=hajimu_array();
    for(auto v:{&fold,&oof,&scores}) hajimu_array_push(&out,arrayOf(*v));
    hajimu_array_push(&out,hajimu_number(value));
    return out;
}
