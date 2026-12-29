static void validatePca(const Model& m){
    size_t d=m.mean.size(),p=d+1,n=m.weights.size();
    check(d<=128 && n && n%p==0 && n/p<=d,"主成分数が不正です");
    double sum=0;
    for(size_t i=0;i<n;i+=p){
        double ratio=m.weights[i+d];
        check(ratio>=0 && (!i || ratio<=m.weights[i-1]),"寄与率が不正です");
        sum+=ratio;
        for(size_t j=0;j<=i;j+=p){
            double dot=inner_product(m.weights.begin()+i,m.weights.begin()+i+d,m.weights.begin()+j,0.0);
            check(abs(dot-(i==j))<1e-8,"主軸が直交していません");
        }
    }
    check(sum<=1+1e-9,"寄与率合計が不正です");
}
static Value pcaFit(int,Args a){
    auto x=matrixOf(a[0]);
    int n=x.size(),d=x.front().size();
    check(n>=2 && d<=128,"PCAは2行以上128列以下です");
    int k=integer(a[1],1,min(d,n-1));
    Model m{"pca-v1",Vec(d),Vec(d,1),{}};
    double largest=0;
    for(int j=0;j<d;j++){
        double offset=0;
        for(auto& row:x) offset+=(row[j]-x[0][j])/n;
        m.mean[j]=finiteResult(x[0][j]+offset);
        for(auto& row:x){
            row[j]=finiteResult(row[j]-m.mean[j]);
            largest=max(largest,abs(row[j]));
        }
    }
    check(largest>0,"分散がありません");
    Matrix cov(d,Vec(d)),axes(d,Vec(d));
    for(auto& row:x){
        for(double& v:row) v/=largest;
        for(int j=0;j<d;j++)
            for(int l=0;l<=j;l++) cov[j][l]+=row[j]*row[l];
    }
    double trace=0;
    for(int j=0;j<d;j++){
        axes[j][j]=1;
        trace+=cov[j][j];
        for(int l=0;l<j;l++) cov[l][j]=cov[j][l];
    }
    // Symmetric Jacobi sweeps rotate pairs of columns, accumulating axes as rows.
    for(int sweep=0;;sweep++){
        check(sweep<80,"主軸計算が収束しません");
        bool done=true;
        for(int i=0;i<d;i++) for(int j=i+1;j<d;j++){
            double b=cov[i][j];
            if(abs(b)<=trace*1e-14) continue;
            done=false;
            double tau=(cov[j][j]-cov[i][i])/(2*b);
            double t=copysign(1.0,tau)/(abs(tau)+hypot(1.0,tau));
            double c=1/hypot(1.0,t),s=t*c;
            auto rotate=[&](double& u,double& v){
                double old=u;
                u=c*u-s*v;v=s*old+c*v;
            };
            cov[i][i]-=t*b;cov[j][j]+=t*b;
            cov[i][j]=cov[j][i]=0;
            for(int l=0;l<d;l++){
                rotate(axes[i][l],axes[j][l]);
                if(l==i || l==j) continue;
                rotate(cov[i][l],cov[j][l]);
                cov[l][i]=cov[i][l];cov[l][j]=cov[j][l];
            }
        }
        if(done) break;
    }
    vector<int> order(d);
    iota(order.begin(),order.end(),0);
    stable_sort(order.begin(),order.end(),[&](int i,int j){return cov[i][i]>cov[j][j];});
    for(int i=0;i<k;i++){
        int j=order[i];
        auto& axis=axes[j];
        double pivot=*max_element(axis.begin(),axis.end(),[](double u,double v){return abs(u)<abs(v);});
        for(double v:axis) m.weights.push_back(pivot<0?-v:v);
        m.weights.push_back(max(0.0,cov[j][j]/trace));
    }
    validatePca(m);
    return modelValue(m);
}
