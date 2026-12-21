    // Exact causal mask and original RoPE layout, with dense products sent to Accelerate.
    const int all=nh*kvb;
    mn_real *kv=s->kexp;
    ms_wmat(kv,ckv,w->kv_b,0,P,kvr,all);
    float *dots=malloc((size_t)n*P*sizeof(float));
    check(dots!=NULL,"attention scratch");
    for (int h=0;h<nh;h++) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,P,nope,
                    1,s->q+h*qk,nh*qk,kv+h*kvb,all,0,dots,P);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,P,rp,
                    1,s->q+h*qk+nope,nh*qk,kpe,rp,1,dots,P);
        for (int t=0;t<n;t++) {
            float *row=dots+(size_t)t*P;
            int end=s->pos+t+1;
            double mx=-INFINITY,sum=0;
            for(int j=0;j<end;j++){row[j]*=s->scale;if(row[j]>mx)mx=row[j];}
            for(int j=0;j<end;j++){row[j]=exp(row[j]-mx);sum+=row[j];}
            for(int j=0;j<end;j++)row[j]/=sum;
            memset(row+end,0,(P-end)*sizeof(float));
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,vd,P,
                    1,dots,P,kv+h*kvb+nope,all,0,s->att+h*vd,nh*vd);
    }
    free(dots);
