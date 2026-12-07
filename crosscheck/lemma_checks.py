"""Numerical checks of the colour lemmas of Paper I, Sec. IV, with explicit U(N) generators (N = 3, Tr T^a T^b = delta).

  Lemma 1(a)   <t_sigma, t_rho> = N^{c(sigma^ rho^)}                      (all pairs, n = 4)
  Lemma 3      insertion formula P_m(x) = sum_j e_j(x_p) F^{(p)}_j P_{m-1}  (m = 5)
  Lemma 2(iii) sum_c F^c F^c = 2N (1 - P_0);  Lemma 2(iv) sum_c F^c F^d F^c = N F^d
  Lemma 8      <P_m, T_k.T_l P_m> = -(-1)^m N lambda_m sum_{k,l adjacent} PT^2   (m = 3, 4, 5)
  Prop. 5      <P_m, P_m> = (-1)^m lambda_m sum PT^2                         (m = 3, 4, 5)
Usage: python -m crosscheck.lemma_checks
"""
import numpy as np, itertools
rng=np.random.default_rng(0)
N=3
# orthonormal Hermitian basis of gl(N): Tr(TaTb)=delta
T=[np.eye(N)/np.sqrt(N)]
for i in range(N):
    for j in range(i+1,N):
        E=np.zeros((N,N),complex);E[i,j]=E[j,i]=1/np.sqrt(2);T.append(E)
        E=np.zeros((N,N),complex);E[i,j]=-1j/np.sqrt(2);E[j,i]=1j/np.sqrt(2);T.append(E)
for k in range(1,N):
    d=np.zeros(N);d[:k]=1;d[k]=-k;T.append(np.diag(d/np.sqrt(k*(k+1))).astype(complex))
T=np.array(T);D=N*N
G=np.einsum('aij,bji->ab',T,T);assert np.allclose(G,np.eye(D))
F=np.einsum('cij,bjk,eki->cbe',T,T,T)-np.einsum('bij,cjk,eki->cbe',T,T,T)  # F^c_{be}=Tr([Tc,Tb]Te)
def orders(m):
    return [(0,)+p for p in itertools.permutations(range(1,m))]
def PT(o,x):
    m=len(o);return 1/np.prod([x[o[k]]-x[o[(k+1)%m]] for k in range(m)])
def tens(o):
    # t_sigma^{a_1..a_m}: Tr(T^{a_{o1}} ... T^{a_{om}})
    m=len(o);letters='abcdefgh'[:m]
    # build product along order
    idx=[];
    ops=[];
    sub=[]
    for k,lab in enumerate(o):
        sub.append(letters[lab]+'xyzuvwpq'[k]+'xyzuvwpq'[(k+1)%m])
    return np.einsum(','.join(sub)+'->'+letters,*([T]*m))
def P(x):
    m=len(x);return sum(PT(o,x)*tens(o) for o in orders(m))
def act(Fc,Y,k):  # (F_k Y)^{..a_k..}=sum_e Fc[a_k,e] Y^{..e..}
    return np.moveaxis(np.tensordot(Fc,Y,axes=([1],[k])),0,k)
def bil(X,Y): return np.sum(X*Y)
def cyc(p):
    seen=set();c=0
    for i in range(len(p)):
        if i in seen: continue
        c+=1;j=i
        while j not in seen: seen.add(j);j=p[j]
    return c
def hat(o):
    m=len(o);h=[0]*m
    for k in range(m): h[o[k]]=o[(k+1)%m]
    return h
# (a) <t_s,t_r>=N^{c(s r)}
m=4
for s in orders(m):
    for r in orders(m):
        hs,hr=hat(s),hat(r);comp=[hs[hr[i]] for i in range(m)]
        assert abs(bil(tens(s),tens(r))-N**cyc(comp))<1e-9
print("trace contraction ok")
# insertion formula m=5, p=4 (last)
m=5;x=rng.normal(size=m)+1j*rng.normal(size=m);p=m-1
Pm=P(x);Pp=P(x[:p])
R=np.zeros_like(Pm)
for j in range(p):
    # (F^{a_p}_j Pp): new slot p index c
    term=np.stack([act(F[c],Pp,j) for c in range(D)],axis=-1)
    R+=term/(x[p]-x[j])
print("insertion formula err",np.abs(R-Pm).max()/np.abs(Pm).max())
# Casimir identities
print("sum FcFc",np.abs(np.einsum('cbf,cfe->be',F,F)-2*N*(np.eye(D)-np.outer(np.eye(D)[0],np.eye(D)[0]))).max())
print("sum FcFdFc",np.abs(np.einsum('cbf,dfg,cge->dbe',F,F,F)-N*F).max())
# colour-correlated lemma for m=4,5
for m in (3,4,5):
    x=rng.normal(size=m)+1j*rng.normal(size=m);Pm=P(x)
    lam=N**m-N**(m-2)
    for k,l in [(0,1),(0,2),(1,m-1)]:
        if k==l: continue
        TT=sum(act(F[c],act(F[c],Pm,l),k) for c in range(D))
        lhs=bil(Pm,TT)
        A=sum(PT(o,x)**2 for o in orders(m) if (hat(o)[k]==l or hat(o)[l]==k))
        rhs=-(-1)**m*N*lam*A
        print(m,k,l,"rel err",abs(lhs-rhs)/abs(rhs))
    print(m,"Prop1 rel err",abs(bil(Pm,Pm)-(-1)**m*lam*sum(PT(o,x)**2 for o in orders(m)))/abs(bil(Pm,Pm)))
