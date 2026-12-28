import time
import numpy as np
T=1/np.arange(11,0,-1,dtype=float)
plus=np.r_[1/np.cumprod((1+np.diff(T))[::-1])[::-1],1.]
minus=1/plus
Y=(plus-minus)/(plus+minus)
slope=np.diff(Y)/np.diff(T)
initial=np.array([.5,.3,.2,.4,.3,.2])
def activation(z):
    # Snap a value one representable step below a grid knot to that knot.
    j=np.minimum(np.searchsorted(T,z),len(T)-1)
    z=np.where(np.nextafter(z,np.inf)==T[j],T[j],z)
    i=np.clip(np.searchsorted(T,z,side='right')-1,0,len(T)-2)
    f=Y[i]+(z-T[i])*slope[i]
    df=slope[i]
    for a,mask in [(0,z<T[0]),(-1,z>T[-1])]:
        c=slope[a]/(1-Y[a]**2)
        f[mask]=np.tanh(np.arctanh(Y[a])+c*(z[mask]-T[a]))
        df[mask]=c*(1-f[mask]**2)
    return f,df
def evaluate(theta):
    m,d=theta[:3],theta[3:]
    q,dh=activation(T[:,None]*m)
    z=q@d
    s,ds=activation(z)
    e=.5*(s-T)**2
    g=(s-T)*ds
    grad=np.column_stack((g[:,None]*T[:,None]*dh*d,g[:,None]*q))
    return e,grad,s,q,dh,z,ds
def run(rate=.10,limit=.01,cap=5000,aggregate='mean'):
    p=initial.copy()
    history=[]
    start=time.process_time()
    for epoch in range(cap+1):
        e,grad,*_=evaluate(p)
        history.append([epoch,e.sum(),e.mean(),*p])
        if (e.mean() if aggregate=='mean' else e.sum())<=limit or epoch==cap:break
        p-=rate*grad.mean(axis=0)
    return np.array(history),time.process_time()-start
if __name__=='__main__':
    history,cpu=run()
    np.savetxt('logs/harmonic.csv',history,delimiter=',',header='epoch,sum,mean,m1,m2,m3,d1,d2,d3',comments='')
    print('harmonic seconds',cpu)
    print(history[-1])
    print('predictions',evaluate(history[-1,3:])[2])
    for rate,agg in [(.15,'mean'),(.15,'sum')]:
        trail,cpu=run(rate=rate,aggregate=agg)
        np.savetxt('logs/harmonic_015_'+agg+'.csv',trail,delimiter=',',header='epoch,sum,mean,m1,m2,m3,d1,d2,d3',comments='')
        print(rate,agg,trail[-1],cpu)
