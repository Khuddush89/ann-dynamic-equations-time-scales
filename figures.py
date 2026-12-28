import numpy as np
import matplotlib.pyplot as plt
import harmonic as h
import population as p
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=['#204c89','#b43819','#168174'])})
def save(name):
    for ax in plt.gcf().axes:ax.grid(alpha=.18)
    plt.savefig('Plots/'+name+'.pdf',bbox_inches='tight')
    plt.close()
def pair():
    return plt.subplots(1,2,figsize=(8.2,2.85),layout='constrained')[1]
for j,name in enumerate(['fourth','fifth','sixth']):
    a,b=pair()
    m=np.arange(11)
    t=[2.**m,m*(m+1)/2,m*m][j]
    beta=[2,.5,.5][j]
    x=np.linspace(-6,6,401)
    for i,style in enumerate(['-','--',':']):
        E=np.r_[1,np.cumprod(1+beta*np.diff(t))]
        E=E/E[i]
        s=np.exp(x-i+1)
        def act(y):
            return [y/(1+y),(y-1)/(y+1),(y*y-1)/(y*y+1)][j]
        a.plot(x,act(s),style,label=r'$\tau_0=%d$'%(i-1))
        b.plot(m,act(E),['o','x','+'][i],ms=6,mfc='none',label=r'$\tau_0=%d$'%t[i])
    a.set_xlabel(r'(a)  $\tau$')
    b.set_xlabel(r'(b)  Index $m$')
    b.set_xticks(range(11))
    for ax in (a,b):ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(name)
def read(name):return np.loadtxt('logs/'+name+'.csv',delimiter=',',skiprows=1)
H=read('harmonic')
a,b=pair()
a.semilogy(H[:,0],H[:,2])
a.axhline(.01,color='k',ls='--',lw=.9)
a.set(xlabel='Epoch',ylabel='Mean half squared error')
b.plot(h.T,h.T,'o-',mfc='none',label='Target')
b.plot(h.T,h.evaluate(H[-1,3:])[2],'s--',ms=4,label='Network')
b.set_xlabel(r'$\xi$')
b.legend(frameon=False)
save('ES')
for i,ax in enumerate(pair()):
    for j in range(3):ax.plot(H[:,0],H[:,3+3*i+j],['-','--','-.'][j],label='$%s_%d$'%('md'[i],j+1))
    ax.legend(frameon=False)
    ax.set_xlabel('Epoch')
save('MD')
pop=read('population')
P=[read('population_%d'%k) for k in range(6)]
for j in range(3):
    fig,axes=plt.subplots(2,3,figsize=(8.5,4.1),layout='constrained')
    for k,ax in enumerate(axes.flat):
        for i in range(3):ax.plot(np.arange(len(P[k])),P[k][:,3*j+i],['-','--','-.'][i],label='$%s_%d$'%('wvb'[j],i+1))
        ax.set_xscale('symlog',linthresh=10)
        ax.set_xticks([0,10,100,1000,3000],['0','10','100','1k','3k'],fontsize=8)
        ax.set_title('$k=%d$'%k,fontsize=9)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    fig.supxlabel('Epoch',fontsize=10)
    save('ff%d'%(2+j))
for j in [1,5,6,7]:
    fig,ax=plt.subplots(figsize=(8.2,2.85),layout='constrained')
    for k in range(6):
        x=np.arange(2000)/2000 if j!=1 else np.linspace(0,1,2001)
        t=x+2*k
        y,r=p.state(x,P[k][-1],pop[k,1])
        ref=p.exact_phi(t)
        if j==1:
            ax.plot(t,ref,'-',c='#204c89',label='Exact' if k==0 else None)
            ax.plot(t,y,'s--',ms=4,mfc='white',markevery=250,c='#b43819',label='ANN' if k==0 else None)
        elif j==7:ax.plot(t,1000*(y-ref),c='#204c89')
        else:ax.semilogy(t,abs(r if j==6 else y-ref),c='#204c89')
    if j==1:ax.legend(frameon=False)
    ax.set_xticks(range(12))
    ax.set_xlabel(r'$\xi$')
    ax.set_ylabel({1:'Population',5:'Absolute error',6:'Absolute residual',7:'Scaled error'}[j])
    save('ff%d'%j)
