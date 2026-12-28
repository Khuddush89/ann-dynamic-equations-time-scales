"""Check activation products, logged steps and reported errors without retraining."""
import numpy as np
from math import factorial
import harmonic as h
import population as p
def read(name):
    return np.loadtxt('logs/'+name+'.csv',delimiter=',',skiprows=1)
def equal(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-11)
for m in range(1,11):
    for grid,beta,ref in [
        (lambda k:2**k,2,np.prod([1/(1+2**(k+1)) for k in range(1,m)])),
        (lambda k:k*(k+1)/2,.5,6*2**(m-1)/factorial(m+2)),
        (lambda k:k*k,.5,np.prod([1/(1+.5*(2*k+1)) for k in range(1,m)]))]:
        a=1.
        for k in range(1,m):
            mu=grid(k+1)-grid(k)
            a*=1-mu*beta/(1+mu*beta)
        equal(a,ref)
print('Discrete activation products verified.')
equal(h.plus*h.minus,1.)
equal(h.activation(h.T)[0],h.Y)
equal(h.activation(h.T)[1][:-1],np.diff(h.Y)/np.diff(h.T))
for name,rate,col,last in [('harmonic',.1,2,2008),('harmonic_015_mean',.15,2,1333),('harmonic_015_sum',.15,1,5000)]:
    A=read(name)
    assert len(A)==last+1 and (A[:-1,col]>.01).all()
    assert (A[-1,col]<=.01)==(last<5000)
    equal(A[:,1],11*A[:,2])
    equal(A[0,3:],h.initial)
    for i,row in enumerate(A):
        E,g,*_=h.evaluate(row[3:])
        equal(E.mean(),row[2])
        if i<last:equal(row[3:]-rate*g.mean(0),A[i+1,3:])
    print(name,last,'updates and stopping test verified.')
# At initial grid knots the convention is the right-hand slope.
for i in range(6):
    direction=np.eye(6)[i]*1.e-7
    fd=(h.evaluate(h.initial+direction)[0].mean()-h.evaluate(h.initial)[0].mean())/1.e-7
    assert abs(fd-h.evaluate(h.initial)[1].mean(0)[i])<1.e-6
print('Initial harmonic directional checks passed.')
rows=read('population')
errors=[]
for k,row in enumerate(rows):
    a=read('population_%d'%k)
    assert len(a)==3001 and int(row[3])==3000
    u=row[1]
    equal(u,1.5*rows[k-1,2] if k else 1.)
    x=np.arange(2000)/2000
    w,v,b=a[-1].reshape(3,3)
    y=u+x*sum(V/(1+np.exp(-W*x-B)) for W,V,B in zip(w,v,b))
    err=y-1.5**k*np.exp(-.5*(k+x))
    equal([np.mean(err**2)**.5,np.abs(err).mean(),max(abs(err))],row[7:])
    end=u+sum(v/(1+np.exp(-w-b)))
    equal(end,row[2])
    equal(abs(end-1.5**k*np.exp(-.5*(k+1))),row[6])
    errors.extend(err)
    x=p.cheby_points_open01(220)
    def loss(par):
        return .5*np.mean(p.state(x,par,u)[1]**2)
    equal(loss(a[-1]),row[4])
    assert row[4]>1.e-10
    for i in [0,1,10,500,1500,2999]:
        g=np.array([(loss(a[i]+d)-loss(a[i]-d))/2.e-6 for d in 1.e-6*np.eye(9)])
        g/=max(1,np.linalg.norm(g)/5)
        assert np.max(np.abs(a[i]-.15*g-a[i+1]))<1.e-8
print('Six population histories checked at six updates each using central differences.')
print('All endpoints, transitions and final losses verified.')
print('Pooled RMSE, MAE and maximum',np.mean(np.square(errors))**.5,np.mean(np.abs(errors)),max(np.abs(errors)))
