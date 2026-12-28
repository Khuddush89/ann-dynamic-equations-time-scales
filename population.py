import time
import numpy as np
# ======================= PROBLEM SETUP =======================
# phi^Δ(ξ) = p(ξ) phi(ξ), p(ξ) = -d on (2k,2k+1); jump (1+r) at ξ=2k+1
N0 = 1.0
d  = 0.5
r  = 0.5
K_MAX = 5        # segments k=0..5: [0,1],[2,3],...,[10,11]
H = 3            # hidden units
M_PER = 220      # collocation points (open interval)

# 7-step GD hyperparams
BETA           = 0.15
E_LIMIT        = 1e-10
MAX_EPOCHS     = 3000
GRAD_CLIP_NORM = 5.0
SEED           = 123
rng = np.random.default_rng(SEED)

# ======================= ACTIVATIONS =======================
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0/(1.0 + np.exp(-z))

def dsigmoid(z):
    s = sigmoid(z)
    return s*(1.0 - s)

def d2sigmoid(z):
    s = sigmoid(z); s1 = s*(1.0 - s)
    return s1*(1.0 - 2.0*s)

# ======================= EXACT =======================
def exact_phi(xi):
    xi = np.asarray(xi, dtype=float)
    m_idx = np.floor(xi/2.0).astype(int)
    return N0 * np.exp(-d*(xi - m_idx)) * np.power(1.0 + r, m_idx)

# ======================= SAMPLING =======================
def cheby_points_open01(m):
    t = np.cos(np.linspace(np.pi - 1e-6, 1e-6, m))
    return 0.5*(1 - t)

# ======================= INIT =======================
def strong_init(H, rng):
    scale_w = np.sqrt(2.0/(1.0 + H))
    M = np.zeros((H, 2), float)
    M[:, 0] = rng.normal(0.0, scale_w, size=H)    # w
    M[:, 1] = rng.normal(0.0, 0.25,   size=H)     # b
    D = rng.normal(0.0, 1.0, size=H)              # v
    return M, D

# ======================= 7-STEP TRAINER (per segment) =======================
def train_segment_gd(a, phi_a, beta=BETA, e_limit=E_LIMIT, max_epochs=MAX_EPOCHS, verbose=True):
    """
    Strict 7-step algorithm with explicit β-GD on residual-based loss.
    Logs initial params and post-update each epoch.
    Returns: (M, D, final_E, hist) with hist shape (T, 3H): [w(1..H), v(1..H), b(1..H)]
    """
    # segment-specific RNG for reproducible variety
    local_rng = np.random.default_rng(SEED + int(a))
    M, D = strong_init(H, local_rng)  # Step 1

    x = cheby_points_open01(M_PER)         # (0,1)
    T1 = 1.0 + d * x                       # residual helpers
    T2 = x

    hist = [np.concatenate([M[:,0], D, M[:,1]])]

    def clip(gM, gD):
        flat = np.concatenate([gM.ravel(), gD.ravel()])
        n = np.linalg.norm(flat)
        if GRAD_CLIP_NORM and n > GRAD_CLIP_NORM and n > 0:
            s = GRAD_CLIP_NORM / n
            return gM*s, gD*s
        return gM, gD

    for epoch in range(max_epochs+1):
        # Step 2: forward
        a_pre = x[:, None]*M[:,0][None,:] + M[:,1][None,:]  # (M_PER,H)
        q  = sigmoid(a_pre)
        s1 = q @ D
        q1 = dsigmoid(a_pre)

        ds1dx = np.sum((q1 * M[:,0][None,:]) * D[None,:], axis=1)

        # Step 3: residual + error (p=-d on open pieces)
        rvals = (s1 + T2*ds1dx) + d*(phi_a + T2*s1)
        E = 0.5 * float(np.mean(rvals*rvals))

        if verbose and (epoch % 200 == 0 or E <= e_limit):
            print(f"  [seg@{a:.0f}] epoch {epoch:4d}  E = {E:.3e}")

        if E <= e_limit or epoch==max_epochs:
            break

        # Steps 4–5: gradients
        q2 = d2sigmoid(a_pre)
        gD = np.zeros_like(D); gM = np.zeros_like(M)
        for j in range(H):
            wj = M[j,0]
            d_r_d_Dj = T1*q[:, j] + T2*(q1[:, j]*wj)
            d_r_d_wj = T1*(D[j]*q1[:, j]*x) + T2*D[j]*(q2[:, j]*x*wj + q1[:, j])
            d_r_d_bj = T1*(D[j]*q1[:, j])   + T2*D[j]*(q2[:, j]*wj)
            gD[j]   = np.mean(rvals * d_r_d_Dj)
            gM[j,0] = np.mean(rvals * d_r_d_wj)
            gM[j,1] = np.mean(rvals * d_r_d_bj)

        gM, gD = clip(gM, gD)

        # Step 6: β-GD update
        M -= beta * gM
        D -= beta * gD

        # Log post-update
        hist.append(np.concatenate([M[:,0], D, M[:,1]]))

    return M, D, float(E), np.array(hist)
def state(x,P,u):
    w,v,b=P.reshape(3,3)
    q=sigmoid(x[:,None]*w+b)
    y=u+x*(q@v)
    R=q@v+x*((q*(1-q)*w)@v)+d*y
    return y,R
if __name__=='__main__':
    u=N0
    errors=[]
    rows=[]
    for k in range(K_MAX+1):
        start=time.process_time()
        M,D,E,hist=train_segment_gd(2*k,u,verbose=False)
        elapsed=time.process_time()-start
        np.savetxt('logs/population_%d.csv'%k,hist,delimiter=',',header='w1,w2,w3,v1,v2,v3,b1,b2,b3',comments='')
        x=np.arange(2000)/2000
        error=state(x,hist[-1],u)[0]-exact_phi(2*k+x)
        errors.append(error)
        end=state(np.ones(1),hist[-1],u)[0][0]
        rows.append([k,u,end,len(hist)-1,E,elapsed,abs(end-exact_phi(2*k+1)),np.mean(error**2)**.5,np.abs(error).mean(),max(abs(error))])
        print(rows[-1])
        u=(1+r)*end
    np.savetxt('logs/population.csv',rows,delimiter=',',header='k,start,end,epochs,loss,cpu,endpoint_error,rmse,mae,max',comments='')
    print('pooled',np.mean(np.square(errors))**.5,np.mean(np.abs(errors)),np.max(np.abs(errors)))
