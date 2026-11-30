# Extensions A3 (Q31): Stan's dual averaging (gamma 0.05, kappa 0.75,
# t0 10, mu = ln(10 eps0)) on synthetic statistics, to separate the
# procedure's own bias from the kernel's. x = ln(eps / eps*).
#  - "energy slope k": Q23's error, clamp(k * x + ln(noise), -1, 1), with
#    chi-square(1) noise normalised to median 1 (a squared energy error).
#  - "accept": target 0.65 minus min(1, exp(-|dH|)), |dH| ~ |N(0, 0.6 e^2x)|.
# Prints the averaged final step relative to eps*, over seeds.
# Run: python3 da_sim.py
import math, random
def da(h, n, eps0=1.0, seed=0, target=None):
    random.seed(seed)
    mu=math.log(10*eps0); sbar=0; xbar=0; x=math.log(eps0)
    for t in range(1,n+1):
        e=h(x)
        eta=1/(t+10); sbar=(1-eta)*sbar+eta*e
        x=mu-sbar*math.sqrt(t)/0.05
        xe=t**-0.75; xbar=(1-xe)*xbar+xe*x
    return xbar
xs=0.0  # x* = ln eps* = 0
def chi2(): z=random.gauss(0,1); return z*z
def energy(slope):
    # s = target * exp(slope*(x - x*)) * chi2 / median(chi2)  (median chi2_1 = 0.455)
    return lambda x: max(-1,min(1, slope*x + math.log(chi2()/0.455)))
def accept(x):
    # acceptance ~ min(1, exp(-dH)), dH ~ |N(0, c e^{2x})| style; target 0.65
    dh=abs(random.gauss(0,1))*0.6*math.exp(2*x)
    return 0.65-min(1,math.exp(-dh))
for name,h in [("energy slope4",energy(4)),("energy slope2",energy(2)),("energy slope4 no-noise",lambda x:max(-1,min(1,4*x))),("accept",accept)]:
    r=[da(h,1000,seed=s) for s in range(40)]
    m=sum(r)/len(r); sd=(sum((v-m)**2 for v in r)/len(r))**.5
    print(f"{name:26s} xbar mean {m:+.3f} sd {sd:.3f}  (eps ratio {math.exp(m):.2f})")
print("-- 50 iterations after a restart at the right step (Stan's term buffer)")
for name,h in [("energy slope4",energy(4)),("energy slope2",energy(2)),("accept",accept)]:
    r=[da(h,50,seed=s) for s in range(200)]
    m=sum(r)/len(r); sd=(sum((v-m)**2 for v in r)/len(r))**.5
    print(f"{name:26s} xbar mean {m:+.3f} sd {sd:.3f}  (eps ratio {math.exp(m):.2f}, sd x{math.exp(sd):.2f})")
print("-- options for the energy (slope 4) statistic")
e4=energy(4)
for label,h,n in [("(b) as agreed, 50",e4,50),("(b) x0.5, 50",lambda x:0.5*e4(x),50),("(b) x0.25, 50",lambda x:0.25*e4(x),50),
                  ("(b) x0.25, 1000",lambda x:0.25*e4(x),1000),("(b), 150",e4,150),("(b), 300",e4,300)]:
    r=[da(h,n,seed=s) for s in range(200)]
    m=sum(r)/len(r); sd=(sum((v-m)**2 for v in r)/len(r))**.5
    print(f"{label:22s} eps ratio {math.exp(m):.2f}, sd x{math.exp(sd):.2f}")
