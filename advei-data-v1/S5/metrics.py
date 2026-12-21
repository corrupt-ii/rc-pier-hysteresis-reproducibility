"""Pure functions for the response and mesh metrics. No study inputs are embedded."""
from math import fsum, log2, sqrt

def nrmse_pct(observed, predicted):
    """Normalize RMSE by the maximum absolute reference response."""
    a,b=list(observed),list(predicted)
    if len(a)!=len(b) or not a or not max(map(abs,a)):
        raise ValueError('Equal nonempty series and nonzero reference peak required')
    return 100*sqrt(fsum((x-y)**2 for x,y in zip(a,b))/len(a))/max(map(abs,a))

def external_work(displacement_mm,force_N):
    """Return net work and the sum of absolute increments in J. Include the initial point."""
    u,f=list(displacement_mm),list(force_N)
    if len(u)!=len(f) or len(u)<2:
        raise ValueError('At least two paired points required')
    increments=[(f[i]+f[i-1])*(u[i]-u[i-1])/2000 for i in range(1,len(u))]
    return fsum(increments),fsum(map(abs,increments))

def conditional_gci_pct(coarse,medium,fine):
    """Fixed refinement ratio 2 and safety factor 1.25. Return None for ineligible points."""
    d1=medium-coarse
    d2=fine-medium
    if d1*d2<=0 or abs(d2)>=abs(d1) or fine==0:
        return None
    order=log2(abs(d1/d2))
    if order<1:
        return None
    return 125*abs(d2/fine)/(2**order-1)
