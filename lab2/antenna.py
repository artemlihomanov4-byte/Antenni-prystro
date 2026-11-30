import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path

f = 570e6
N = 7
lam = 3e8 / f
d = lam / 4
k = 2*np.pi / lam
def patterns(t):
    psi = k*d*(1-np.cos(t))
    h = np.abs(np.sinc(N*psi/(2*np.pi))/np.sinc(psi/(2*np.pi)))
    # Stable form of the half-wave dipole factor
    c = np.cos(t)
    a = np.pi/2 * c*c/(1+np.abs(np.sin(t)))
    e = h * np.abs(np.pi/2*c/(1+np.abs(np.sin(t)))*np.sinc(a/np.pi))
    return h, e
null = np.arccos(1-4/N)
print(f"lambda={lam:.6f} m, d={d:.6f} m, k={k:.6f} rad/m")
for i, name in enumerate(("H", "E")):
    fun = lambda t: patterns(t)[i]
    half = brentq(lambda t: fun(t)-1/np.sqrt(2), 0, null)
    peak = minimize_scalar(lambda t: -fun(t), bounds=(null,np.pi/2), method="bounded")
    print(name, "half angle", np.degrees(half), "HPBW", 2*np.degrees(half),
          "first null", np.degrees(null), "side angle", np.degrees(peak.x),
          "side amplitude", -peak.fun, "dB", 20*np.log10(-peak.fun))
out = Path(__file__).resolve().parent
t = np.linspace(0,np.pi/2,1001)
h,e = patterns(t)
fig, ax = plt.subplots()
ax.plot(np.degrees(t),h,'k-',label='H')
ax.plot(np.degrees(t),e,'k--',label='E')
ax.axhline(1/np.sqrt(2),color='gray',ls=':',label='0.707')
ax.set(xlabel='Angle (deg)',ylabel='Normalized amplitude',xlim=(0,90),ylim=(0,1.05))
ax.grid(); ax.legend(); fig.tight_layout()
fig.savefig(out/'linear.png',dpi=200)
plt.close(fig)
t = np.linspace(-np.pi/2,np.pi/2,2001)
h,e = patterns(t)
fig,ax = plt.subplots(subplot_kw={'projection':'polar'})
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
ax.set_thetamin(-90); ax.set_thetamax(90)
ax.plot(t,h,'k-',label='H'); ax.plot(t,e,'k--',label='E')
ax.plot(t,np.full_like(t,1/np.sqrt(2)),':',color='gray',label='0.707')
ax.legend(loc='lower right'); fig.savefig(out/'polar.png',dpi=200,bbox_inches='tight')
