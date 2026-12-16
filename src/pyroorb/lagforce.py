"""The comet out-gassing force with a perihelion offset DT.

The Marsden model drives A1/A2/A3 with g(r) at the comet's present distance, so out-gassing is
symmetric about perihelion. Real comets peak before or after it. Yeomans & Chodas (1989) evaluate
g at the distance the comet had DT days ago, |r(t - DT)|, the A's keeping their present directions;
JPL fits DT on 45 comets. Here it is the model comet_dt, fitted when named and never chosen
automatically (ngdiscover._NG_COMET_TRIALS says why). The earlier distance is taken on the present osculating two-body orbit.

ASSIST's own force has no DT. REBOUND calls one additional-force hook per force evaluation, and
ASSIST occupies it; `attach` puts a function in its place that calls ASSIST's first (with the A's
zeroed, so everything but the out-gassing) and then adds this force.

ONE SOURCE, TWO PATHS: the force is written as scalar Python. numba compiles it and the hook (a
sweep then costs 1.3 times the plain model's); without numba the same code is called through ctypes,
35 times slower (a fit of a comet followed for decades then takes minutes). The two paths agree to rounding (tests/test_lagforce.py).

PROVENANCE: the model is Yeomans & Chodas 1989 (AJ 98, 1083); find_orb and JPL use the same
definition and sign (DT > 0: the peak follows perihelion). Written from the description, not ported.
"""
from __future__ import annotations

import ctypes
import math
import threading

import assist
import numpy as np
import rebound

GM_SUN = 2.959122082841195e-4          # au^3/day^2

try:
    from numba import njit as _njit
    COMPILED = True

    def njit(f):
        """numba's njit, its machine code kept on disk where a folder can be written: numba
        raises when neither the package's nor the user's cache folder is writable, and then
        each process compiles for itself."""
        try:
            return _njit(cache=True)(f)
        except RuntimeError:
            return _njit(f)
except Exception:                                        # optional: see the module docstring
    COMPILED = False

    def njit(f):
        return f

# Byte offsets in REBOUND's and ASSIST's C structs, read from their own ctypes declarations.
_SIM, _EXTRAS = rebound.Simulation, assist.Extras
_T, _N, _PARTICLES = _SIM.t.offset, _SIM.N.offset, _SIM._particles.offset
_SIM_EXTRAS, _HOOK = _SIM.extras.offset, _SIM._additional_forces.offset
_EPHEM, _CACHE = _EXTRAS.ephem.offset, _EXTRAS._ephem_cache.offset
_PARAMS = _EXTRAS._particle_params.offset
_STRIDE = ctypes.sizeof(rebound.Particle) // 8           # doubles per particle


def _address(function):
    return ctypes.cast(function, ctypes.c_void_p).value


# Plain integer addresses for every pointer: the one form both paths can pass.
_assist_forces = ctypes.CFUNCTYPE(None, ctypes.c_ssize_t)(
    _address(assist.clibassist.assist_additional_forces))
_assist_ephem = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_double,
    *[ctypes.c_ssize_t] * 10)(_address(assist.clibassist.assist_all_ephem))


@njit
def _stumpff(psi):
    if psi > 1e-6:
        s = math.sqrt(psi)
        return (1.0 - math.cos(s)) / psi, (s - math.sin(s)) / (s * psi)
    if psi < -1e-6:
        s = math.sqrt(-psi)
        return (1.0 - math.cosh(s)) / psi, (s - math.sinh(s)) / (s * psi)
    return 0.5 - psi / 24.0 + psi * psi / 720.0, 1.0 / 6.0 - psi / 120.0 + psi * psi / 5040.0


@njit
def distance_after(x, y, z, vx, vy, vz, dt):
    """Heliocentric distance `dt` days later on the two-body orbit of a heliocentric state."""
    r0 = math.sqrt(x * x + y * y + z * z)
    if dt == 0.0:
        return r0
    root = math.sqrt(GM_SUN)
    sigma = (x * vx + y * vy + z * vz) / root
    alpha = 2.0 / r0 - (vx * vx + vy * vy + vz * vz) / GM_SUN
    target = root * dt
    chi = target / r0
    r = r0
    for _ in range(60):
        c2, c3 = _stumpff(alpha * chi * chi)
        f = (r0 * chi + sigma * chi * chi * c2 + (1.0 - alpha * r0) * chi * chi * chi * c3 - target)
        r = (r0 + sigma * chi * (1.0 - alpha * chi * chi * c3)
             + (1.0 - alpha * r0) * chi * chi * c2)
        step = f / r
        if abs(step) > 1.0:
            step = math.copysign(1.0, step)
        chi -= step
        if abs(step) < 1e-13 * (1.0 + abs(chi)):
            break
    c2, c3 = _stumpff(alpha * chi * chi)
    return (r0 + sigma * chi * (1.0 - alpha * chi * chi * c3)
            + (1.0 - alpha * r0) * chi * chi * c2)


@njit
def _accelerate(P, Q, N, sun):
    """Add the force to the accelerations of the N particles in `P` (N x _STRIDE: x y z vx vy vz
    ax ay az ...). `Q` is what `attach` packed; `sun` is ASSIST's (GM, x, y, z, vx, vy, vz, ...)."""
    alpha, r0, nm, nn, nk = Q[7 * N], Q[7 * N + 1], Q[7 * N + 2], Q[7 * N + 3], Q[7 * N + 4]
    for j in range(N):
        a1, a2, a3, dt = Q[3 * N + 3 * j], Q[3 * N + 3 * j + 1], Q[3 * N + 3 * j + 2], Q[6 * N + j]
        x, y, z = P[j, 0] - sun[1], P[j, 1] - sun[2], P[j, 2] - sun[3]
        vx, vy, vz = P[j, 3] - sun[4], P[j, 4] - sun[5], P[j, 5] - sun[6]
        r = math.sqrt(x * x + y * y + z * z)
        s = distance_after(x, y, z, vx, vy, vz, -dt) / r0
        g = alpha * s ** (-nm) * (1.0 + s ** nn) ** (-nk)
        hx, hy, hz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
        h = math.sqrt(hx * hx + hy * hy + hz * hz)
        tx, ty, tz = hy * z - hz * y, hz * x - hx * z, hx * y - hy * x
        t = h * r
        P[j, 6] += g * (a1 * x / r + a2 * tx / t + a3 * hx / h)
        P[j, 7] += g * (a1 * y / r + a2 * ty / t + a3 * hy / h)
        P[j, 8] += g * (a1 * z / r + a2 * tz / t + a3 * hz / h)


def _interpreted_hook(sim):
    _assist_forces(sim)
    at = ctypes.c_ssize_t.from_address
    n = ctypes.c_int.from_address(sim + _N).value
    extras = at(sim + _SIM_EXTRAS).value
    sun = np.empty(10)
    q = sun.ctypes.data
    _assist_ephem(at(extras + _EPHEM).value, at(extras + _CACHE).value, 0,
                  ctypes.c_double.from_address(sim + _T).value, *[q + 8 * i for i in range(10)])
    P = np.frombuffer((ctypes.c_double * (n * _STRIDE)).from_address(at(sim + _PARTICLES).value))
    Q = np.frombuffer((ctypes.c_double * (7 * n + 5)).from_address(at(extras + _PARAMS).value))
    _accelerate(P.reshape(n, _STRIDE), Q, n, sun)


def _compile_hook():
    from numba import carray, cfunc, types
    from numba.core import cgutils
    from numba.extending import intrinsic

    @intrinsic
    def pointer(typingctx, address):
        def codegen(context, builder, sig, args):
            return builder.inttoptr(args[0], cgutils.voidptr_t)
        return types.voidptr(address), codegen

    ephem_at, cache_at, params_at = _EPHEM // 8, _CACHE // 8, _PARAMS // 8
    particles_at, extras_at = _PARTICLES // 8, _SIM_EXTRAS // 8
    n_at, t_at, stride = _N, _T, _STRIDE
    words = max(particles_at, extras_at) + 1
    extra_words = max(ephem_at, cache_at, params_at) + 1
    forces, ephem = _assist_forces, _assist_ephem

    @cfunc(types.void(types.intp))
    def hook(sim):
        forces(sim)
        w = carray(pointer(sim), (words,), np.int64)
        n = int(carray(pointer(sim + n_at), (1,), np.int32)[0])
        t = carray(pointer(sim + t_at), (1,), np.float64)[0]
        e = carray(pointer(w[extras_at]), (extra_words,), np.int64)
        sun = np.empty(10)
        q = sun.ctypes.data
        ephem(e[ephem_at], e[cache_at], 0, t, q, q + 8, q + 16, q + 24, q + 32, q + 40, q + 48,
              q + 56, q + 64, q + 72)
        _accelerate(carray(pointer(w[particles_at]), (n, stride), np.float64),
                    carray(pointer(e[params_at]), (7 * n + 5,), np.float64), n, sun)

    return hook


_lock = threading.Lock()
_hooks = {}                              # path -> (object kept alive, address)


def _hook(compiled):
    with _lock:
        if compiled not in _hooks:
            if compiled:
                f = _compile_hook()
                _hooks[compiled] = (f, f.address)
            else:
                f = ctypes.CFUNCTYPE(None, ctypes.c_ssize_t)(_interpreted_hook)
                _hooks[compiled] = (f, _address(f))
        return _hooks[compiled][1]


def attach(extras, A, dt, gr, compiled=None):
    """Give every particle of ASSIST `extras` its own A1/A2/A3 (`A`, n x 3, au/day^2) and offset
    `dt` (n, days) on the g(r) constants `gr`. `compiled` picks the path (default: numba if there)."""
    A = np.asarray(A, float).reshape(-1, 3)
    # ASSIST reads the first 3n values, its own A's: zero. The rest is for _accelerate.
    extras.particle_params = np.concatenate([
        np.zeros(A.size), A.ravel(), np.broadcast_to(np.asarray(dt, float), (len(A),)),
        [gr[k] for k in ("alpha", "r0", "nm", "nn", "nk")]])
    sim = ctypes.addressof(extras._sim.contents)
    ctypes.c_void_p.from_address(sim + _HOOK).value = _hook(COMPILED if compiled is None
                                                            else compiled)
