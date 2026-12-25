import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

import argparse
import time
import jax
import jax.numpy as jnp
import numpy as np


def build_rfft_operators(N=64, dtype=jnp.float32):
    kx = jnp.fft.fftfreq(N, d=1.0 / N).astype(dtype)
    ky = jnp.fft.fftfreq(N, d=1.0 / N).astype(dtype)
    kz = jnp.fft.rfftfreq(N, d=1.0 / N).astype(dtype)
    KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2
    k2_safe = jnp.where(k2 == 0, dtype(1.0), k2)
    k_mag_safe = jnp.where(k2 == 0, dtype(1.0), jnp.sqrt(k2))
    kmax = N // 3
    dealias = (
        (jnp.abs(KX) < kmax) & (jnp.abs(KY) < kmax) & (jnp.abs(KZ) < kmax)
    ).astype(dtype)

    w_z = jnp.full((N // 2 + 1,), dtype(2.0), dtype=dtype).at[0].set(dtype(1.0))
    if N % 2 == 0:
        w_z = w_z.at[-1].set(dtype(1.0))
    w_herm = w_z[None, None, :]

    # Hermitian-safe mask: 1.0 on interior k_z modes, 0.0 on self-conjugate planes (k_z=0, N/2)
    hz = jnp.ones((N // 2 + 1,), dtype=dtype).at[0].set(dtype(0.0))
    if N % 2 == 0:
        hz = hz.at[-1].set(dtype(0.0))
    herm_phase_mask = hz[None, None, :]

    log2_k = jnp.where(k2 == 0, dtype(0.0), dtype(0.5) * jnp.log2(k2_safe))
    bin_idx = jnp.clip(
        jnp.floor(jnp.mod(log2_k, dtype(1.0)) * dtype(24.0)).astype(jnp.int32), 0, 23
    )
    active_mask = (k2 > 0).astype(dtype).reshape(-1)
    return (
        KX, KY, KZ, k2, k2_safe, k_mag_safe, dealias,
        w_herm, herm_phase_mask, log2_k, bin_idx.reshape(-1), active_mask,
    )


def init_helical_jet(N, KX, KY, KZ, k2, k2_safe, w_herm, dtype=jnp.float32, target_E=1.0):
    x = jnp.linspace(0, 2 * jnp.pi, N, endpoint=False, dtype=dtype)
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
    ux = (jnp.sin(Z) + jnp.cos(Y)) + dtype(0.25) * jnp.sin(2*X) * jnp.cos(2*Y) * jnp.cos(2*Z)
    uy = (jnp.sin(X) + jnp.cos(Z)) - dtype(0.25) * jnp.cos(2*X) * jnp.sin(2*Y) * jnp.cos(2*Z)
    uz = (jnp.sin(Y) + jnp.cos(X)) + dtype(0.25) * jnp.sin(3*Z) * jnp.cos(2*X)
    ux_k, uy_k, uz_k = jnp.fft.rfftn(ux), jnp.fft.rfftn(uy), jnp.fft.rfftn(uz)
    dot = jnp.where(k2 == 0, dtype(0.0), (KX*ux_k + KY*uy_k + KZ*uz_k) / k2_safe)
    ux_k, uy_k, uz_k = ux_k - KX*dot, uy_k - KY*dot, uz_k - KZ*dot
    norm = dtype(1.0 / (N ** 6))
    E_raw = dtype(0.5) * norm * jnp.sum(
        w_herm * (jnp.abs(ux_k)**2 + jnp.abs(uy_k)**2 + jnp.abs(uz_k)**2)
    )
    s = jnp.sqrt(dtype(target_E) / jnp.maximum(E_raw, dtype(1e-12)))
    return ux_k * s, uy_k * s, uz_k * s


def run_spinor_point(
    spinor_couple=0.0, N=64, dt=0.005, T=10.0, t_dump=8.0,
    gamma_ext=0.50, k_ext=8.0, log_every=20, floor=0.15,
    nu_cap=100.0, nu0=5e-5, gamma_sgs=2e-3, tau_j=0.25,
    kappa_uv=4.0, seed=1000, V_limit=12.0, beta_base=2.5,
    beta_dyn=0.10, beta_chiral=2.0, k_cut=10.0, tau_ema=0.05,
):
    dtype = jnp.float32
    phi = dtype((1.0 + 5.0**0.5) / 2.0)

    n_steps = int(round(T / dt))
    n_chunks = max(1, n_steps // log_every)
    step_dump = int(round(t_dump / dt))

    (
        KX, KY, KZ, k2, k2_safe, k_mag_safe, dealias,
        w_herm, herm_phase_mask, log2_k, bin_idx_flat, active_mask,
    ) = build_rfft_operators(N, dtype)
    norm = dtype(1.0 / (N ** 6))
    dt_f, nu0_f, gamma_f, tau_f = dtype(dt), dtype(nu0), dtype(gamma_sgs), dtype(tau_j)
    kmax_sq = dtype((N // 3) ** 2)
    alpha_ema = dtype(dt / (tau_ema + dt))

    ext_mask = ((k2 > 0) & (k2 <= dtype(k_ext ** 2))).astype(dtype)
    hyper_weight = (k2 / dtype(k_cut ** 2)) ** 2

    env_tri = jnp.sin(dtype(jnp.pi) * log2_k) ** 2
    env_tri_inv = jnp.cos(dtype(jnp.pi) * log2_k) ** 2
    h_main = hyper_weight * (dtype(floor) + dtype(1.0 - floor) * env_tri)
    h_bal = hyper_weight * (dtype(floor) + dtype(1.0 - floor) * env_tri_inv)

    ux0, uy0, uz0 = init_helical_jet(N, KX, KY, KZ, k2, k2_safe, w_herm, dtype)

    def project(fx, fy, fz):
        d = jnp.where(k2 == 0, dtype(0.0), (KX*fx + KY*fy + KZ*fz) / k2_safe)
        return fx - KX*d, fy - KY*d, fz - KZ*d

    def split_helical(ux_k, uy_k, uz_k):
        wx_k = 1j * (KY*uz_k - KZ*uy_k)
        wy_k = 1j * (KZ*ux_k - KX*uz_k)
        wz_k = 1j * (KX*uy_k - KY*ux_k)
        inv_2k = jnp.where(k2 == 0, dtype(0.0), dtype(0.5) / k_mag_safe)
        up = (
            dtype(0.5)*ux_k + inv_2k*wx_k,
            dtype(0.5)*uy_k + inv_2k*wy_k,
            dtype(0.5)*uz_k + inv_2k*wz_k,
        )
        um = (
            dtype(0.5)*ux_k - inv_2k*wx_k,
            dtype(0.5)*uy_k - inv_2k*wy_k,
            dtype(0.5)*uz_k - inv_2k*wz_k,
        )
        return up, um

    def rhs(ux_k, uy_k, uz_k):
        wx_k = 1j * (KY*uz_k - KZ*uy_k)
        wy_k = 1j * (KZ*ux_k - KX*uz_k)
        wz_k = 1j * (KX*uy_k - KY*ux_k)
        ux = jnp.fft.irfftn(ux_k, s=(N, N, N))
        uy = jnp.fft.irfftn(uy_k, s=(N, N, N))
        uz = jnp.fft.irfftn(uz_k, s=(N, N, N))
        wx = jnp.fft.irfftn(wx_k, s=(N, N, N))
        wy = jnp.fft.irfftn(wy_k, s=(N, N, N))
        wz = jnp.fft.irfftn(wz_k, s=(N, N, N))
        return project(
            jnp.fft.rfftn(uy*wz - uz*wy) * dealias,
            jnp.fft.rfftn(uz*wx - ux*wz) * dealias,
            jnp.fft.rfftn(ux*wy - uy*wx) * dealias,
        )

    def diag(ux_k, uy_k, uz_k):
        e_mode = w_herm * (jnp.abs(ux_k)**2 + jnp.abs(uy_k)**2 + jnp.abs(uz_k)**2)
        e_tot = jnp.maximum(jnp.sum(e_mode), dtype(1e-12))
        E = dtype(0.5) * norm * e_tot
        Z = dtype(0.5) * norm * jnp.sum(k2 * e_mode)
        p = e_mode / e_tot
        mu_k = jnp.sum(p * k2)
        V = jnp.sum(p * (k2 - mu_k)**2)
        wx_k = 1j * (KY*uz_k - KZ*uy_k)
        wy_k = 1j * (KZ*ux_k - KX*uz_k)
        wz_k = 1j * (KX*uy_k - KY*ux_k)
        hk = w_herm * (
            jnp.conj(ux_k)*wx_k + jnp.conj(uy_k)*wy_k + jnp.conj(uz_k)*wz_k
        ).real
        hk_n = jnp.where(k2 == 0, dtype(0.0), hk / k_mag_safe)
        ep = jnp.sum(jnp.maximum(e_mode + hk_n, dtype(0.0)))
        em = jnp.sum(jnp.maximum(e_mode - hk_n, dtype(0.0)))
        asym = (ep - em) / jnp.maximum(ep + em, dtype(1e-12))
        bin_e = jnp.zeros((24,), dtype=dtype).at[bin_idx_flat].add(
            e_mode.reshape(-1) * active_mask
        )
        pb = bin_e / jnp.maximum(jnp.sum(bin_e), dtype(1e-12))
        H_oct = -jnp.sum(pb * jnp.log(jnp.maximum(pb, dtype(1e-12)))) / jnp.log(dtype(24.0))
        return E, Z, V, asym, H_oct

    _, _, V0, asym0, _ = diag(ux0, uy0, uz0)

    def solver(s_key, sc_val):
        noise = jax.random.normal(jax.random.PRNGKey(s_key), (n_chunks, log_every), dtype=dtype)
        step_ids = jnp.arange(n_chunks * log_every).reshape((n_chunks, log_every))
        decay_ou = jnp.exp(-dt_f / tau_f)
        sigma_ou = jnp.sqrt(dtype(2.0 * kappa_uv) * gamma_f / tau_f) * jnp.sqrt(
            (dtype(1.0) - decay_ou**2) / jnp.maximum(dtype(2.0) / tau_f, dtype(1e-6))
        )

        def step_fn(carry, inp):
            ux_k, uy_k, uz_k, eta, Vp_prev, Vm_prev, vp_ema_prev, vm_ema_prev, W_ext = carry
            z_n, step_idx = inp
            eta_next = decay_ou * eta + sigma_ou * z_n

            # RK4 advection
            k1x, k1y, k1z = rhs(ux_k, uy_k, uz_k)
            k2x, k2y, k2z = rhs(ux_k+dtype(0.5)*dt_f*k1x, uy_k+dtype(0.5)*dt_f*k1y, uz_k+dtype(0.5)*dt_f*k1z)
            k3x, k3y, k3z = rhs(ux_k+dtype(0.5)*dt_f*k2x, uy_k+dtype(0.5)*dt_f*k2y, uz_k+dtype(0.5)*dt_f*k2z)
            k4x, k4y, k4z = rhs(ux_k+dt_f*k3x, uy_k+dt_f*k3y, uz_k+dt_f*k3z)
            ux_adv = ux_k + (dt_f / dtype(6.0)) * (k1x + dtype(2.0)*k2x + dtype(2.0)*k3x + k4x)
            uy_adv = uy_k + (dt_f / dtype(6.0)) * (k1y + dtype(2.0)*k2y + dtype(2.0)*k3y + k4y)
            uz_adv = uz_k + (dt_f / dtype(6.0)) * (k1z + dtype(2.0)*k2z + dtype(2.0)*k3z + k4z)

            (up_x, up_y, up_z), (um_x, um_y, um_z) = split_helical(ux_adv, uy_adv, uz_adv)

            ep_mode = w_herm * (jnp.abs(up_x)**2 + jnp.abs(up_y)**2 + jnp.abs(up_z)**2)
            em_mode = w_herm * (jnp.abs(um_x)**2 + jnp.abs(um_y)**2 + jnp.abs(um_z)**2)
            ep_tot = jnp.maximum(jnp.sum(ep_mode), dtype(1e-12))
            em_tot = jnp.maximum(jnp.sum(em_mode), dtype(1e-12))
            asym_curr = (ep_tot - em_tot) / jnp.maximum(ep_tot + em_tot, dtype(1e-12))

            pp = ep_mode / ep_tot
            pm = em_mode / em_tot
            mup = jnp.sum(pp * k2)
            mum = jnp.sum(pm * k2)
            Vp_curr = jnp.sum(pp * (k2 - mup)**2)
            Vm_curr = jnp.sum(pm * (k2 - mum)**2)

            vp_ema = (dtype(1.0) - alpha_ema)*vp_ema_prev + alpha_ema*((Vp_curr - Vp_prev)/dt_f)
            vm_ema = (dtype(1.0) - alpha_ema)*vm_ema_prev + alpha_ema*((Vm_curr - Vm_prev)/dt_f)

            gp = (dtype(beta_base) + dtype(beta_dyn)*jnp.maximum(dtype(0.0), vp_ema)) * jnp.log1p(
                jnp.maximum(dtype(0.0), Vp_curr/dtype(V_limit) - dtype(1.0))
            )
            gm = (dtype(beta_base) + dtype(beta_dyn)*jnp.maximum(dtype(0.0), vm_ema)) * jnp.log1p(
                jnp.maximum(dtype(0.0), Vm_curr/dtype(V_limit) - dtype(1.0))
            )

            chiral_err = asym0 - asym_curr
            gp_bal = dtype(beta_chiral) * jnp.maximum(dtype(0.0), -chiral_err)
            gm_bal = dtype(beta_chiral) * jnp.maximum(dtype(0.0), chiral_err)

            nu_p = jnp.minimum(dtype(1.0) + gp, dtype(nu_cap))
            nu_m = jnp.minimum(dtype(1.0) + gm, dtype(nu_cap))
            nu_p_inv = jnp.minimum(dtype(1.0) + gp_bal, dtype(nu_cap))
            nu_m_inv = jnp.minimum(dtype(1.0) + gm_bal, dtype(nu_cap))

            base_damp = nu0_f*k2 + gamma_f*(dtype(1.0) + eta_next)*(k2/kmax_sq)*dtype(100.0)
            damp_p = jnp.exp(-jnp.clip(
                (base_damp + nu0_f*k2*((nu_p - dtype(1.0))*h_main + (nu_p_inv - dtype(1.0))*h_bal))*dt_f,
                dtype(-2.0), dtype(5.0)
            ))
            damp_m = jnp.exp(-jnp.clip(
                (base_damp + nu0_f*k2*((nu_m - dtype(1.0))*h_main + (nu_m_inv - dtype(1.0))*h_bal))*dt_f,
                dtype(-2.0), dtype(5.0)
            ))

            up_x, up_y, up_z = up_x*damp_p, up_y*damp_p, up_z*damp_p
            um_x, um_y, um_z = um_x*damp_m, um_y*damp_m, um_z*damp_m

            # Hermitian-safe unitary counter-rotating spinor phase twist
            t_curr = step_idx.astype(dtype) * dt_f
            theta_scalar = sc_val * jnp.sin(dtype(2.0 * jnp.pi) * t_curr / (phi * phi))
            theta = theta_scalar * herm_phase_mask
            phase_p = jnp.exp(1j * theta)
            phase_m = jnp.exp(-1j * theta)
            ux_new = up_x * phase_p + um_x * phase_m
            uy_new = up_y * phase_p + um_y * phase_m
            uz_new = up_z * phase_p + um_z * phase_m

            nu_peak = jnp.maximum(jnp.maximum(nu_p, nu_m), jnp.maximum(nu_p_inv, nu_m_inv))

            # Pulsed coherent extraction during dump phase (t >= t_dump)
            is_dump = (step_idx >= step_dump).astype(dtype)
            ext_factor = jnp.exp(-is_dump * dtype(gamma_ext) * dt_f * ext_mask)
            e_before_ext = w_herm * (jnp.abs(ux_new)**2 + jnp.abs(uy_new)**2 + jnp.abs(uz_new)**2)
            ux_new, uy_new, uz_new = ux_new*ext_factor, uy_new*ext_factor, uz_new*ext_factor
            e_after_ext = w_herm * (jnp.abs(ux_new)**2 + jnp.abs(uy_new)**2 + jnp.abs(uz_new)**2)

            dW = dtype(0.5) * norm * jnp.sum(e_before_ext - e_after_ext)
            P_inst = dW / dt_f
            return (ux_new, uy_new, uz_new, eta_next, Vp_curr, Vm_curr, vp_ema, vm_ema, W_ext + dW), (nu_peak, P_inst)

        def chunk_fn(carry, inp_chunk):
            carry, (nu_m, p_inst) = jax.lax.scan(step_fn, carry, inp_chunk)
            return carry, (*diag(carry[0], carry[1], carry[2]), carry[8], nu_m[-1], jnp.max(p_inst))

        init_carry = (ux0, uy0, uz0, dtype(0.0), V0, V0, dtype(0.0), dtype(0.0), dtype(0.0))
        _, outs = jax.lax.scan(chunk_fn, init_carry, (noise, step_ids))
        return outs

    t0 = time.perf_counter()
    res = jax.jit(solver)(seed, dtype(spinor_couple))
    jax.block_until_ready(res)
    return time.perf_counter() - t0, *(np.array(x) for x in res)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unitary counter-rotating spinor phase twist repro")
    parser.add_argument("--n", type=int, default=64, help="Grid resolution N (N^3)")
    parser.add_argument("--T", type=float, default=10.0, help="Total simulation time")
    parser.add_argument("--t-dump", type=float, default=8.0, help="Start of extraction window")
    parser.add_argument(
        "--sweeps", type=float, nargs="+",
        default=[0.0, 0.006, 0.008, 0.010, 0.012, 0.014],
        help="List of spinor_couple values to test (include 0.0 for baseline)"
    )
    args = parser.parse_args()

    print("JAX devices:", jax.devices())
    print(f"\n--- Spinor Twist Repro (N={args.n}^3, hold=[0,{args.t_dump}], dump=[{args.t_dump},{args.T}]) ---")
    header = (
        f"{'eps_spin':>9} | {'Wall(s)':>7} | {'W_ext':>7} | {'dW(%)':>7} | "
        f"{'Z(T)':>7} | {'dZ(%)':>7} | {'H_oct':>6} | {'nu_max':>7}"
    )
    print(header)
    print("-" * len(header))

    base_W, base_Z = None, None
    for sc in args.sweeps:
        dt_w, E, Z, V, asym, H_oct, W_ext, nu_m, p_max = run_spinor_point(
            spinor_couple=sc, N=args.n, T=args.T, t_dump=args.t_dump
        )
        w_val, z_val = float(W_ext[-1]), float(Z[-1])
        if sc == 0.0 or base_W is None:
            base_W, base_Z = w_val, z_val
            dw_str, dz_str = "  base ", "  base "
        else:
            dw_pct = 100.0 * (w_val - base_W) / max(abs(base_W), 1e-12)
            dz_pct = 100.0 * (z_val - base_Z) / max(abs(base_Z), 1e-12)
            dw_str = f"{dw_pct:+6.2f}%"
            dz_str = f"{dz_pct:+6.1f}%"

        print(
            f"{sc:9.4f} | {dt_w:7.1f} | {w_val:7.4f} | {dw_str:>7} | "
            f"{z_val:7.2f} | {dz_str:>7} | {float(H_oct[-1]):6.4f} | {float(nu_m.max()):6.2f}x"
        )