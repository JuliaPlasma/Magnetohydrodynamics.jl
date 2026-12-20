# Decoupled Crank-Nicolson JOREK viscous substep with 2x2 Rayleigh-Ritz Galerkin projection
# and symmetric MetriplecticStrangSplitting integrator for MetriplecticMHDPotential.

# ---------------------------------------------------------------------------
# Zero-allocation tuple dispatch for JorekViscosity terms inside dissipation
# ---------------------------------------------------------------------------

@inline _has_any_jorek(::Nothing) = false
@inline _has_any_jorek(d::JorekViscosity) = !iszero(d.eta)
@inline _has_any_jorek(::AbstractMetriplecticDissipation) = false
@inline _has_any_jorek(c::CompositeDissipation) = any(_has_any_jorek, c.operators)

@inline _is_pure_jorek_or_nothing(::Nothing) = true
@inline _is_pure_jorek_or_nothing(::JorekViscosity) = true
@inline _is_pure_jorek_or_nothing(::AbstractMetriplecticDissipation) = false
@inline function _is_pure_jorek_or_nothing(c::CompositeDissipation)
    return all(_is_pure_jorek_or_nothing, c.operators)
end

@inline function _add_jorek_B_op!(
        out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        ::Nothing, ::Nothing,
        phi::AbstractMatrix{T}
) where {T}
    return out
end

@inline function _add_jorek_B_op!(
        out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        ::AbstractMetriplecticDissipation, diss_work,
        phi::AbstractMatrix{T}
) where {T}
    return out
end

function _add_jorek_B_op!(
        out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi::AbstractMatrix{T}
) where {T}
    iszero(diss.eta) && return out
    ds = dw.scratch
    k = diss.order
    _mt_apply_A1_power!(ds.u_cur, phi, k, dw, model.M_Z_dir_T, ds)
    _apply_mass!(ds.u_next, ds.tmp_d1, model.M_R_dir_mu, model.M_Z_dir_T, ds.u_cur)
    _mt_apply_A1T_power!(
        ds.tmp_d2, ds.u_next, k, dw.M_R_r3, dw.K_R_r3, model.M_Z_dir_T, dw.K_Z_dir_T,
        dw.M_V_dir, ds.tmp_d1, ds.du_cur, ds.work_V)
    eta = diss.eta
    @inbounds for idx in eachindex(out, ds.tmp_d2)
        out[idx] += eta * ds.tmp_d2[idx]
    end
    return out
end

@inline function _apply_composite_jorek_B!(
        ::Tuple{}, ::Tuple{}, out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T}, phi::AbstractMatrix{T}
) where {T}
    return out
end

@inline function _apply_composite_jorek_B!(
        ops::Tuple, works::Tuple, out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T}, phi::AbstractMatrix{T}
) where {T}
    _add_jorek_B_op!(out, model, first(ops), first(works), phi)
    return _apply_composite_jorek_B!(Base.tail(ops), Base.tail(works), out, model, phi)
end

@inline function _add_jorek_B_op!(
        out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        diss::CompositeDissipation,
        diss_work::Tuple,
        phi::AbstractMatrix{T}
) where {T}
    return _apply_composite_jorek_B!(diss.operators, diss_work, out, model, phi)
end

@inline function _add_jorek_heat_quad!(
        Q_q::Matrix{T},
        model::MetriplecticMHDPotential{T},
        ::Nothing, ::Nothing,
        phibar::AbstractMatrix{T},
        dt::T
) where {T}
    return Q_q
end

@inline function _add_jorek_heat_quad!(
        Q_q::Matrix{T},
        model::MetriplecticMHDPotential{T},
        ::AbstractMetriplecticDissipation, diss_work,
        phibar::AbstractMatrix{T},
        dt::T
) where {T}
    return Q_q
end

function _add_jorek_heat_quad!(
        Q_q::Matrix{T},
        model::MetriplecticMHDPotential{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phibar::AbstractMatrix{T},
        dt::T
) where {T}
    iszero(diss.eta) && return Q_q
    fs_d = model.space.algebraic.phi
    ds = dw.scratch
    _mt_apply_A1_power!(ds.u_cur, phibar, diss.order, dw, model.M_Z_dir_T, ds)
    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, ds.u_cur)
    LinearAlgebra.mul!(ds.u_q, ds.tmp_qR_d, fs_d.Y0)
    k_dt = exponent(dt)
    k_eta = exponent(diss.eta)
    m_dt_eta = ldexp(dt, -k_dt) * ldexp(diss.eta, -k_eta)
    k_dt_eta = k_dt + k_eta
    u_q = ds.u_q
    @inbounds for idx in eachindex(Q_q, u_q)
        uv = u_q[idx]
        if iszero(uv)
            continue
        elseif !isfinite(uv)
            Q_q[idx] += uv * uv
        else
            k_u = exponent(uv)
            m_u = ldexp(uv, -k_u)
            Q_q[idx] += ldexp((m_dt_eta * m_u) * m_u, k_dt_eta + 2 * k_u)
        end
    end
    return Q_q
end

@inline function _apply_composite_jorek_heat!(
        ::Tuple{}, ::Tuple{}, Q_q::Matrix{T},
        model::MetriplecticMHDPotential{T}, phibar::AbstractMatrix{T}, dt::T
) where {T}
    return Q_q
end

@inline function _apply_composite_jorek_heat!(
        ops::Tuple, works::Tuple, Q_q::Matrix{T},
        model::MetriplecticMHDPotential{T}, phibar::AbstractMatrix{T}, dt::T
) where {T}
    _add_jorek_heat_quad!(Q_q, model, first(ops), first(works), phibar, dt)
    return _apply_composite_jorek_heat!(
        Base.tail(ops), Base.tail(works), Q_q, model, phibar, dt)
end

@inline function _add_jorek_heat_quad!(
        Q_q::Matrix{T},
        model::MetriplecticMHDPotential{T},
        diss::CompositeDissipation,
        diss_work::Tuple,
        phibar::AbstractMatrix{T},
        dt::T
) where {T}
    return _apply_composite_jorek_heat!(diss.operators, diss_work, Q_q, model, phibar, dt)
end

# Apply A_LHS * v = (S_m + (dt / 2) * B_eta) * v into out (requires w.coeff_q precomputed).
function _viscous_apply_lhs!(
        out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        v::AbstractMatrix{T},
        dt::T
) where {T}
    w = model.work
    _mt_apply_S_m_precomputed!(out, model, v, w; add = false)
    fill!(w.tmp_d, zero(T))
    _add_jorek_B_op!(w.tmp_d, model, model.dissipation, model.diss_work, v)
    half_dt = inv(convert(T, 2)) * dt
    tmp_d = w.tmp_d
    @inbounds for idx in eachindex(out, tmp_d)
        out[idx] += half_dt * tmp_d[idx]
    end
    return out
end

# Apply b_RHS = (S_m - (dt / 2) * B_eta) * phi0 into out (requires w.coeff_q precomputed).
function _viscous_apply_rhs!(
        out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        phi0::AbstractMatrix{T},
        dt::T
) where {T}
    w = model.work
    _mt_apply_S_m_precomputed!(out, model, phi0, w; add = false)
    fill!(w.tmp_d, zero(T))
    _add_jorek_B_op!(w.tmp_d, model, model.dissipation, model.diss_work, phi0)
    half_dt = inv(convert(T, 2)) * dt
    tmp_d = w.tmp_d
    @inbounds for idx in eachindex(out, tmp_d)
        out[idx] -= half_dt * tmp_d[idx]
    end
    return out
end

# Exponent-scaled vector normalization: dst = src / nv without forming inv(nv) (subnormal-safe).
@inline function _viscous_normalize_scaled!(
        dst::AbstractArray{T}, src::AbstractArray{T}, nv::T
) where {T <: AbstractFloat}
    kv = exponent(nv)
    sv = ldexp(nv, -kv)
    @inbounds for idx in eachindex(dst, src)
        dst[idx] = ldexp(src[idx], -kv) / sv
    end
    return dst
end

# Orthonormalized 2x2 Rayleigh-Ritz Galerkin projection onto span{phi0, phi_tilde}.
# Uses pw.r (q1), pw.z (q2), pw.p (w1), pw.Ap (w2). Returns effective subspace dim (0, 1, or 2).
function _viscous_rayleigh_ritz_project!(
        phi_out::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        phi0::AbstractMatrix{T},
        phi_tilde::AbstractMatrix{T},
        b_rhs::AbstractMatrix{T},
        dt::T
) where {T}
    n1 = convert(T, LinearAlgebra.norm(phi0))
    if !isfinite(n1) || iszero(n1)
        fill!(phi_out, zero(T))
        return 0
    end

    pw = model.pcg_work
    q1 = pw.r
    q2 = pw.z
    w1 = pw.p
    w2 = pw.Ap

    _viscous_normalize_scaled!(q1, phi0, n1)
    _viscous_apply_lhs!(w1, model, q1, dt)
    a11 = convert(T, LinearAlgebra.dot(q1, w1))
    b1 = convert(T, LinearAlgebra.dot(q1, b_rhs))
    if !(isfinite(a11) && a11 > zero(T) && isfinite(b1))
        fill!(phi_out, zero(T))
        return 0
    end
    k1 = exponent(a11)
    c1_1d = ldexp(b1, -k1) / ldexp(a11, -k1)
    if !isfinite(c1_1d)
        fill!(phi_out, zero(T))
        return 0
    end

    # Modified Gram-Schmidt with one re-orthogonalization pass against q1
    n_tilde = convert(T, LinearAlgebra.norm(phi_tilde))
    proj1 = convert(T, LinearAlgebra.dot(q1, phi_tilde))
    @inbounds for idx in eachindex(q2, phi_tilde, q1)
        q2[idx] = phi_tilde[idx] - proj1 * q1[idx]
    end
    proj2 = convert(T, LinearAlgebra.dot(q1, q2))
    @inbounds for idx in eachindex(q2, q1)
        q2[idx] -= proj2 * q1[idx]
    end
    n_perp = convert(T, LinearAlgebra.norm(q2))

    deg_tol = convert(T, 16) * eps(T)
    if !(isfinite(n_perp) && n_perp > deg_tol * max(n_tilde, zero(T)) && !iszero(n_perp))
        # Degenerate 1D subspace: phi_tilde || phi0 or phi_tilde == 0
        @inbounds for idx in eachindex(phi_out, q1)
            phi_out[idx] = c1_1d * q1[idx]
        end
        return 1
    end

    _viscous_normalize_scaled!(q2, q2, n_perp)
    _viscous_apply_lhs!(w2, model, q2, dt)
    half = inv(convert(T, 2))
    a12 = half * convert(T, LinearAlgebra.dot(q1, w2)) +
          half * convert(T, LinearAlgebra.dot(q2, w1))
    a22 = convert(T, LinearAlgebra.dot(q2, w2))
    b2 = convert(T, LinearAlgebra.dot(q2, b_rhs))

    if !(isfinite(a22) && a22 > zero(T) && isfinite(a12) && isfinite(b2))
        @inbounds for idx in eachindex(phi_out, q1)
            phi_out[idx] = c1_1d * q1[idx]
        end
        return 1
    end

    # Rescale 2x2 Gram scalars by exact power of two so Cholesky d2 never underflows/overflows
    k_g = a22 > a11 ? exponent(a22) : exponent(a11)
    a11_s = ldexp(a11, -k_g)
    a12_s = ldexp(a12, -k_g)
    a22_s = ldexp(a22, -k_g)
    b1_s = ldexp(b1, -k_g)
    b2_s = ldexp(b2, -k_g)
    if !(isfinite(a11_s) && a11_s > zero(T))
        @inbounds for idx in eachindex(phi_out, q1)
            phi_out[idx] = c1_1d * q1[idx]
        end
        return 1
    end

    L11 = sqrt(a11_s)
    L21 = a12_s / L11
    d2 = a22_s - L21 * L21
    if !(isfinite(d2) && d2 > deg_tol * a22_s && a22_s > zero(T))
        # Numerically rank-1 A_LHS Gram matrix: fall back cleanly to 1D projection
        @inbounds for idx in eachindex(phi_out, q1)
            phi_out[idx] = c1_1d * q1[idx]
        end
        return 1
    end

    L22 = sqrt(d2)
    y1 = b1_s / L11
    y2 = (b2_s - L21 * y1) / L22
    c2 = y2 / L22
    c1 = (y1 - L21 * c2) / L11
    if !(isfinite(c1) && isfinite(c2))
        @inbounds for idx in eachindex(phi_out, q1)
            phi_out[idx] = c1_1d * q1[idx]
        end
        return 1
    end
    @inbounds for idx in eachindex(phi_out, q1, q2)
        phi_out[idx] = c1 * q1[idx] + c2 * q2[idx]
    end
    return 2
end

# Evaluate scaled lumped positive discrete-gradient heating residual and hybrid log-residual:
#   dx_phys = 2^k_m * dx_hat,  d_phys = 2^k_bar * d_s,  dx_phys_I * d_phys_I = q_load_I.
# Reads w.m2_q (scaled m_s), w.st_q (log(T0_q)), w.st2_q (T0_q), w.load_hm (q_load).
# Writes d_s_out, q_dTbar_s_out, rlog_out, glin_out, and optionally th_q_out.
function _viscous_eval_heat_res!(
        rlog_out::Matrix{T},
        glin_out::Matrix{T},
        d_s_out::Matrix{T},
        q_dTbar_s_out::Matrix{T},
        th_q_out::Union{Nothing, Matrix{T}},
        dx_hat::Matrix{T},
        model::MetriplecticMHDPotential{T},
        k_m::Int,
        k_q::Int,
        q_norm_s::T
) where {T}
    fs_f = model.space.dynamical.m
    w = model.work
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dx_hat)
    LinearAlgebra.mul!(w.dst_q, w.tmp_qR_f, fs_f.Y0)

    gm1 = model.gamma - one(T)
    two = convert(T, 2)
    half = inv(two)
    ln2 = log(two)
    log_phys_max = log(floatmax(T))
    m_s = w.m2_q
    log_T0_q = w.st_q
    T0_q = w.st2_q
    dst_q = w.dst_q
    W_w = fs_f.W_weighted
    q_Tbar_s = w.q_buf3

    min_log_T = convert(T, Inf)
    max_log_T = convert(T, -Inf)
    @inbounds for idx in eachindex(dst_q, m_s, log_T0_q)
        th = gm1 * (dst_q[idx] / m_s[idx])
        isfinite(th) || return false, 0, convert(T, Inf), convert(T, Inf), false
        lT0 = log_T0_q[idx]
        log_T1 = lT0 + th
        if !(isfinite(log_T1) && log_T1 <= log_phys_max)
            return false, 0, convert(T, Inf), convert(T, Inf), false
        end
        if th_q_out !== nothing
            th_q_out[idx] = th
        end
        mT = log_T1 > lT0 ? log_T1 : lT0
        if mT > max_log_T
            max_log_T = mT
        end
        if mT < min_log_T
            min_log_T = mT
        end
    end

    emax_fp = exponent(floatmax(T))
    esub_fp = exponent(nextfloat(zero(T)))
    e_hi = clamp(round(Int, max_log_T / ln2), esub_fp, emax_fp)
    e_lo = clamp(round(Int, min_log_T / ln2), esub_fp, emax_fp)
    k_bar = _pos_scale_exp(e_lo, e_hi, T)
    k_bar_ln2 = convert(T, k_bar) * ln2

    @inbounds for idx in eachindex(q_Tbar_s, q_dTbar_s_out, m_s, log_T0_q, T0_q, dst_q, W_w)
        alpha_s = gm1 / m_s[idx]
        half_th = (half * gm1) * (dst_q[idx] / m_s[idx])
        T0_s = ldexp(T0_q[idx], -k_bar)
        ww = W_w[idx]
        if abs(half_th) <= one(T)
            sc, dsc = _sinhc_and_deriv(half_th)
            ef = exp(half_th)
            wT = T0_s * ef * ww
            tb_w = wT * sc
            dtb_w = wT * (half * alpha_s) * (sc + dsc)
        elseif half_th > one(T)
            th = two * half_th
            log_T1_s = log_T0_q[idx] + th - k_bar_ln2
            T1_s = exp(log_T1_s)
            inv_th = inv(th)
            tb_w = ((T1_s - T0_s) * inv_th) * ww
            dtb_w = (alpha_s * (((th - one(T)) * T1_s + T0_s) * (inv_th * inv_th))) * ww
        else
            th = two * half_th
            e_th = exp(th)
            inv_th = inv(th)
            tb_w = (T0_s * ((e_th - one(T)) * inv_th)) * ww
            dtb_w = (alpha_s * T0_s *
                     (((th - one(T)) * e_th + one(T)) * (inv_th * inv_th))) *
                    ww
        end
        if !(isfinite(tb_w) && isfinite(dtb_w))
            return false, k_bar, convert(T, Inf), convert(T, Inf), false
        end
        q_Tbar_s[idx] = tb_w
        q_dTbar_s_out[idx] = dtb_w
    end

    LinearAlgebra.mul!(w.tmp_qR_f, q_Tbar_s, fs_f.Y0T)
    LinearAlgebra.mul!(d_s_out, fs_f.X0, w.tmp_qR_f)

    q_load = w.load_hm
    e_shift = k_m + k_bar
    e_shift_ln2 = convert(T, e_shift) * ln2
    use_lin = true
    lin_ssq = zero(T)
    lin_inf = false
    log_ssq = zero(T)
    # Use max-scaled norm accumulation so squaring never overflows/underflows
    max_lin = zero(T)
    max_log = zero(T)

    @inbounds for idx in eachindex(rlog_out, glin_out, dx_hat, d_s_out, q_load)
        qi = q_load[idx]
        if qi <= zero(T)
            rlog_out[idx] = zero(T)
            glin_out[idx] = zero(T)
            continue
        end
        dxi = dx_hat[idx]
        di = d_s_out[idx]
        if !(isfinite(dxi) && isfinite(di) && di > zero(T))
            return false, k_bar, convert(T, Inf), convert(T, Inf), false
        end
        if dxi <= zero(T)
            dx_phys_need = ldexp(ldexp(qi, -k_q) / di, k_q - k_bar)
            if iszero(dxi) && iszero(dx_phys_need)
                rlog_out[idx] = zero(T)
                glin_out[idx] = zero(T)
                continue
            end
            return false, k_bar, convert(T, Inf), convert(T, Inf), false
        end
        wi = ldexp(qi, -k_q) / q_norm_s
        rlog = log(dxi) + log(di) + e_shift_ln2 - log(qi)
        isfinite(rlog) || return false, k_bar, convert(T, Inf), convert(T, Inf), false
        if abs(rlog) <= half
            k_dx = exponent(dxi)
            k_ds = exponent(di)
            k_qi = exponent(qi)
            prod_m = ldexp(dxi, -k_dx) * ldexp(di, -k_ds)
            q_m = ldexp(qi, -k_qi)
            ratio = ldexp(prod_m, k_dx + k_ds + e_shift - k_qi) / q_m
            glin = ratio - one(T)
            rlog_e = log1p(glin)
            rlog_out[idx] = rlog_e
            glin_out[idx] = glin
            al = abs(wi * glin)
            ar = abs(rlog_e)
            if al > max_lin
                max_lin = al
            end
            if ar > max_log
                max_log = ar
            end
        else
            if wi > eps(T)
                use_lin = false
            end
            rlog_out[idx] = rlog
            if rlog < zero(T)
                glin = expm1(rlog)
                glin_out[idx] = glin
                al = abs(wi * glin)
                if al > max_lin
                    max_lin = al
                end
            else
                if wi > zero(T) && log(wi) + rlog < log_phys_max - two
                    glin = expm1(rlog)
                    glin_out[idx] = glin
                    al = abs(wi * glin)
                    if isfinite(al)
                        if al > max_lin
                            max_lin = al
                        end
                    else
                        lin_inf = true
                    end
                else
                    glin_out[idx] = convert(T, Inf)
                    if wi > zero(T)
                        lin_inf = true
                    end
                end
            end
            ar = abs(rlog)
            if ar > max_log
                max_log = ar
            end
        end
    end

    if !lin_inf && max_lin > zero(T)
        k_ml = exponent(max_lin)
        s_ml = ldexp(max_lin, -k_ml)
        @inbounds for idx in eachindex(glin_out, q_load)
            qi = q_load[idx]
            qi <= zero(T) && continue
            wi = ldexp(qi, -k_q) / q_norm_s
            v = ldexp(wi * glin_out[idx], -k_ml) / s_ml
            lin_ssq += v * v
        end
        rn_lin_rel = max_lin * sqrt(lin_ssq)
    else
        rn_lin_rel = lin_inf ? convert(T, Inf) : zero(T)
    end

    if max_log > zero(T)
        k_mg = exponent(max_log)
        s_mg = ldexp(max_log, -k_mg)
        @inbounds for idx in eachindex(rlog_out, q_load)
            qi = q_load[idx]
            qi <= zero(T) && continue
            v = ldexp(rlog_out[idx], -k_mg) / s_mg
            log_ssq += v * v
        end
        merit_log = max_log * sqrt(log_ssq)
    else
        merit_log = zero(T)
    end

    return true, k_bar, rn_lin_rel, merit_log, use_lin
end

# Compute the iterative-refinement remainder rhs_rem = rhs_orig - (del / dx + M_s * del / d_s)
# and return its norm without allocating.
@inline function _viscous_heat_ir_rem!(
        rhs_rem::Matrix{T},
        d_s_trial::Matrix{T},
        rhs_orig::Matrix{T},
        del_acc::Matrix{T},
        dx::Matrix{T},
        d_s_cur::Matrix{T},
        q_load::Matrix{T},
        q_dTbar_cur::Matrix{T},
        k_d::Int,
        fs_f,
        w
) where {T}
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, del_acc)
    LinearAlgebra.mul!(w.dm_q, w.tmp_qR_f, fs_f.Y0)
    @inbounds for q in eachindex(w.dm_q, q_dTbar_cur)
        w.dm_q[q] *= ldexp(q_dTbar_cur[q], -k_d)
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.dm_q, fs_f.Y0T)
    LinearAlgebra.mul!(d_s_trial, fs_f.X0, w.tmp_qR_f)
    @inbounds for idx in eachindex(
        rhs_rem, rhs_orig, del_acc, dx, d_s_trial, d_s_cur, q_load)
        qi = q_load[idx]
        dxi = dx[idx]
        di = d_s_cur[idx]
        if qi > zero(T) && dxi > zero(T) && di > zero(T)
            di_s = ldexp(di, -k_d)
            rhs_rem[idx] = rhs_orig[idx] -
                           (del_acc[idx] / dxi + d_s_trial[idx] / di_s)
        else
            rhs_rem[idx] = zero(T)
        end
    end
    return convert(T, LinearAlgebra.norm(rhs_rem))
end

# Solve dx_I * d_I(dx) = q_load_I for dx >= 0 into w.H_m_hat with 0 allocations using
# exact coupled SPD Newton-CG in scaled coordinates with hybrid log-residual for extreme heating.
# Returns (status, iterations).
function _viscous_solve_heating!(
        model::MetriplecticMHDPotential{T}, m_prev::AbstractMatrix{T}
) where {T}
    fs_f = model.space.dynamical.m
    w = model.work
    q_load = w.load_hm
    q_norm = convert(T, LinearAlgebra.norm(q_load))
    dx = w.H_m_hat
    isfinite(q_norm) || return GeometricSolvers.NONFINITE, 0
    if iszero(q_norm)
        fill!(dx, zero(T))
        return GeometricSolvers.SUCCESS, 0
    end

    gm1 = model.gamma - one(T)
    two = convert(T, 2)
    half = inv(two)
    ln2 = log(two)
    log_phys_max = log(floatmax(T))

    m_q = w.m_q
    T0_q = w.st2_q
    W_w = fs_f.W_weighted

    # Scale m_q by 2^(-k_m) into w.m2_q and T0_q by 2^(-k_T0), caching log(T0_q) in w.st_q
    m_min = convert(T, Inf)
    m_max = zero(T)
    T0_min = convert(T, Inf)
    T0_max = zero(T)
    @inbounds for idx in eachindex(m_q, T0_q)
        mv = m_q[idx]
        tv = T0_q[idx]
        if mv < m_min
            m_min = mv
        end
        if mv > m_max
            m_max = mv
        end
        if tv < T0_min
            T0_min = tv
        end
        if tv > T0_max
            T0_max = tv
        end
    end
    (isfinite(m_min) && m_min > zero(T) && isfinite(m_max) && m_max > zero(T) &&
     isfinite(T0_min) && T0_min > zero(T) && isfinite(T0_max) && T0_max > zero(T)) ||
        return GeometricSolvers.NONFINITE, 0
    k_m = _pos_scale_exp(exponent(m_min), exponent(m_max), T)
    k_T0 = _pos_scale_exp(exponent(T0_min), exponent(T0_max), T)
    k_q = exponent(q_norm)
    q_norm_s = ldexp(q_norm, -k_q)

    m_s = w.m2_q
    log_T0_q = w.st_q
    q_T0 = w.q_buf3
    q_a0 = w.q_buf4
    @inbounds for idx in eachindex(m_s, log_T0_q, q_T0, q_a0, m_q, T0_q, W_w)
        ms = ldexp(m_q[idx], -k_m)
        ts = ldexp(T0_q[idx], -k_T0)
        m_s[idx] = ms
        log_T0_q[idx] = log(T0_q[idx])
        tw = ts * W_w[idx]
        q_T0[idx] = tw
        q_a0[idx] = tw * (gm1 / ms)
    end

    # Initial guess in scaled dx_hat = 2^(-k_m) * dx:
    # For large heating (global theta0 > 4) with strictly positive quadrature density m_q > 0,
    # initializing dx_hat proportional to positive m coefficients (clamping non-positive B-spline
    # control coefficients to m_floor = 1e-2 * min_m_s and deflating support overshoots) keeps
    # th_q <= theta0 at iteration 0.
    d0_s = w.load_T
    a0_s = w.tmp_f2
    LinearAlgebra.mul!(w.tmp_qR_f, q_T0, fs_f.Y0T)
    LinearAlgebra.mul!(d0_s, fs_f.X0, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, q_a0, fs_f.Y0T)
    LinearAlgebra.mul!(a0_s, fs_f.X0, w.tmp_qR_f)

    min_m_s = ldexp(m_min, -k_m)
    m_floor = convert(T, 1e-2) * min_m_s
    has_nonpos_m = false
    sum_q_s = zero(T)
    sum_md_s = zero(T)
    @inbounds for idx in eachindex(q_load, m_prev, d0_s)
        qi = q_load[idx]
        if qi > zero(T)
            sum_q_s += ldexp(qi, -k_q)
            mi = m_prev[idx]
            if mi > zero(T)
                mi_s = ldexp(mi, -k_m)
            else
                has_nonpos_m = true
                mi_s = m_floor
            end
            sum_md_s += mi_s * d0_s[idx]
        end
    end

    use_const_theta = false
    theta0 = zero(T)
    if sum_q_s > zero(T) && sum_md_s > zero(T)
        l_ratio = log(gm1) + log(sum_q_s) - log(sum_md_s) +
                  convert(T, k_q - k_m - k_T0) * ln2
        if isfinite(l_ratio) && l_ratio > convert(T, 4)
            theta0 = l_ratio > convert(T, 30) ? l_ratio : log1p(exp(l_ratio))
            use_const_theta = isfinite(theta0) && theta0 > zero(T)
        end
    end

    if use_const_theta
        fac_m = theta0 / gm1
        @inbounds for idx in eachindex(dx, q_load, m_prev)
            if q_load[idx] > zero(T)
                mi = m_prev[idx]
                mi_s = mi > zero(T) ? ldexp(mi, -k_m) : m_floor
                dx[idx] = fac_m * mi_s
            else
                dx[idx] = zero(T)
            end
        end
        # When B-spline control coefficients have negative ringing while m_q > 0, replacing
        # non-positive entries with m_floor > 0 locally overshoots dst_q / m_s above theta0 / gm1.
        # Deflate each affected DOF by the maximum overshoot on its B-spline support so
        # th_q <= theta0 everywhere at iteration 0 without creating an exponential corner spike.
        if has_nonpos_m
            LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dx)
            LinearAlgebra.mul!(w.dst_q, w.tmp_qR_f, fs_f.Y0)
            X0 = fs_f.X0
            Y0 = fs_f.Y0
            nR_f, nZ_f = size(dx)
            Q_R, Q_Z = size(w.dst_q)
            @inbounds for j in 1:nZ_f, i in 1:nR_f

                rmax = one(T)
                for qZ in 1:Q_Z
                    Y0[j, qZ] > zero(T) || continue
                    for qR in 1:Q_R
                        X0[i, qR] > zero(T) || continue
                        r_q = (gm1 * (w.dst_q[qR, qZ] / m_s[qR, qZ])) / theta0
                        if r_q > rmax
                            rmax = r_q
                        end
                    end
                end
                dx[i, j] /= rmax
            end
        end
    else
        e_init_ln2 = convert(T, k_m + k_T0) * ln2
        @inbounds for idx in eachindex(dx, q_load, d0_s, a0_s)
            qi = q_load[idx]
            if qi <= zero(T)
                dx[idx] = zero(T)
            else
                di = d0_s[idx]
                ai = a0_s[idx]
                if ai > zero(T) && di > zero(T)
                    l_arg = log(ai) + log(qi) - two * log(di) - e_init_ln2
                    if !isfinite(l_arg)
                        return GeometricSolvers.NONFINITE, 0
                    elseif l_arg < convert(T, -30)
                        dx[idx] = ldexp(ldexp(qi, -k_q) / di, k_q - k_m - k_T0)
                    elseif l_arg <= convert(T, 30)
                        dx[idx] = log1p(exp(l_arg)) * (di / ai)
                    else
                        dx[idx] = l_arg * (di / ai)
                    end
                else
                    dx[idx] = ldexp(ldexp(qi, -k_q) / di, k_q - k_m - k_T0)
                end
            end
        end
    end

    # Proportional initial capping s_init <= 1 so max_q (log(T0_q) + th_q) sits just inside log_phys_max
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dx)
    LinearAlgebra.mul!(w.dst_q, w.tmp_qR_f, fs_f.Y0)
    s_init = one(T)
    @inbounds for idx in eachindex(w.dst_q, m_s, log_T0_q)
        th = gm1 * (w.dst_q[idx] / m_s[idx])
        isfinite(th) || return GeometricSolvers.NONFINITE, 0
        headroom = log_phys_max - log_T0_q[idx]
        headroom > zero(T) || return GeometricSolvers.NONFINITE, 0
        target = max(headroom - one(T), half * headroom)
        if th > target
            si = target / th
            if si < s_init
                s_init = si
            end
        end
    end
    if s_init < one(T)
        @inbounds for idx in eachindex(dx)
            dx[idx] *= s_init
        end
    end

    d_s_cur = w.load_T
    q_dTbar_cur = w.q_buf1
    th_q_cur = w.q_buf2
    d_s_trial = w.load_dT
    q_dTbar_trial = w.q_buf4
    dx_trial = w.T_hat
    rlog_cur = w.dH_m_hat
    glin_cur = w.load_dhm
    rlog_trial = w.dT_hat
    glin_trial = w.tmp_f

    # CG scratch buffers (all preallocated nR_f x nZ_f in model.work)
    s_scale = w.m_mid
    v_tmp = w.st_mid
    x_hat = w.phi_pad
    r_cg = w.dphi_pad
    p_hat = w.varpi_pad
    Ap_cg = w.dvarpi_pad

    ok0, _, rn_lin, merit_log, use_lin = _viscous_eval_heat_res!(
        rlog_cur, glin_cur, d_s_cur, q_dTbar_cur, th_q_cur, dx, model, k_m, k_q, q_norm_s)
    ok0 || return GeometricSolvers.NONFINITE, 0
    max_th0 = zero(T)
    @inbounds for q in eachindex(th_q_cur)
        atv = abs(th_q_cur[q])
        if atv > max_th0
            max_th0 = atv
        end
    end
    tol_rel = max(convert(T, 32), max_th0) * eps(T)
    if isfinite(rn_lin) && rn_lin <= tol_rel
        @inbounds for idx in eachindex(dx)
            v = ldexp(dx[idx], k_m)
            isfinite(v) || return GeometricSolvers.NONFINITE, 0
            dx[idx] = v
        end
        return GeometricSolvers.SUCCESS, 0
    end

    ftb_keep = convert(T, 0.05)
    ftb_step = convert(T, 0.95)
    cap_margin = convert(T, 0.25)
    cg_k_lim = max(64, 4 * length(dx))
    ir_span_thr = -exponent(eps(T))
    lm_init = convert(T, 0.05)
    lm_max = convert(T, 4)
    lm_floor = convert(T, 1e-4)
    mu_lm = zero(T)

    for it in 1:200
        # Build Jacobi-preconditioned SPD operator A_tilde = D^{-1/2} (I + S M S) D^{-1/2}
        # with exact diagonal M_ii = sum_q B_i(x_q)^2 * q_dTbar_s[q] so diag(A_tilde) == 1
        # and cond(A_tilde) stays O(1) even when d_s spans >150 orders of magnitude.
        d_min = convert(T, Inf)
        d_max = zero(T)
        @inbounds for idx in eachindex(d_s_cur)
            dv = d_s_cur[idx]
            if dv > zero(T) && dv < d_min
                d_min = dv
            end
            if dv > d_max
                d_max = dv
            end
        end
        (isfinite(d_min) && d_min > zero(T) && isfinite(d_max) && d_max > zero(T)) ||
            return GeometricSolvers.NONFINITE, it
        k_d = _pos_scale_exp(exponent(d_min), exponent(d_max), T)
        do_ir = (exponent(d_max) - exponent(d_min)) > ir_span_thr

        # Compute exact diagonal M_ii = sum_{qR, qZ} X0[i, qR]^2 * (2^(-k_d) * q_dTbar[qR, qZ]) * Y0[j, qZ]^2
        # into v_tmp (zero allocations: reuse w.tmp_qR_f for intermediate reduction over qZ).
        X0 = fs_f.X0
        Y0 = fs_f.Y0
        nR_f, nZ_f = size(dx)
        Q_R, Q_Z = size(q_dTbar_cur)
        tmp_q = w.tmp_qR_f
        @inbounds for j in 1:nZ_f
            for qR in 1:Q_R
                acc = zero(T)
                for qZ in 1:Q_Z
                    yv = Y0[j, qZ]
                    acc += ldexp(q_dTbar_cur[qR, qZ], -k_d) * (yv * yv)
                end
                tmp_q[qR, j] = acc
            end
        end
        @inbounds for j in 1:nZ_f, i in 1:nR_f

            acc = zero(T)
            for qR in 1:Q_R
                xv = X0[i, qR]
                acc += (xv * xv) * tmp_q[qR, j]
            end
            v_tmp[i, j] = acc > zero(T) ? acc : zero(T)
        end

        # Store preconditioned scaling V_i = S_i / h_i in s_scale, inv_h2 = 1 / h_i^2 in w.tmp_f2,
        # and unweighted Newton RHS rhs_fac in rlog_trial / glin_trial (free before backtracking).
        inv_h2 = w.tmp_f2
        rhs_orig = rlog_trial
        rhs_rem = glin_trial
        del_acc = dx_trial
        diag_reg = use_lin ? zero(T) : mu_lm
        @inbounds for idx in eachindex(
            s_scale, inv_h2, rhs_orig, rhs_rem, del_acc, dx, d_s_cur, rlog_cur, glin_cur,
            q_load, v_tmp)
            del_acc[idx] = zero(T)
            qi = q_load[idx]
            dxi = dx[idx]
            di = d_s_cur[idx]
            if qi > zero(T) && dxi > zero(T) && di > zero(T)
                di_s = ldexp(di, -k_d)
                e_dx = exponent(dxi)
                e_di = exponent(di_s)
                e_diff = e_dx - e_di
                k_half = fld(e_diff, 2)
                rem_e = e_diff - 2 * k_half
                si = ldexp(sqrt(ldexp(dxi, -e_dx + rem_e) / ldexp(di_s, -e_di)), k_half)
                mii = v_tmp[idx]
                sm = sqrt(mii)
                t_diag = si * sm
                if isfinite(t_diag)
                    hi = hypot(one(T), t_diag)
                    vi = si / hi
                    ih = inv(hi)
                else
                    vi = inv(sm)
                    ih = zero(T)
                end
                s_scale[idx] = vi
                inv_h2[idx] = ih * ih + diag_reg
                rl = rlog_cur[idx]
                rhs_fac = if use_lin && abs(rl) <= half
                    gl = glin_cur[idx]
                    gl / (one(T) + gl)
                else
                    rl
                end
                rhs_orig[idx] = rhs_fac
                rhs_rem[idx] = rhs_fac
            else
                s_scale[idx] = zero(T)
                inv_h2[idx] = one(T)
                rhs_orig[idx] = zero(T)
                rhs_rem[idx] = zero(T)
            end
        end

        # Run preconditioned SPD CG for (A_tilde + diag_reg * I) x_hat = r_cg, then recover
        # Newton step del = S * x_hat. When unregularized and d_s_cur spans more than 1 / eps(T),
        # run up to 4 zero-allocation iterative-refinement CG passes on the unweighted log-residual
        # rhs_rem = rhs_orig - (del / dx + M_s * del / d_s) so cold-cell components are resolved.
        rhs_norm = convert(T, LinearAlgebra.norm(rhs_orig))
        ir_tol = convert(T, 16) * sqrt(eps(T)) * rhs_norm
        max_ir = (do_ir && iszero(diag_reg)) ? 4 : 1
        for ir_pass in 1:max_ir
            @inbounds for idx in eachindex(r_cg, s_scale, d_s_cur, rhs_rem)
                vi = s_scale[idx]
                rf = rhs_rem[idx]
                if !iszero(vi) && !iszero(rf)
                    di_s = ldexp(d_s_cur[idx], -k_d)
                    e_vi = exponent(vi)
                    e_di = exponent(di_s)
                    vi_di = ldexp(ldexp(vi, -e_vi) * ldexp(di_s, -e_di), e_vi + e_di)
                    r_cg[idx] = vi_di * rf
                else
                    r_cg[idx] = zero(T)
                end
            end

            fill!(x_hat, zero(T))
            r_norm = convert(T, LinearAlgebra.norm(r_cg))
            isfinite(r_norm) || return GeometricSolvers.NONFINITE, it
            if r_norm > zero(T)
                cg_tol = convert(T, 32) * eps(T) * r_norm
                _viscous_normalize_scaled!(p_hat, r_cg, r_norm)
                for _ in 1:cg_k_lim
                    @inbounds for idx in eachindex(v_tmp, s_scale, p_hat)
                        v_tmp[idx] = s_scale[idx] * p_hat[idx]
                    end
                    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, v_tmp)
                    LinearAlgebra.mul!(w.dm_q, w.tmp_qR_f, fs_f.Y0)
                    @inbounds for q in eachindex(w.dm_q, q_dTbar_cur)
                        w.dm_q[q] *= ldexp(q_dTbar_cur[q], -k_d)
                    end
                    LinearAlgebra.mul!(w.tmp_qR_f, w.dm_q, fs_f.Y0T)
                    LinearAlgebra.mul!(Ap_cg, fs_f.X0, w.tmp_qR_f)
                    @inbounds for idx in eachindex(Ap_cg, p_hat, s_scale, inv_h2)
                        Ap_cg[idx] = inv_h2[idx] * p_hat[idx] + s_scale[idx] * Ap_cg[idx]
                    end
                    pAp = convert(T, LinearAlgebra.dot(p_hat, Ap_cg))
                    (isfinite(pAp) && pAp > zero(T)) || break
                    step_c = r_norm / pAp
                    isfinite(step_c) || break
                    @inbounds for idx in eachindex(x_hat, p_hat, r_cg, Ap_cg)
                        x_hat[idx] += step_c * p_hat[idx]
                        r_cg[idx] -= step_c * Ap_cg[idx]
                    end
                    r_new = convert(T, LinearAlgebra.norm(r_cg))
                    isfinite(r_new) || break
                    r_new <= cg_tol && break
                    gamma_cg = r_new / r_norm
                    kr = exponent(r_new)
                    sr = ldexp(r_new, -kr)
                    @inbounds for idx in eachindex(p_hat, r_cg)
                        p_hat[idx] = ldexp(r_cg[idx], -kr) / sr + gamma_cg * p_hat[idx]
                    end
                    r_norm = r_new
                end
            end

            # Accumulate Newton step into x_hat (and del_acc)
            @inbounds for idx in eachindex(x_hat, del_acc, s_scale)
                dd = s_scale[idx] * x_hat[idx]
                isfinite(dd) || return GeometricSolvers.NONFINITE, it
                del = del_acc[idx] + dd
                isfinite(del) || return GeometricSolvers.NONFINITE, it
                del_acc[idx] = del
                x_hat[idx] = del
            end

            if ir_pass < max_ir
                rem_norm = _viscous_heat_ir_rem!(
                    rhs_rem, d_s_trial, rhs_orig, del_acc, dx, d_s_cur, q_load,
                    q_dTbar_cur, k_d, fs_f, w)
                (isfinite(rem_norm) && rem_norm > ir_tol) || break
            end
        end

        lam_ftb = one(T)
        @inbounds for idx in eachindex(x_hat, dx, q_load)
            del = x_hat[idx]
            dxi = dx[idx]
            if q_load[idx] > zero(T) && del > zero(T) &&
               dxi - lam_ftb * del <= ftb_keep * dxi
                lam_ftb = min(lam_ftb, ftb_step * (dxi / del))
            end
        end

        # Cap initial lam so dx_trial = dx - lam * x_hat stays inside log_phys_max
        lam = lam_ftb
        LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, x_hat)
        LinearAlgebra.mul!(w.dm_q, w.tmp_qR_f, fs_f.Y0)
        @inbounds for q in eachindex(w.dm_q, m_s, log_T0_q, th_q_cur)
            del_q = w.dm_q[q]
            if del_q < zero(T)
                dth_q = gm1 * (-del_q / m_s[q])
                headroom_q = (log_phys_max - cap_margin) - (log_T0_q[q] + th_q_cur[q])
                if dth_q > zero(T) && headroom_q > zero(T) && lam * dth_q > headroom_q
                    lam = min(lam, headroom_q / dth_q)
                end
            end
        end

        accepted = false
        rn_lin_t = convert(T, Inf)
        merit_log_t = convert(T, Inf)
        use_lin_t = false
        for _ in 1:31
            @inbounds for idx in eachindex(dx_trial, dx, x_hat, q_load)
                if q_load[idx] > zero(T)
                    val = dx[idx] - lam * x_hat[idx]
                    dx_trial[idx] = val > zero(T) ? val : zero(T)
                else
                    dx_trial[idx] = zero(T)
                end
            end
            ok_t, _, rn_lin_t, merit_log_t, use_lin_t = _viscous_eval_heat_res!(
                rlog_trial, glin_trial, d_s_trial, q_dTbar_trial, nothing,
                dx_trial, model, k_m, k_q, q_norm_s)
            if ok_t && ((isfinite(rn_lin_t) && rn_lin_t <= tol_rel) ||
                (use_lin ? (isfinite(rn_lin_t) && rn_lin_t < rn_lin) :
                 (merit_log_t < merit_log)))
                accepted = true
                break
            end
            lam *= half
            lam > zero(T) || break
        end
        if !accepted
            if diag_reg > zero(T)
                mu_lm = zero(T)
                continue
            end
            return GeometricSolvers.LINESEARCH_FAILED, it
        end
        if !use_lin
            if lam_ftb < ftb_keep
                mu_lm = min(lm_max, iszero(mu_lm) ? lm_init : two * mu_lm)
            elseif lam >= half
                mu_lm *= cap_margin
                if mu_lm < lm_floor
                    mu_lm = zero(T)
                end
            end
        end
        copyto!(dx, dx_trial)
        copyto!(rlog_cur, rlog_trial)
        copyto!(glin_cur, glin_trial)
        copyto!(d_s_cur, d_s_trial)
        copyto!(q_dTbar_cur, q_dTbar_trial)
        max_th = zero(T)
        @inbounds for q in eachindex(th_q_cur, w.dst_q, m_s)
            tv = gm1 * (w.dst_q[q] / m_s[q])
            th_q_cur[q] = tv
            atv = abs(tv)
            if atv > max_th
                max_th = atv
            end
        end
        tol_rel = max(convert(T, 32), max_th) * eps(T)
        rn_lin = rn_lin_t
        merit_log = merit_log_t
        use_lin = use_lin_t
        if isfinite(rn_lin) && rn_lin <= tol_rel
            @inbounds for idx in eachindex(dx)
                v = ldexp(dx[idx], k_m)
                isfinite(v) || return GeometricSolvers.NONFINITE, it
                dx[idx] = v
            end
            return GeometricSolvers.SUCCESS, it
        end
    end
    return GeometricSolvers.MAXITERS, 200
end

@doc raw"""
    viscous_substep!(u_next, model::MetriplecticMHDPotential, u_prev, dt;
                     cg_maxiter = nothing, rayleigh_ritz = true)

Advance `u_prev` by time step `dt` under the decoupled Crank–Nicolson JOREK viscous
substep:

```math
\Bigl(\mathbb{S}_m + \frac{\Delta t}{2}\mathbb{B}_\eta\Bigr)\hat{\Phi}^{n+1}
= \Bigl(\mathbb{S}_m - \frac{\Delta t}{2}\mathbb{B}_\eta\Bigr)\hat{\Phi}^n,
```

followed by the positive discrete-gradient viscous heating update into ``\tilde{s}`` and
exact elliptic vorticity refresh ``\hat{\varpi}^{n+1} = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}\mathbb{S}_m\hat{\Phi}^{n+1}``.

When `rayleigh_ritz = true` (default), applies the orthonormalized ``2 \times 2``
Rayleigh–Ritz Galerkin projection onto ``\mathrm{span}\{\hat{\Phi}^n, \tilde{\Phi}_k\}``
(with clean fallback to 1D projection when ``\tilde{\Phi}_k \parallel \hat{\Phi}^n`` and
zero when ``\hat{\Phi}^n \equiv 0``), preserving exact machine-precision First Law
(``\Delta H_h = 0``), kinetic energy decay (``\Delta K_h \le 0``), entropy production
(``\Delta S_h \ge 0``), and pointwise temperature monotonicity (``T^{n+1} \ge T^n > 0``)
even under truncated conjugate gradients (`cg_maxiter = 4`).

Returns `(; converged, status, cg_iterations, heat_iterations, cg_residual_norm, rayleigh_ritz_dim)`.
Throws `ArgumentError` for invalid `dt`, `cg_maxiter`, non-finite state, non-positive
density/temperature, or `wall_bc = :dirichlet` models that pin the `stilde` boundary without
mutating `u_prev` or `u_next`. Warm calls allocate 0 bytes.
"""
function viscous_substep!(
        u_next::AbstractVector,
        model::MetriplecticMHDPotential{T},
        u_prev::AbstractVector,
        dt::Real;
        cg_maxiter::Union{Nothing, Integer} = nothing,
        rayleigh_ritz::Bool = true
) where {T}
    fn = "viscous_substep!"
    n = state_length(model)
    _check_state_vec(fn, "u_next", u_next, n, T)
    _check_state_vec(fn, "u_prev", u_prev, n, T)
    if _metriplectic_pin_wall_stilde(model)
        throw(ArgumentError(
            "$fn: wall_bc = :dirichlet with pinned stilde boundary is not supported by adiabatic viscous heating"))
    end
    dt_T = _validate_dt(fn, dt, T)
    if cg_maxiter !== nothing &&
       (cg_maxiter isa Bool || cg_maxiter < 1 || cg_maxiter > typemax(Int))
        throw(ArgumentError(
            "$fn: cg_maxiter must be nothing or a positive Integer (not Bool), got $(repr(cg_maxiter))"))
    end
    @inbounds for idx in eachindex(u_prev)
        isfinite(u_prev[idx]) || throw(ArgumentError(
            "$fn: u_prev contains non-finite entry at index $idx"))
    end
    cg_maxiter_int = cg_maxiter === nothing ? 0 : Int(cg_maxiter)
    return _viscous_substep_core!(
        u_next, model, u_prev, dt_T, cg_maxiter_int, rayleigh_ritz, true)
end

function _viscous_substep_core!(
        u_next::AbstractVector,
        model::MetriplecticMHDPotential{T},
        u_prev::AbstractVector,
        dt_T::T,
        cg_maxiter_int::Int,
        rayleigh_ritz::Bool,
        throw_nonpos::Bool
) where {T}
    fn = "viscous_substep!"
    if !throw_nonpos
        @inbounds for idx in eachindex(u_prev)
            if !isfinite(u_prev[idx])
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    cg_iterations = 0,
                    heat_iterations = 0,
                    cg_residual_norm = convert(T, NaN),
                    rayleigh_ritz_dim = 0
                )
            end
        end
    end

    lay = model.layout
    w = model.work
    pw = model.pcg_work
    fs_f = model.space.dynamical.m

    m_prev = field_view(u_prev, lay, :m)
    st_prev = field_view(u_prev, lay, :stilde)
    phi0 = field_view(u_prev, lay, :phi)

    # Evaluate m and stilde on shared quadrature and validate strict positivity BEFORE writes
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_prev)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_prev)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)

    m_q = w.m_q
    st_q = w.st_q
    T0_q = w.st2_q
    coeff_q = w.coeff_q
    RW_u = model.RW_u
    V_q = model.V_q
    gm1 = model.gamma - one(T)
    Q_R, Q_Z = size(m_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        if !(isfinite(mv) && mv > zero(T))
            if throw_nonpos
                throw(ArgumentError(
                    "$fn: density m must be finite and strictly positive on the domain, got $mv"))
            end
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                cg_iterations = 0,
                heat_iterations = 0,
                cg_residual_norm = convert(T, NaN),
                rayleigh_ritz_dim = 0
            )
        end
        coeff_q[i, j] = mv * RW_u[i, j]
        Tv = gm1 * V_q[i] * (mv^gm1) * exp(gm1 * (st_q[i, j] / mv))
        if !(isfinite(Tv) && Tv > zero(T))
            Tv = exp(log(gm1 * V_q[i]) + gm1 * (log(mv) + st_q[i, j] / mv))
        end
        if !(isfinite(Tv) && Tv > zero(T))
            if throw_nonpos
                throw(ArgumentError(
                    "$fn: temperature T must be finite and strictly positive on the domain, got $Tv"))
            end
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                cg_iterations = 0,
                heat_iterations = 0,
                cg_residual_norm = convert(T, NaN),
                rayleigh_ritz_dim = 0
            )
        end
        T0_q[i, j] = Tv
    end

    # Short-circuit cleanly when no JorekViscosity term is active
    partial_alias = _arrays_alias(u_next, u_prev) && u_next !== u_prev
    if !_has_any_jorek(model.dissipation)
        _mt_apply_S_m_precomputed!(pw.rhs, model, phi0, w; add = false)
        SimpleSplines.mass_solve!(pw.tmp_ps, model.M_dir_mu, pw.rhs, w.work_dir)
        if !all(isfinite, pw.tmp_ps)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                cg_iterations = 0,
                heat_iterations = 0,
                cg_residual_norm = convert(T, NaN),
                rayleigh_ritz_dim = 0
            )
        end
        m_next = field_view(u_next, lay, :m)
        st_next = field_view(u_next, lay, :stilde)
        vp_next = field_view(u_next, lay, :varpi)
        phi_next = field_view(u_next, lay, :phi)
        if partial_alias
            copyto!(w.tmp_f, m_prev)
            copyto!(w.tmp_f2, st_prev)
            copyto!(pw.phi_sol, phi0)
            copyto!(m_next, w.tmp_f)
            copyto!(st_next, w.tmp_f2)
            copyto!(phi_next, pw.phi_sol)
        elseif u_next !== u_prev
            copyto!(u_next, u_prev)
        end
        copyto!(vp_next, pw.tmp_ps)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            cg_iterations = 0,
            heat_iterations = 0,
            cg_residual_norm = zero(T),
            rayleigh_ritz_dim = 0
        )
    end

    # Degenerate zero-flow case: Phi^n == 0 -> exact solution is Phi^{n+1} = 0, zero heating.
    # Choose the power-of-two scale from max|phi0| (always finite on finite phi0) rather than
    # the 2-norm so multiple floatmax(T) entries never overflow norm(phi0) before exponent().
    phi0_max = zero(T)
    @inbounds for idx in eachindex(phi0)
        av = abs(phi0[idx])
        if av > phi0_max
            phi0_max = av
        end
    end
    if iszero(phi0_max)
        m_next = field_view(u_next, lay, :m)
        st_next = field_view(u_next, lay, :stilde)
        vp_next = field_view(u_next, lay, :varpi)
        phi_next = field_view(u_next, lay, :phi)
        if partial_alias
            copyto!(w.tmp_f, m_prev)
            copyto!(w.tmp_f2, st_prev)
            copyto!(m_next, w.tmp_f)
            copyto!(st_next, w.tmp_f2)
        elseif u_next !== u_prev
            copyto!(u_next, u_prev)
        end
        fill!(phi_next, zero(T))
        fill!(vp_next, zero(T))
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            cg_iterations = 0,
            heat_iterations = 0,
            cg_residual_norm = zero(T),
            rayleigh_ritz_dim = 0
        )
    end

    # Rescale linear Crank-Nicolson system by exact power of two 2^(-k_phi) so CG and
    # Rayleigh-Ritz never overflow or underflow dot products across extreme phi0 scales.
    k_phi = exponent(phi0_max)
    phi0_s = w.tmp_d2
    x = pw.phi_sol
    @inbounds for idx in eachindex(x, phi0_s, phi0)
        vs = ldexp(phi0[idx], -k_phi)
        phi0_s[idx] = vs
        x[idx] = vs
    end

    # Build scaled b_RHS = (S_m - (dt / 2) * B_eta) * phi0_s
    b_rhs = pw.rhs
    _viscous_apply_rhs!(b_rhs, model, x, dt_T)
    b_norm = convert(T, LinearAlgebra.norm(b_rhs))
    if !isfinite(b_norm)
        return (;
            converged = false,
            status = GeometricSolvers.NONFINITE,
            cg_iterations = 0,
            heat_iterations = 0,
            cg_residual_norm = convert(T, NaN),
            rayleigh_ritz_dim = 0
        )
    end

    # Overflow-safe CG solve for (S_m + (dt / 2) * B_eta) * x = b_rhs using normalized p_hat = p / norm(r)
    r = pw.r
    p = pw.p
    Ap = pw.Ap

    cg_iters = 0
    if iszero(b_norm)
        fill!(x, zero(T))
        r_norm = zero(T)
    else
        _viscous_apply_lhs!(Ap, model, x, dt_T)
        @inbounds for idx in eachindex(r, b_rhs, Ap)
            r[idx] = b_rhs[idx] - Ap[idx]
        end
        r_norm = convert(T, LinearAlgebra.norm(r))
        if !isfinite(r_norm)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                cg_iterations = 0,
                heat_iterations = 0,
                cg_residual_norm = convert(T, NaN),
                rayleigh_ritz_dim = 0
            )
        end
        cg_tol = convert(T, 16) * eps(T) * b_norm
        k_limit = cg_maxiter_int == 0 ? max(200, 4 * length(b_rhs)) : cg_maxiter_int

        if r_norm > cg_tol
            _viscous_normalize_scaled!(p, r, r_norm)
            for k in 1:k_limit
                _viscous_apply_lhs!(Ap, model, p, dt_T)
                pAp = convert(T, LinearAlgebra.dot(p, Ap))
                if !(isfinite(pAp) && pAp > zero(T))
                    break
                end
                step_c = r_norm / pAp
                if !isfinite(step_c)
                    break
                end
                @inbounds for idx in eachindex(x, p, r, Ap)
                    x[idx] += step_c * p[idx]
                    r[idx] -= step_c * Ap[idx]
                end
                cg_iters = k
                r_new = convert(T, LinearAlgebra.norm(r))
                if !isfinite(r_new)
                    return (;
                        converged = false,
                        status = GeometricSolvers.NONFINITE,
                        cg_iterations = cg_iters,
                        heat_iterations = 0,
                        cg_residual_norm = convert(T, NaN),
                        rayleigh_ritz_dim = 0
                    )
                end
                if r_new <= cg_tol
                    r_norm = r_new
                    break
                end
                gamma_cg = r_new / r_norm
                kr = exponent(r_new)
                sr = ldexp(r_new, -kr)
                @inbounds for idx in eachindex(p, r)
                    p[idx] = ldexp(r[idx], -kr) / sr + gamma_cg * p[idx]
                end
                r_norm = r_new
            end
        end
    end
    cg_res_rel = iszero(b_norm) ? zero(T) : r_norm / b_norm

    # Optional 2x2 Rayleigh-Ritz Galerkin projection onto span{phi0_s, phi_tilde} (in scaled units)
    rr_dim = 0
    if rayleigh_ritz
        copyto!(pw.tmp_ps, x) # save scaled phi_tilde into tmp_ps before overwriting x
        rr_dim = _viscous_rayleigh_ritz_project!(x, model, phi0_s, pw.tmp_ps, b_rhs, dt_T)
    end

    # Rescale x back from 2^(-k_phi) to physical streamfunction units
    @inbounds for idx in eachindex(x)
        xv = ldexp(x[idx], k_phi)
        if !isfinite(xv)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                cg_iterations = cg_iters,
                heat_iterations = 0,
                cg_residual_norm = cg_res_rel,
                rayleigh_ritz_dim = rr_dim
            )
        end
        x[idx] = xv
    end

    # Midpoint streamfunction phibar = 0.5 * (phi0 + phi_next) in pw.r
    half = inv(convert(T, 2))
    phibar = pw.r
    @inbounds for idx in eachindex(phibar, phi0, x)
        phibar[idx] = half * phi0[idx] + half * x[idx]
    end

    # Quadrature viscous heating Q_q = dt * sum_j eta_j * (A_{1,h}^{k_j} phibar)^2
    Q_q = w.q_buf2
    fill!(Q_q, zero(T))
    _add_jorek_heat_quad!(Q_q, model, model.dissipation, model.diss_work, phibar, dt_T)
    W_w = fs_f.W_weighted
    @inbounds for idx in eachindex(Q_q, W_w)
        qv = Q_q[idx] * W_w[idx]
        if !isfinite(qv)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                cg_iterations = cg_iters,
                heat_iterations = 0,
                cg_residual_norm = cg_res_rel,
                rayleigh_ritz_dim = rr_dim
            )
        end
        Q_q[idx] = qv
    end
    LinearAlgebra.mul!(w.tmp_qR_f, Q_q, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)

    # Positive lumped discrete-gradient heating solve into w.H_m_hat (dx >= 0)
    heat_status, heat_iters = _viscous_solve_heating!(model, m_prev)
    if heat_status != GeometricSolvers.SUCCESS
        return (;
            converged = false,
            status = heat_status,
            cg_iterations = cg_iters,
            heat_iterations = heat_iters,
            cg_residual_norm = cg_res_rel,
            rayleigh_ritz_dim = rr_dim
        )
    end

    # Refresh elliptic vorticity varpi_next = M_dir_mu^{-1} * S_m * phi_next into pw.tmp_ps
    _mt_apply_S_m_precomputed!(pw.Ap, model, x, w; add = false)
    SimpleSplines.mass_solve!(pw.tmp_ps, model.M_dir_mu, pw.Ap, w.work_dir)

    dx = w.H_m_hat
    @inbounds for idx in eachindex(w.tmp_f2, st_prev, dx)
        w.tmp_f2[idx] = st_prev[idx] + dx[idx]
    end

    if !(all(isfinite, x) && all(isfinite, pw.tmp_ps) && all(isfinite, dx) &&
         all(isfinite, w.tmp_f2))
        return (;
            converged = false,
            status = GeometricSolvers.NONFINITE,
            cg_iterations = cg_iters,
            heat_iterations = heat_iters,
            cg_residual_norm = cg_res_rel,
            rayleigh_ritz_dim = rr_dim
        )
    end

    # Commit all updated fields to u_next atomically (safe for u_next === u_prev and partial overlap)
    m_next = field_view(u_next, lay, :m)
    st_next = field_view(u_next, lay, :stilde)
    vp_next = field_view(u_next, lay, :varpi)
    phi_next = field_view(u_next, lay, :phi)

    if partial_alias
        copyto!(w.tmp_f, m_prev)
        copyto!(m_next, w.tmp_f)
        copyto!(st_next, w.tmp_f2)
    else
        if u_next !== u_prev
            copyto!(m_next, m_prev)
        end
        copyto!(st_next, w.tmp_f2)
    end
    copyto!(vp_next, pw.tmp_ps)
    copyto!(phi_next, x)

    return (;
        converged = true,
        status = GeometricSolvers.SUCCESS,
        cg_iterations = cg_iters,
        heat_iterations = heat_iters,
        cg_residual_norm = cg_res_rel,
        rayleigh_ritz_dim = rr_dim
    )
end

# ---------------------------------------------------------------------------
# Split discrete-gradient reversible and dissipative residual / JVP kernels
# ---------------------------------------------------------------------------

# Reversible-only discrete-gradient residual on MetriplecticMHDPotential (ideal Lie-Poisson + elliptic)
function _mt_rev_dg_residual!(
        F::AbstractVector,
        model::MetriplecticMHDPotential{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
) where {T}
    R = _mt_work_eltype(T, eltype(F))
    w = _get_mt_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    lay = model.layout
    br = model.bracket
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    vp_prev = field_view(up_w, lay, :varpi)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    vp_next = field_view(un_w, lay, :varpi)
    p_next = field_view(un_w, lay, :phi)

    F_m = field_view(F, lay, :m)
    F_st = field_view(F, lay, :stilde)
    F_vp = field_view(F, lay, :varpi)
    F_p = field_view(F, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
        w.tmp_f[idx] = m_next[idx] - m_prev[idx]
    end
    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet_mid!(w.varpi_pad, vp_prev, vp_next)

    _apply_mass!(F_m, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.m_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_m, w.br_out)
        F_m[idx] += dt_R * w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
        w.tmp_f[idx] = st_next[idx] - st_prev[idx]
    end
    _apply_mass!(F_st, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.st_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_st, w.br_out)
        F_st[idx] += dt_R * w.br_out[idx]
    end

    _mt_compute_dg_functional_derivs!(
        model, m_prev, st_prev, p_prev, m_next, st_next, p_next, w)
    bracket!(w.br_acc, br, w.varpi_pad, w.phi_pad)
    bracket!(w.br_out, br, w.m_mid, w.H_m_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, w.st_mid, w.T_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.tmp_d, vp_prev, vp_next)
        w.tmp_d[idx] = vp_next[idx] - vp_prev[idx]
    end
    _apply_mass!(F_vp, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, w.tmp_d)
    nR_d, nZ_d = size(F_vp)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        F_vp[i, j] += dt_R * w.br_acc[i + 1, j + 1]
    end

    _mt_apply_S_m!(F_p, model, m_next, p_next, w; add = false)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, vp_next)
    @inbounds for idx in eachindex(F_p, w.tmp_d)
        F_p[idx] = -c * (F_p[idx] - w.tmp_d[idx])
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_dg_residual!(F_m, m_next, model.space.dynamical.m.lift, c)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_dg_residual!(F_st, st_next, model.space.dynamical.stilde.lift, c)
    end

    return F
end

# Analytic JVP of _mt_rev_dg_residual! wrt u_next along v
function _mt_rev_dg_jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDPotential{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
) where {T}
    R = _mt_work_eltype(T, eltype(Jv))
    w = _get_mt_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    br = model.bracket
    half = inv(convert(R, 2))
    two = convert(R, 2)
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    vp_prev = field_view(up_w, lay, :varpi)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    vp_next = field_view(un_w, lay, :varpi)
    p_next = field_view(un_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    dvp = field_view(v_w, lay, :varpi)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_vp = field_view(Jv, lay, :varpi)
    Jv_p = field_view(Jv, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
    end
    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
    end
    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet_mid!(w.varpi_pad, vp_prev, vp_next)
    _mt_pad_dirichlet!(w.dphi_pad, dp)
    _mt_pad_dirichlet!(w.dvarpi_pad, dvp)

    _apply_mass!(Jv_m, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dm)
    bracket_jvp!(w.br_out, br, w.m_mid, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] += c * w.br_out[idx]
    end

    _apply_mass!(Jv_st, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dst)
    bracket_jvp!(w.br_out, br, w.st_mid, w.phi_pad, dst, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_st, w.br_out)
        Jv_st[idx] += c * w.br_out[idx]
    end

    _mt_compute_dg_functional_derivs_and_jvp!(
        model, m_prev, st_prev, p_prev, m_next, st_next, p_next, dm, dst, dp, w)
    @inbounds for idx in eachindex(w.load_dhm, w.dH_m_hat)
        w.load_dhm[idx] = two * w.dH_m_hat[idx]
    end
    @inbounds for idx in eachindex(w.load_dT, w.dT_hat)
        w.load_dT[idx] = two * w.dT_hat[idx]
    end
    bracket_jvp!(w.br_acc, br, w.varpi_pad, w.phi_pad, w.dvarpi_pad, w.dphi_pad)
    bracket_jvp!(w.br_out, br, w.m_mid, w.H_m_hat, dm, w.load_dhm)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, w.st_mid, w.T_hat, dst, w.load_dT)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end

    _apply_mass!(Jv_vp, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, dvp)
    nR_d, nZ_d = size(Jv_vp)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_vp[i, j] += c * w.br_acc[i + 1, j + 1]
    end

    _mt_apply_S_m!(Jv_p, model, dm, p_next, w; add = false)
    _mt_apply_S_m!(Jv_p, model, m_next, dp, w; add = true)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, dvp)
    @inbounds for idx in eachindex(Jv_p, w.tmp_d)
        Jv_p[idx] = -c * (Jv_p[idx] - w.tmp_d[idx])
    end

    _metriplectic_pin_wall_m(model) && _mt_set_boundary_dg_jvp!(Jv_m, dm, c)
    _metriplectic_pin_wall_stilde(model) && _mt_set_boundary_dg_jvp!(Jv_st, dst, c)

    return Jv
end

# Dissipative-only discrete-gradient residual on MetriplecticMHDPotential
function _mt_diss_dg_residual!(
        F::AbstractVector,
        model::MetriplecticMHDPotential{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
) where {T}
    R = _mt_work_eltype(T, eltype(F))
    w = _get_mt_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    lay = model.layout
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    vp_prev = field_view(up_w, lay, :varpi)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    vp_next = field_view(un_w, lay, :varpi)
    p_next = field_view(un_w, lay, :phi)

    F_m = field_view(F, lay, :m)
    F_st = field_view(F, lay, :stilde)
    F_vp = field_view(F, lay, :varpi)
    F_p = field_view(F, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, w.tmp_f, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
        w.tmp_f[idx] = m_next[idx] - m_prev[idx]
    end
    _apply_mass!(F_m, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)

    @inbounds for idx in eachindex(w.st_mid, w.tmp_f, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
        w.tmp_f[idx] = st_next[idx] - st_prev[idx]
    end
    _apply_mass!(F_st, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)

    @inbounds for idx in eachindex(w.tmp_d, vp_prev, vp_next)
        w.tmp_d[idx] = vp_next[idx] - vp_prev[idx]
    end
    _apply_mass!(F_vp, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, w.tmp_d)

    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet_mid!(w.varpi_pad, vp_prev, vp_next)
    _mt_compute_dg_functional_derivs!(
        model, m_prev, st_prev, p_prev, m_next, st_next, p_next, w)

    _mt_apply_S_m!(F_p, model, m_next, p_next, w; add = false)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, vp_next)
    @inbounds for idx in eachindex(F_p, w.tmp_d)
        F_p[idx] = -c * (F_p[idx] - w.tmp_d[idx])
    end

    _add_metriplectic_dg_residual!(
        F_m, F_st, F_vp, model, model.dissipation, model.diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        w.phi_pad, w.H_m_hat, w.T_hat, dt_R, w, R)

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_dg_residual!(F_m, m_next, model.space.dynamical.m.lift, c)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_dg_residual!(F_st, st_next, model.space.dynamical.stilde.lift, c)
    end

    return F
end

# Analytic JVP of _mt_diss_dg_residual! wrt u_next along v
function _mt_diss_dg_jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDPotential{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
) where {T}
    R = _mt_work_eltype(T, eltype(Jv))
    w = _get_mt_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    vp_prev = field_view(up_w, lay, :varpi)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    vp_next = field_view(un_w, lay, :varpi)
    p_next = field_view(un_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    dvp = field_view(v_w, lay, :varpi)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_vp = field_view(Jv, lay, :varpi)
    Jv_p = field_view(Jv, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
    end
    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
    end
    _apply_mass!(Jv_m, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dm)
    _apply_mass!(Jv_st, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dst)
    _apply_mass!(Jv_vp, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, dvp)

    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet_mid!(w.varpi_pad, vp_prev, vp_next)
    _mt_compute_dg_functional_derivs_and_jvp!(
        model, m_prev, st_prev, p_prev, m_next, st_next, p_next, dm, dst, dp, w)

    _mt_apply_S_m!(Jv_p, model, dm, p_next, w; add = false)
    _mt_apply_S_m!(Jv_p, model, m_next, dp, w; add = true)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, dvp)
    @inbounds for idx in eachindex(Jv_p, w.tmp_d)
        Jv_p[idx] = -c * (Jv_p[idx] - w.tmp_d[idx])
    end

    _add_metriplectic_dg_jvp!(
        Jv_m, Jv_st, Jv_vp, model, model.dissipation, model.diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        w.phi_pad, w.H_m_hat, w.T_hat,
        dm, dst, dvp, dp, w.dH_m_hat, w.dT_hat, dt_R, w, R)

    _metriplectic_pin_wall_m(model) && _mt_set_boundary_dg_jvp!(Jv_m, dm, c)
    _metriplectic_pin_wall_stilde(model) && _mt_set_boundary_dg_jvp!(Jv_st, dst, c)

    return Jv
end

# ---------------------------------------------------------------------------
# MetriplecticStrangSplitting <: AbstractTimeIntegrator
# ---------------------------------------------------------------------------

@doc raw"""
    MetriplecticStrangSplitting(; viscous_substep = false,
                                  cg_maxiter = nothing,
                                  rayleigh_ritz = true)

Symmetric second-order metriplectic Strang splitting integrator for
[`MetriplecticMHDPotential`](@ref):

```math
\Psi_{\Delta t}
= \Phi_{\Delta t/2}^{\mathrm{diss}}
  \circ \Phi_{\Delta t}^{\mathrm{rev}}
  \circ \Phi_{\Delta t/2}^{\mathrm{diss}},
```

where ``\Phi_{\Delta t}^{\mathrm{rev}}`` is the ideal reversible discrete-gradient step and
``\Phi_{\Delta t/2}^{\mathrm{diss}}`` is the dissipative discrete-gradient half-step (or,
when `viscous_substep = true` on a pure [`JorekViscosity`](@ref) model, the decoupled
Crank–Nicolson [`viscous_substep!`](@ref) with optional `cg_maxiter` and
``2 \times 2`` Rayleigh–Ritz projection `rayleigh_ritz`).

Under `wall_bc = :isolated` (excluding configurations with an active boundary pin under
`wall_bc = :dirichlet` with [`OnsagerDiffusion`](@ref), where a pinned `stilde` boundary
breaks the First Law and a pinned `m` boundary breaks mass conservation), preserves exact
discrete First Law (``\Delta H_h = 0``), exact mass conservation (``\Delta M_h = 0``),
Second Law (``\Delta S_h \ge 0``), exact ideal time-reversibility
(``\mathcal{T} \circ \Phi_{\Delta t}^{\mathrm{rev}} \circ \mathcal{T} = (\Phi_{\Delta t}^{\mathrm{rev}})^{-1}``),
and ``\mathcal{T}``-equivariance of the dissipative half-steps
(``\mathcal{T} \circ \Phi_{\Delta t/2}^{\mathrm{diss}} \circ \mathcal{T} = \Phi_{\Delta t/2}^{\mathrm{diss}}``).
Second-order temporal accuracy requires converged substep solves; when
`viscous_substep = true`, stopping CG early via `cg_maxiter` before tolerance returns
`SUCCESS` once the heating update converges (preserving the First Law when
`rayleigh_ritz = true`, whereas `rayleigh_ritz = false` certifies neither energy
conservation nor second-order temporal accuracy). Works with [`init_integrator`](@ref),
[`step!`](@ref), [`integrate!`](@ref), and [`reset!`](@ref) with 0-byte warm stepping.

The status that [`step!`](@ref) returns sums the iterations, step failures, `f_calls` and
`jvp_calls` of the solves that the step ran, a discarded solve included: when the reversible
solve from an extrapolated guess stops `NONFINITE`, the step solves again from the input state
of that substep and counts both solves. The call counts saturate at `typemax(Int16)`. With
`viscous_substep = true`, a dissipative half-step runs no Newton solve: its CG and heating
iterations enter `iterations`, and it adds no `f_calls` or `jvp_calls`. A failed first
dissipative half-step returns the status of that half-step alone. The field `last_jvp_calls` of
the [`IntegratorCache`](@ref) holds the JVP calls of every solve of the last `step!`, a discarded
solve included, without saturation, and 0 for a direct solver; [`integrate!`](@ref) adds it to
`total_jvp_calls`.
"""
struct MetriplecticStrangSplitting <: AbstractTimeIntegrator
    viscous_substep::Bool
    cg_maxiter::Int
    rayleigh_ritz::Bool
    function MetriplecticStrangSplitting(;
            viscous_substep::Bool = false,
            cg_maxiter::Union{Nothing, Integer} = nothing,
            rayleigh_ritz::Bool = true
    )
        k_int = if cg_maxiter === nothing
            0
        else
            if cg_maxiter isa Bool || cg_maxiter < 1 || cg_maxiter > typemax(Int)
                throw(ArgumentError(
                    "MetriplecticStrangSplitting: cg_maxiter must be nothing or a positive Integer (not Bool), got $(repr(cg_maxiter))"))
            end
            Int(cg_maxiter)
        end
        return new(viscous_substep, k_int, rayleigh_ritz)
    end
end

stages(::MetriplecticStrangSplitting) = 3

# Substep parameter container matching GeometricSolvers preconditioner refresh! interface (model, u_prev, dt)
mutable struct _StrangSubstepParams{T, M <: MetriplecticMHDPotential{T}, MODE}
    model::M
    u_prev::Vector{T}
    dt::T
    e_k::Vector{T}
    col_buf::Vector{T}
    jac_coloring::_SparseColumnColoring
end

# Combined parameter container stored in IntegratorCache.params
struct _StrangParams{T, M <: MetriplecticMHDPotential{T}, SD}
    rev_params::_StrangSubstepParams{T, M, :reversible}
    diss_params::_StrangSubstepParams{T, M, :dissipative}
    diss_solver::SD
    stage_buf::Vector{T}
    mid_buf::Vector{T}
    diss_trial::Vector{T}
    has_dissipation::Bool
    use_viscous_substep::Bool
    cg_maxiter::Int
    rayleigh_ritz::Bool
end

@inline function _check_params_no_alias(
        fn::String, u::AbstractVector, p::_StrangParams
)
    _arrays_alias(u, p.rev_params.u_prev) &&
        _throw_int_alias(fn, "params.rev_params.u_prev")
    _arrays_alias(u, p.rev_params.e_k) && _throw_int_alias(fn, "params.rev_params.e_k")
    _arrays_alias(u, p.rev_params.col_buf) &&
        _throw_int_alias(fn, "params.rev_params.col_buf")
    _arrays_alias(u, p.diss_params.u_prev) &&
        _throw_int_alias(fn, "params.diss_params.u_prev")
    _arrays_alias(u, p.diss_params.e_k) && _throw_int_alias(fn, "params.diss_params.e_k")
    _arrays_alias(u, p.diss_params.col_buf) &&
        _throw_int_alias(fn, "params.diss_params.col_buf")
    _arrays_alias(u, p.stage_buf) && _throw_int_alias(fn, "params.stage_buf")
    _arrays_alias(u, p.mid_buf) && _throw_int_alias(fn, "params.mid_buf")
    _arrays_alias(u, p.diss_trial) && _throw_int_alias(fn, "params.diss_trial")
    return nothing
end

# Callbacks for GeometricSolvers.NonlinearProblem (dispatched by MODE type parameter)
function _strang_sub_residual!(
        F::AbstractVector{T},
        x::AbstractVector{T},
        p::_StrangSubstepParams{T, M, :reversible}
) where {T, M}
    return _mt_rev_dg_residual!(F, p.model, p.u_prev, x, p.dt)
end

function _strang_sub_residual!(
        F::AbstractVector{T},
        x::AbstractVector{T},
        p::_StrangSubstepParams{T, M, :dissipative}
) where {T, M}
    return _mt_diss_dg_residual!(F, p.model, p.u_prev, x, p.dt)
end

function _strang_sub_jvp!(
        Jv::AbstractVector{T},
        x::AbstractVector{T},
        v::AbstractVector{T},
        p::_StrangSubstepParams{T, M, :reversible}
) where {T, M}
    return _mt_rev_dg_jvp!(Jv, p.model, p.u_prev, x, v, p.dt)
end

function _strang_sub_jvp!(
        Jv::AbstractVector{T},
        x::AbstractVector{T},
        v::AbstractVector{T},
        p::_StrangSubstepParams{T, M, :dissipative}
) where {T, M}
    return _mt_diss_dg_jvp!(Jv, p.model, p.u_prev, x, v, p.dt)
end

function _strang_sub_sparse_jac!(
        J::SparseArrays.SparseMatrixCSC{T, Int},
        x::AbstractVector{T},
        p::_StrangSubstepParams{T}
) where {T}
    n = length(p.u_prev)
    e_k = p.e_k
    col_buf = p.col_buf
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval
    coloring = _resolve_coloring(p.jac_coloring, J, n, n)
    color_cols = coloring.color_cols
    row_covered = coloring.row_covered
    fill!(row_covered, 0)
    fill!(e_k, zero(T))
    for (c, cols) in enumerate(color_cols)
        @inbounds for k in cols
            e_k[k] = one(T)
        end
        _strang_sub_jvp!(col_buf, x, e_k, p)
        @inbounds for k in cols
            e_k[k] = zero(T)
        end
        @inbounds for k in cols
            for idx in colptr[k]:(colptr[k + 1] - 1)
                r = rowval[idx]
                nzval[idx] = col_buf[r]
                row_covered[r] = c
            end
        end
        tol = _sparse_miss_tol(n, maximum(abs, col_buf))
        @inbounds for r in 1:n
            if row_covered[r] != c && abs(col_buf[r]) > tol
                _throw_sparse_pattern_miss(first(cols))
            end
        end
    end
    return J
end

function _strang_sub_dense_jac!(
        J::AbstractMatrix{T},
        x::AbstractVector{T},
        p::_StrangSubstepParams{T}
) where {T}
    n = length(p.u_prev)
    e_k = p.e_k
    col_buf = p.col_buf
    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        _strang_sub_jvp!(col_buf, x, e_k, p)
        @inbounds e_k[k] = zero(T)
        @inbounds for i in 1:n
            J[i, k] = col_buf[i]
        end
    end
    return J
end

function _build_strang_sparse_prototype(
        model::MetriplecticMHDPotential{T}, jvp_fn!::F
) where {T, F}
    n = state_length(model)
    u_p1 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x737472616e673031))
    u_p2 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x737472616e673032))
    u_p3 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x737472616e673033))
    u_p4 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x737472616e673034))

    e_k = zeros(T, n)
    col1 = Vector{T}(undef, n)
    col2 = Vector{T}(undef, n)
    dt_probe = one(T)

    colptr = Vector{Int}(undef, n + 1)
    rowval = Int[]
    colptr[1] = 1
    for k in 1:n
        e_k[k] = one(T)
        jvp_fn!(col1, model, u_p1, u_p2, e_k, dt_probe)
        jvp_fn!(col2, model, u_p3, u_p4, e_k, dt_probe)
        e_k[k] = zero(T)
        @inbounds for i in 1:n
            if !iszero(col1[i]) || !iszero(col2[i])
                push!(rowval, i)
            end
        end
        colptr[k + 1] = length(rowval) + 1
    end
    nzval = ones(T, length(rowval))::Vector{T}
    return SparseArrays.SparseMatrixCSC{T, Int}(n, n, colptr, rowval, nzval)
end

function _init_strang_sub_solver(
        model::MetriplecticMHDPotential{T},
        params::_StrangSubstepParams{T, M, MODE},
        x_init::Vector{T},
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {T, M, MODE}
    if GeometricSolvers.matrix_free(linsolve)
        prob = GeometricSolvers.NonlinearProblem(_strang_sub_residual!)
        nl_method = GeometricSolvers.Newton(;
            linsolve = linsolve,
            jacobian = GeometricSolvers.JVPFunction(_strang_sub_jvp!)
        )
    elseif linsolve isa GeometricSolvers.UMFPACKFactorization
        if !(T === Float64 || T === ComplexF64)
            throw(ArgumentError(
                "init_integrator: UMFPACKFactorization requires Float64 model precision, got $T"))
        end
        jvp_fn! = MODE === :reversible ? _mt_rev_dg_jvp! : _mt_diss_dg_jvp!
        J_proto = _build_strang_sparse_prototype(model, jvp_fn!)
        params.jac_coloring = _color_sparse_columns(
            J_proto.colptr, J_proto.rowval, size(J_proto, 1), size(J_proto, 2))
        prob = GeometricSolvers.NonlinearProblem(
            _strang_sub_residual!, _strang_sub_sparse_jac!; jacobian_prototype = J_proto)
        nl_method = GeometricSolvers.Newton(; linsolve = linsolve)
    else
        prob = GeometricSolvers.NonlinearProblem(
            _strang_sub_residual!, _strang_sub_dense_jac!)
        nl_method = GeometricSolvers.Newton(; linsolve = linsolve)
    end
    return GeometricSolvers.init(
        prob,
        x_init,
        nl_method,
        params;
        f_abstol = f_abstol_T,
        f_reltol = f_reltol_T,
        x_abstol = x_abstol_T,
        x_reltol = x_reltol_T,
        rate_test = rate_test,
        max_iterations = max_iterations
    )
end

function _build_solver(
        model::AbstractFieldModel,
        ::MetriplecticStrangSplitting,
        dt_T, linsolve, f_abstol_T, f_reltol_T, x_abstol_T, x_reltol_T,
        rate_test, max_iterations
)
    throw(ArgumentError(
        "MetriplecticStrangSplitting: requires a MetriplecticMHDPotential model, got $(typeof(model))"))
end

function _build_solver(
        model::MetriplecticMHDPotential{T},
        method::MetriplecticStrangSplitting,
        dt_T::T,
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {T}
    dt_half = dt_T * inv(convert(T, 2))
    if !(isfinite(dt_half) && dt_half > zero(T))
        _throw_int_dt("init_integrator", dt_T, T)
    end
    if method.viscous_substep && !_is_pure_jorek_or_nothing(model.dissipation)
        throw(ArgumentError(
            "MetriplecticStrangSplitting: viscous_substep = true requires JorekViscosity-only or no dissipation, " *
            "got $(typeof(model.dissipation))"))
    end

    n = state_length(model)
    is_mf = GeometricSolvers.matrix_free(linsolve)
    has_diss = _has_active_metriplectic_dissipation(model.dissipation)
    use_vs = method.viscous_substep && has_diss

    rev_params = _StrangSubstepParams{T, typeof(model), :reversible}(
        model,
        zeros(T, n),
        dt_T,
        is_mf ? Vector{T}() : zeros(T, n),
        is_mf ? Vector{T}() : Vector{T}(undef, n),
        _empty_coloring()
    )
    diss_params = _StrangSubstepParams{T, typeof(model), :dissipative}(
        model,
        zeros(T, n),
        dt_T * inv(convert(T, 2)),
        is_mf ? Vector{T}() : zeros(T, n),
        is_mf ? Vector{T}() : Vector{T}(undef, n),
        _empty_coloring()
    )

    x_init = zeros(T, n)::Vector{T}
    rev_solver = _init_strang_sub_solver(
        model, rev_params, x_init, linsolve,
        f_abstol_T, f_reltol_T, x_abstol_T, x_reltol_T,
        rate_test, max_iterations)

    diss_solver = if has_diss && !use_vs
        _init_strang_sub_solver(
            model, diss_params, zeros(T, n)::Vector{T}, linsolve,
            f_abstol_T, f_reltol_T, x_abstol_T, x_reltol_T,
            rate_test, max_iterations)
    else
        nothing
    end

    params = _StrangParams{T, typeof(model), typeof(diss_solver)}(
        rev_params,
        diss_params,
        diss_solver,
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        has_diss,
        use_vs,
        method.cg_maxiter,
        method.rayleigh_ritz
    )
    return params, rev_solver, n
end

# Execute one reversible discrete-gradient step Phi_rev(dt): u_in -> u_out
function _strang_rev_step!(
        u_out::AbstractVector{T},
        cache::IntegratorCache{T, MetriplecticStrangSplitting},
        u_in::AbstractVector{T},
        dt_T::T
) where {T}
    p_rev = cache.params.rev_params
    copyto!(p_rev.u_prev, u_in)
    p_rev.dt = dt_T
    _predict_at!(cache.trial, u_in, cache.history, dt_T, one(T))

    _, status = GeometricSolvers.solve!(cache.solver, cache.trial, p_rev)
    if status.code == GeometricSolvers.NONFINITE &&
       !(cache.history.predictor isa PreviousState) && cache.history.count > 0
        if GeometricSolvers.matrix_free(cache.solver.method.linsolve)
            cache.last_jvp_calls += Int(GeometricSolvers.jvp_calls(cache.solver))
        end
        copyto!(cache.trial, u_in)
        _, retry = GeometricSolvers.solve!(cache.solver, cache.trial, p_rev)
        status = _add_discarded_solve(retry, status)
    end
    if status.code == GeometricSolvers.SUCCESS
        copyto!(u_out, cache.trial)
        project_constraints!(u_out, cache.model)
        if !all(isfinite, u_out)
            return _strang_merged_status(GeometricSolvers.NONFINITE, T(NaN), status)
        end
    end
    return status
end

# A status of `step!` built from the substep statuses `sts`: the code and residual norm given, the
# iterations, step failures and calls summed, the largest step norm, and promoted if any substep
# was. The calls saturate at `typemax(Int16)`, as in every `SolverStatus`.
@inline function _strang_merged_status(
        code::GeometricSolvers.ReturnCode, fnorm::T,
        sts::Vararg{GeometricSolvers.SolverStatus{T}, N}
) where {T, N}
    f_calls = Int16(min(sum(s -> Int(s.f_calls), sts), Int(typemax(Int16))))
    jvp_calls = Int16(min(sum(s -> Int(s.jvp_calls), sts), Int(typemax(Int16))))
    return GeometricSolvers.SolverStatus{T}(
        code,
        f_calls,
        mapreduce(s -> s.iterations, +, sts),
        fnorm,
        maximum(s -> s.stepnorm, sts),
        mapreduce(s -> s.step_failures, +, sts),
        any(s -> s.promoted, sts),
        false,
        jvp_calls,
        Int32(-1),
        T(NaN),
        T(NaN)
    )
end

# Execute one dissipative half-step Phi_diss(dt_half): u_in -> u_out
function _strang_diss_halfstep!(
        u_out::AbstractVector{T},
        cache::IntegratorCache{T, MetriplecticStrangSplitting},
        u_in::AbstractVector{T},
        dt_half::T
) where {T}
    sp = cache.params
    if !sp.has_dissipation
        copyto!(u_out, u_in)
        return GeometricSolvers.SolverStatus{T}(
            GeometricSolvers.SUCCESS, Int32(0), zero(T), zero(T), Int32(0), false)
    end
    if sp.use_viscous_substep
        res = _viscous_substep_core!(
            u_out, cache.model, u_in, dt_half, sp.cg_maxiter, sp.rayleigh_ritz, false)
        return GeometricSolvers.SolverStatus{T}(
            res.status,
            Int32(res.cg_iterations + res.heat_iterations),
            res.cg_residual_norm,
            zero(T),
            Int32(0),
            false
        )
    end

    p_diss = sp.diss_params
    copyto!(p_diss.u_prev, u_in)
    p_diss.dt = dt_half
    copyto!(sp.diss_trial, u_in)

    _, status = GeometricSolvers.solve!(sp.diss_solver, sp.diss_trial, p_diss)
    if status.code == GeometricSolvers.SUCCESS
        copyto!(u_out, sp.diss_trial)
        project_constraints!(u_out, cache.model)
        if !all(isfinite, u_out)
            return _strang_merged_status(GeometricSolvers.NONFINITE, T(NaN), status)
        end
    end
    return status
end

function step!(
        u::AbstractVector,
        cache::IntegratorCache{T, MetriplecticStrangSplitting};
        dt = cache.dt,
        throw_on_failure::Bool = false
) where {T}
    dt_T = _validate_dt("step!", dt, T)
    _check_state_vec("step!", "u", u, cache.n, T)
    _check_cache_no_alias("step!", u, cache)

    sp = cache.params
    cache.last_jvp_calls = 0

    if !all(isfinite, u)
        st = GeometricSolvers.SolverStatus{T}(
            GeometricSolvers.NONFINITE, Int32(0), T(NaN), zero(T), Int32(0), false)
        if throw_on_failure
            throw(ErrorException(
                "step!: input state u contains non-finite entries (status = NONFINITE)"))
        end
        return st
    end

    dt_half = dt_T * inv(convert(T, 2))
    if !(isfinite(dt_half) && dt_half > zero(T))
        _throw_int_dt("step!", dt, T)
    end

    is_mf = GeometricSolvers.matrix_free(cache.solver.method.linsolve)
    diss_solver = sp.diss_solver

    # 1. First dissipative half-step: u -> stage_buf
    st1 = _strang_diss_halfstep!(sp.stage_buf, cache, u, dt_half)
    if is_mf && diss_solver !== nothing
        cache.last_jvp_calls += Int(GeometricSolvers.jvp_calls(diss_solver))
    end
    if st1.code != GeometricSolvers.SUCCESS
        if throw_on_failure
            throw(ErrorException(
                "step!: first dissipative half-step failed (code = $(st1.code), iterations = $(st1.iterations))"))
        end
        return st1
    end

    # 2. Reversible full step: stage_buf -> mid_buf
    st2 = _strang_rev_step!(sp.mid_buf, cache, sp.stage_buf, dt_T)
    if is_mf
        cache.last_jvp_calls += Int(GeometricSolvers.jvp_calls(cache.solver))
    end
    if st2.code != GeometricSolvers.SUCCESS
        if throw_on_failure
            throw(ErrorException(
                "step!: reversible substep failed (code = $(st2.code), iterations = $(st2.iterations))"))
        end
        return _strang_merged_status(st2.code, st2.fnorm, st1, st2)
    end

    # 3. Second dissipative half-step: mid_buf -> next_buf
    st3 = _strang_diss_halfstep!(cache.next_buf, cache, sp.mid_buf, dt_half)
    if is_mf && diss_solver !== nothing
        cache.last_jvp_calls += Int(GeometricSolvers.jvp_calls(diss_solver))
    end
    if st3.code != GeometricSolvers.SUCCESS
        if throw_on_failure
            throw(ErrorException(
                "step!: second dissipative half-step failed (code = $(st3.code), iterations = $(st3.iterations))"))
        end
        return _strang_merged_status(st3.code, st3.fnorm, st1, st2, st3)
    end

    if !all(isfinite, cache.next_buf)
        st_nf = _strang_merged_status(GeometricSolvers.NONFINITE, T(NaN), st1, st2, st3)
        if throw_on_failure
            throw(ErrorException(
                "step!: reconstructed state contains non-finite entries (status = NONFINITE)"))
        end
        return st_nf
    end

    copyto!(sp.stage_buf, u)
    copyto!(u, cache.next_buf)
    _push_history!(cache.history, sp.stage_buf, dt_T)
    cache.steps += 1

    return _strang_merged_status(
        GeometricSolvers.SUCCESS, max(st1.fnorm, st2.fnorm, st3.fnorm), st1, st2, st3)
end

function reset!(
        cache::IntegratorCache{T, MetriplecticStrangSplitting},
        u0::AbstractVector
) where {T}
    _check_state_vec("reset!", "u0", u0, cache.n, T)
    copyto!(cache.u, u0)
    fill!(cache.trial, zero(T))
    fill!(cache.next_buf, zero(T))
    sp = cache.params
    fill!(sp.rev_params.u_prev, zero(T))
    sp.rev_params.dt = cache.dt
    fill!(sp.diss_params.u_prev, zero(T))
    sp.diss_params.dt = cache.dt * inv(convert(T, 2))
    fill!(sp.stage_buf, zero(T))
    fill!(sp.mid_buf, zero(T))
    fill!(sp.diss_trial, zero(T))
    _reset_history!(cache.history)
    cache.steps = 0
    cache.last_jvp_calls = 0
    return cache
end

function integrate!(
        u::AbstractVector,
        cache::IntegratorCache{T, MetriplecticStrangSplitting},
        nsteps::Integer;
        dt = cache.dt,
        throw_on_failure::Bool = false
) where {T}
    if nsteps isa Bool || nsteps < 0 || nsteps > typemax(Int)
        throw(ArgumentError(
            "integrate!: nsteps must be an Integer in 0:$(typemax(Int)) (not Bool), got $(repr(nsteps))"))
    end
    dt_T = _validate_dt("integrate!", dt, T)
    _check_state_vec("integrate!", "u", u, cache.n, T)
    _check_cache_no_alias("integrate!", u, cache)

    n_int = Int(nsteps)
    status = GeometricSolvers.SolverStatus{T}(
        GeometricSolvers.SUCCESS, Int32(0), zero(T), zero(T), Int32(0), false)
    if n_int == 0
        return (;
            status = status,
            steps = 0,
            total_iterations = 0,
            total_jvp_calls = 0,
            converged = true
        )
    end

    steps = 0
    total_iterations = 0
    total_jvp_calls = 0

    for _ in 1:n_int
        status = step!(u, cache; dt = dt_T, throw_on_failure = throw_on_failure)
        total_iterations += Int(status.iterations)
        total_jvp_calls += cache.last_jvp_calls
        if status.code == GeometricSolvers.SUCCESS
            steps += 1
        else
            return (;
                status = status,
                steps = steps,
                total_iterations = total_iterations,
                total_jvp_calls = total_jvp_calls,
                converged = false
            )
        end
    end

    return (;
        status = status,
        steps = steps,
        total_iterations = total_iterations,
        total_jvp_calls = total_jvp_calls,
        converged = true
    )
end
