# Reference implementation of the lifted metric bracket of `MetriplecticMHDAugmentedClebsch`:
# the polynomial singularity-free Clebsch lift of a functional derivative and the symmetric
# PSD metric bracket (F, G)_Clebsch evaluated from two lifts, for `NewtonianViscosity`,
# `JorekViscosity`, `OnsagerDiffusion`, a `CompositeDissipation` of them, and a model without
# dissipation. `test/models/metriplectic_clebsch_mhd.jl` includes it and checks the bracket's
# symmetry, positivity and energy degeneracy with it; the package does not call it.

# Pointwise polynomial lift (w_F, Fhat_m, Fhat_stilde) of any functional derivative tuple
# F_derivs = (; F_m, F_st, F_pia, F_pib) on quadrature nodes.
function _clebsch_lift(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector, F_derivs
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    al_c = field_view(u, lay, :alpha)
    la_c = field_view(u, lay, :lambda)

    a_R = fs_f.X1T * a_c * fs_f.Y0
    a_Z = fs_f.X0T * a_c * fs_f.Y1
    b_R = fs_f.X1T * b_c * fs_f.Y0
    b_Z = fs_f.X0T * b_c * fs_f.Y1
    al_R = fs_f.X1T * al_c * fs_f.Y0
    al_Z = fs_f.X0T * al_c * fs_f.Y1
    la_R = fs_f.X1T * la_c * fs_f.Y0
    la_Z = fs_f.X0T * la_c * fs_f.Y1

    F_m = F_derivs.F_m
    F_st = F_derivs.F_st
    F_pia = F_derivs.F_pia
    F_pib = F_derivs.F_pib

    R_q = model.R_q
    Q_R, Q_Z = size(F_m)
    w_R = Matrix{T}(undef, Q_R, Q_Z)
    w_Z = Matrix{T}(undef, Q_R, Q_Z)
    Fhat_m = Matrix{T}(undef, Q_R, Q_Z)
    Fhat_st = Matrix{T}(undef, Q_R, Q_Z)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        Xb_R = r * b_Z[i, j]
        Xb_Z = -r * b_R[i, j]
        Xa_R = r * a_Z[i, j]
        Xa_Z = -r * a_R[i, j]
        wR = -F_pia[i, j] * Xb_R + F_pib[i, j] * Xa_R
        wZ = -F_pia[i, j] * Xb_Z + F_pib[i, j] * Xa_Z
        w_R[i, j] = wR
        w_Z[i, j] = wZ
        Fhat_m[i, j] = F_m[i, j] - (wR * al_R[i, j] + wZ * al_Z[i, j])
        Fhat_st[i, j] = F_st[i, j] - (wR * la_R[i, j] + wZ * la_Z[i, j])
    end
    return (; w_R, w_Z, Fhat_m, Fhat_st)
end

# Exact pullback functional derivatives of Htilde = H o J_aug on quadrature nodes:
#   Htilde_pia = {Phi, a}, Htilde_pib = {Phi, b},
#   Htilde_m = (mu_ch - k) + {alpha, Phi}, Htilde_stilde = T + {lambda, Phi}.
function _clebsch_hamiltonian_pullback_derivs(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi

    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    al_c = field_view(u, lay, :alpha)
    la_c = field_view(u, lay, :lambda)
    phi_c = field_view(u, lay, :phi)

    m_q = fs_f.X0T * m_c * fs_f.Y0
    st_q = fs_f.X0T * st_c * fs_f.Y0
    a_R = fs_f.X1T * a_c * fs_f.Y0
    a_Z = fs_f.X0T * a_c * fs_f.Y1
    b_R = fs_f.X1T * b_c * fs_f.Y0
    b_Z = fs_f.X0T * b_c * fs_f.Y1
    al_R = fs_f.X1T * al_c * fs_f.Y0
    al_Z = fs_f.X0T * al_c * fs_f.Y1
    la_R = fs_f.X1T * la_c * fs_f.Y0
    la_Z = fs_f.X0T * la_c * fs_f.Y1
    p_R = fs_d.X1T * phi_c * fs_d.Y0
    p_Z = fs_d.X0T * phi_c * fs_d.Y1

    R_q = model.R_q
    V_q = model.V_q
    gamma = model.gamma
    gm1 = gamma - one(T)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    half = inv(convert(T, 2))
    Q_R, Q_Z = size(m_q)

    F_m = Matrix{T}(undef, Q_R, Q_Z)
    F_st = Matrix{T}(undef, Q_R, Q_Z)
    F_pia = Matrix{T}(undef, Q_R, Q_Z)
    F_pib = Matrix{T}(undef, Q_R, Q_Z)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        mv = m_q[i, j]
        stv = st_q[i, j]
        pr = p_R[i, j]
        pz = p_Z[i, j]
        s = stv / mv
        Tv = exp(log_gm1 + log(V_q[i]) + gm1 * (s + log(mv)))
        much = iszero(Tv) ? zero(T) : (g_over_gm1 - s) * Tv
        kv = half * (r * r) * (pr * pr + pz * pz)
        F_pia[i, j] = r * (pr * a_Z[i, j] - pz * a_R[i, j])
        F_pib[i, j] = r * (pr * b_Z[i, j] - pz * b_R[i, j])
        F_m[i, j] = (much - kv) + r * (al_R[i, j] * pz - al_Z[i, j] * pr)
        F_st[i, j] = Tv + r * (la_R[i, j] * pz - la_Z[i, j] * pr)
    end
    return (; F_m, F_st, F_pia, F_pib)
end

function _clebsch_project_and_grad(
        model::MetriplecticMHDAugmentedClebsch{T}, q_vals::Matrix{T}
) where {T}
    fs_f = model.space.dynamical.m
    c = Matrix{T}(undef, size(fs_f)...)
    SimpleSplines.mass_solve!(
        c, model.M_free_mu, fs_f.X0 * (q_vals .* fs_f.W_weighted) * fs_f.Y0T,
        model.work.work_free)
    fR = fs_f.X1T * c * fs_f.Y0
    fZ = fs_f.X0T * c * fs_f.Y1
    return fR, fZ
end

function _clebsch_metric_bracket_newtonian(
        eta_v::T, zb_v::T, model::MetriplecticMHDAugmentedClebsch{T},
        T_q::Matrix{T}, vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    vR_R, vR_Z = _clebsch_project_and_grad(model, vR_q)
    vZ_R, vZ_Z = _clebsch_project_and_grad(model, vZ_q)
    wFR_R, wFR_Z = _clebsch_project_and_grad(model, lift_F.w_R)
    wFZ_R, wFZ_Z = _clebsch_project_and_grad(model, lift_F.w_Z)
    wGR_R, wGR_Z = _clebsch_project_and_grad(model, lift_G.w_R)
    wGZ_R, wGZ_Z = _clebsch_project_and_grad(model, lift_G.w_Z)

    R_q = model.R_q
    RW_u = model.RW_u
    half = inv(convert(T, 2))
    third = inv(convert(T, 3))
    two = convert(T, 2)
    two_eta = two * eta_v
    c_iso_c = zb_v - two_eta * third
    Q_R, Q_Z = size(T_q)

    acc = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        inv_r = inv(R_q[i])
        Tv = T_q[i, j]
        wV = RW_u[i, j]
        cF = lift_F.Fhat_st[i, j] / Tv
        cG = lift_G.Fhat_st[i, j] / Tv

        evRR = vR_R[i, j]
        evZZ = vZ_Z[i, j]
        evph = vR_q[i, j] * inv_r
        evRZ = half * (vR_Z[i, j] + vZ_R[i, j])

        eFRR = wFR_R[i, j] - cF * evRR
        eFZZ = wFZ_Z[i, j] - cF * evZZ
        eFph = lift_F.w_R[i, j] * inv_r - cF * evph
        eFRZ = half * (wFR_Z[i, j] + wFZ_R[i, j]) - cF * evRZ

        eGRR = wGR_R[i, j] - cG * evRR
        eGZZ = wGZ_Z[i, j] - cG * evZZ
        eGph = lift_G.w_R[i, j] * inv_r - cG * evph
        eGRZ = half * (wGR_Z[i, j] + wGZ_R[i, j]) - cG * evRZ

        trG = eGRR + eGZZ + eGph
        isoG = c_iso_c * trG
        tGRR = two_eta * eGRR + isoG
        tGZZ = two_eta * eGZZ + isoG
        tGph = two_eta * eGph + isoG
        tGRZ = two_eta * eGRZ
        acc += wV * Tv * (eFRR * tGRR + eFZZ * tGZZ + eFph * tGph + two * eFRZ * tGRZ)
    end
    return convert(T, acc)
end

function _clebsch_lift_streamfunction(
        model::MetriplecticMHDAugmentedClebsch{T}, w_R::Matrix{T}, w_Z::Matrix{T}
) where {T}
    fs_d = model.space.algebraic.phi
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_d, identity, 0, 0))
    K_R_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_d, identity, 1, 1))
    M_Z_1 = Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d))
    K_Z_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qZ_d, z -> one(T), 1, 1))
    egR = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_R_1), LinearAlgebra.Symmetric(M_R_1))
    egZ = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_Z_1), LinearAlgebra.Symmetric(M_Z_1))

    W_u = fs_d.W_unweighted
    rhs = Matrix{Float64}(
        fs_d.X0 * (w_R .* W_u) * fs_d.Y1T .- fs_d.X1 * (w_Z .* W_u) * fs_d.Y0T)
    hat = transpose(egR.vectors) * rhs * egZ.vectors
    @inbounds for j in axes(hat, 2), i in axes(hat, 1)

        hat[i, j] /= (egR.values[i] + egZ.values[j])
    end
    return Matrix{T}(egR.vectors * hat * transpose(egZ.vectors))
end

function _clebsch_metric_bracket_jorek(
        d::JorekViscosity{T}, dw::Magnetohydrodynamics._JorekViscosityWorkspace{T},
        model::MetriplecticMHDAugmentedClebsch{T}, phi_c::AbstractMatrix,
        T_q::Matrix{T}, lift_F, lift_G
) where {T}
    fs_d = model.space.algebraic.phi
    nR_f, nZ_f = size(model.space.dynamical.m)
    nR_d, nZ_d = size(fs_d)
    Q_R, Q_Z = size(T_q)
    ds = Magnetohydrodynamics._get_jorek_scratch(dw, T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    psi_F = _clebsch_lift_streamfunction(model, lift_F.w_R, lift_F.w_Z)
    psi_G = _clebsch_lift_streamfunction(model, lift_G.w_R, lift_G.w_Z)
    k = d.order
    u_phi = Matrix{T}(undef, nR_d, nZ_d)
    u_F = Matrix{T}(undef, nR_d, nZ_d)
    u_G = Matrix{T}(undef, nR_d, nZ_d)
    Magnetohydrodynamics._mt_apply_A1_power!(u_phi, phi_c, k, dw, model.M_Z_dir_T, ds)
    Magnetohydrodynamics._mt_apply_A1_power!(u_F, psi_F, k, dw, model.M_Z_dir_T, ds)
    Magnetohydrodynamics._mt_apply_A1_power!(u_G, psi_G, k, dw, model.M_Z_dir_T, ds)

    u_phi_q = fs_d.X0T * u_phi * fs_d.Y0
    u_F_q = fs_d.X0T * u_F * fs_d.Y0
    u_G_q = fs_d.X0T * u_G * fs_d.Y0
    W_w = model.space.dynamical.m.W_weighted
    eta_v = d.eta

    acc = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        Tv = T_q[i, j]
        up = u_phi_q[i, j]
        jF = u_F_q[i, j] - (lift_F.Fhat_st[i, j] / Tv) * up
        jG = u_G_q[i, j] - (lift_G.Fhat_st[i, j] / Tv) * up
        acc += (eta_v * W_w[i, j]) * Tv * (jF * jG)
    end
    return convert(T, acc)
end

function _clebsch_metric_bracket_onsager(
        D_v::T, kap_v::T, is_type_b::Bool, is_fick::Bool,
        model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    if is_type_b
        v2_q = vR_q .* vR_q .+ vZ_q .* vZ_q
        Hm_use = Hm_A_q .+ v2_q
        Fm_use = lift_F.Fhat_m .+ (lift_F.w_R .* vR_q .+ lift_F.w_Z .* vZ_q)
        Gm_use = lift_G.Fhat_m .+ (lift_G.w_R .* vR_q .+ lift_G.w_Z .* vZ_q)
    else
        Hm_use = Hm_A_q
        Fm_use = lift_F.Fhat_m
        Gm_use = lift_G.Fhat_m
    end

    AF_q = Fm_use .- (Hm_use ./ T_q) .* lift_F.Fhat_st
    BF_q = lift_F.Fhat_st ./ T_q
    AG_q = Gm_use .- (Hm_use ./ T_q) .* lift_G.Fhat_st
    BG_q = lift_G.Fhat_st ./ T_q
    AF_R, AF_Z = _clebsch_project_and_grad(model, AF_q)
    BF_R, BF_Z = _clebsch_project_and_grad(model, BF_q)
    AG_R, AG_Z = _clebsch_project_and_grad(model, AG_q)
    BG_R, BG_Z = _clebsch_project_and_grad(model, BG_q)

    RW_u = model.RW_u
    inv_R2_q = model.inv_R2_q
    inv_gm1 = inv(model.gamma - one(T))
    Q_R, Q_Z = size(T_q)

    acc = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        Tv = T_q[i, j]
        nv = m_q[i, j] * inv_R2_q[i]
        Lmm, Lmq_s, Lqq_s = Magnetohydrodynamics._onsager_scaled_mobility_pt(
            D_v, kap_v, nv, inv_gm1, is_fick)
        Lmq = Lmq_s * Tv
        Lqq = Lqq_s * (Tv * Tv)
        ons_pt = Lmm * (AF_R[i, j] * AG_R[i, j] + AF_Z[i, j] * AG_Z[i, j]) +
                 Lmq * (AF_R[i, j] * BG_R[i, j] + AF_Z[i, j] * BG_Z[i, j] +
                  BF_R[i, j] * AG_R[i, j] + BF_Z[i, j] * AG_Z[i, j]) +
                 Lqq * (BF_R[i, j] * BG_R[i, j] + BF_Z[i, j] * BG_Z[i, j])
        acc += RW_u[i, j] * ons_pt
    end
    return convert(T, acc)
end

function _clebsch_metric_bracket_op(
        d::NewtonianViscosity{T}, dw, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_newtonian(
        d.eta, d.zeta_b, model, T_q, vR_q, vZ_q, lift_F, lift_G)
end
function _clebsch_metric_bracket_op(
        d::JorekViscosity{T}, dw, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_jorek(d, dw, model, phi_c, T_q, lift_F, lift_G)
end
function _clebsch_metric_bracket_op(
        d::OnsagerDiffusion{T}, dw, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_onsager(
        d.D, d.kappa, d.coupling === :type_b, d.cross_coupling === :fickian,
        model, m_q, T_q, Hm_A_q, vR_q, vZ_q, lift_F, lift_G)
end
function _clebsch_metric_bracket_tuple(
        ::Tuple{}, ::Tuple{}, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return zero(T)
end
function _clebsch_metric_bracket_tuple(
        ops::Tuple, works::Tuple, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    first_val = _clebsch_metric_bracket_op(
        first(ops), first(works), model, m_q, phi_c, T_q, Hm_A_q,
        vR_q, vZ_q, lift_F, lift_G)
    rest_val = _clebsch_metric_bracket_tuple(
        Base.tail(ops), Base.tail(works), model, m_q, phi_c, T_q, Hm_A_q,
        vR_q, vZ_q, lift_F, lift_G)
    return convert(T, first_val + rest_val)
end
function _clebsch_metric_bracket_op(
        c::CompositeDissipation, works::Tuple, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_tuple(
        c.operators, works, model, m_q, phi_c, T_q, Hm_A_q, vR_q, vZ_q, lift_F, lift_G)
end

# Evaluate the lifted symmetric PSD metric bracket (F, G)_Clebsch
# from precomputed lifted tuples lift_F, lift_G = (; w_R, w_Z, Fhat_m, Fhat_st).
function _clebsch_metric_bracket_from_lifts(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector, lift_F, lift_G
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi

    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    phi_c = field_view(u, lay, :phi)

    m_q = fs_f.X0T * m_c * fs_f.Y0
    st_q = fs_f.X0T * st_c * fs_f.Y0
    p_R = fs_d.X1T * phi_c * fs_d.Y0
    p_Z = fs_d.X0T * phi_c * fs_d.Y1
    R_q = model.R_q
    V_q = model.V_q
    gamma = model.gamma
    gm1 = gamma - one(T)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    half = inv(convert(T, 2))
    Q_R, Q_Z = size(m_q)

    # Background thermodynamic fields T_q, H_m_A_q = mu_ch - k, and velocity v = (R*p_Z, -R*p_R)
    T_q = Matrix{T}(undef, Q_R, Q_Z)
    Hm_A_q = Matrix{T}(undef, Q_R, Q_Z)
    vR_q = Matrix{T}(undef, Q_R, Q_Z)
    vZ_q = Matrix{T}(undef, Q_R, Q_Z)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        mv = m_q[i, j]
        stv = st_q[i, j]
        pr = p_R[i, j]
        pz = p_Z[i, j]
        s = stv / mv
        Tv = exp(log_gm1 + log(V_q[i]) + gm1 * (s + log(mv)))
        much = iszero(Tv) ? zero(T) : (g_over_gm1 - s) * Tv
        T_q[i, j] = Tv
        Hm_A_q[i, j] = much - half * (r * r) * (pr * pr + pz * pz)
        vR_q[i, j] = r * pz
        vZ_q[i, j] = -r * pr
    end

    if model.dissipation === nothing
        c_def = convert(T, 0.01)
        visc_val = _clebsch_metric_bracket_newtonian(
            c_def, zero(T), model, T_q, vR_q, vZ_q, lift_F, lift_G)
        ons_val = _clebsch_metric_bracket_onsager(
            c_def, c_def, false, true, model, m_q, T_q, Hm_A_q,
            vR_q, vZ_q, lift_F, lift_G)
        return convert(T, visc_val + ons_val)
    end
    return _clebsch_metric_bracket_op(
        model.dissipation, model.diss_work, model, m_q, phi_c, T_q, Hm_A_q,
        vR_q, vZ_q, lift_F, lift_G)
end

function _clebsch_metric_bracket(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector, F_derivs, G_derivs
) where {T}
    lift_F = _clebsch_lift(model, u, F_derivs)
    lift_G = _clebsch_lift(model, u, G_derivs)
    return _clebsch_metric_bracket_from_lifts(model, u, lift_F, lift_G)
end
