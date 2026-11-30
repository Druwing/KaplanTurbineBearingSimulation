# -*- coding: utf-8 -*-
"""Modo "realista" do simulador de desgaste da bucha Kaplan.

O modo legado gera poucas trajetórias determinísticas e expõe o desgaste
verdadeiro como coluna observável. Em uma máquina real o desgaste é um estado
latente: o que se mede são sinais indiretos, ruidosos e às vezes ausentes.
Este módulo acrescenta os elementos que costumam existir em dados reais de
condition monitoring:

* frota de unidades com variabilidade unidade-a-unidade (K, limite de falha,
  folga inicial, carga, cinética de degradação);
* sequência operacional diferente por unidade (block bootstrap do perfil real);
* degradação não linear em três fases: amaciamento (run-in), desgaste estável
  de Archard e desgaste acelerado com o aumento da folga;
* processo estocástico Gamma para os incrementos (van Noortwijk, 2009);
* choques aleatórios (processo de Poisson) e episódios de lubrificação
  degradada (cadeia de Markov de dois estados);
* sensores indiretos — temperatura da bucha, vibração RMS e deslocamento
  radial — com ruído, deriva, picos espúrios, quantização e falhas de coleta.

Todos os coeficientes são hipóteses de demonstração, documentadas no README.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

LATENT_COLUMNS = [
    "wear_depth_true_um", "wear_limit_unit_um", "K_archard_used",
    "lube_degraded_state", "shock_event", "wear_increment_true_um",
]


# --------------------------------------------------------------------------- #
# Perfil operacional
# --------------------------------------------------------------------------- #
def resample_profile(profile: pd.DataFrame, hours: float) -> pd.DataFrame:
    """Agrega o perfil (≈15 min) em blocos de `hours` horas."""
    base_dt = float(np.median(profile["dt_hours"]))
    step = max(int(round(hours / base_dt)), 1)
    if step == 1:
        return profile.reset_index(drop=True)
    group = np.arange(len(profile)) // step
    agg: dict[str, Any] = {
        "Time_dataset_days": "first",
        "p_closeAvg": "mean", "p_openAvg": "mean",
        "p_closeMin": "min", "p_openMin": "min",
        "p_closeMax": "max", "p_openMax": "max",
        "Glycerol": "max",
        "abs_pressure_delta_dataset_units": "mean",
        "pressure_load_ratio_proxy": "mean",
        "activity_proxy_from_pressure_span": "mean",
        "dt_hours": "sum",
    }
    for optional in ("t_oilAvg", "p_sysAvg"):
        if optional in profile.columns:
            agg[optional] = "mean"
    out = profile.groupby(group).agg(agg).reset_index(drop=True)
    return out


def block_bootstrap_indices(n: int, n_needed: int, block: int,
                            rng: np.random.Generator) -> np.ndarray:
    """Concatena blocos contíguos sorteados do perfil (preserva dinâmica local)."""
    block = int(min(max(block, 1), n))
    starts = rng.integers(0, n - block + 1, size=n_needed // block + 2)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:n_needed]


# --------------------------------------------------------------------------- #
# Física / estocástica
# --------------------------------------------------------------------------- #
def acceleration_integral(alpha: float, beta: float) -> float:
    """∫₀¹ du / (1 + α uᵝ): fator de encurtamento de vida pela fase acelerada."""
    u = np.linspace(0.0, 1.0, 2001)
    return float(np.trapezoid(1.0 / (1.0 + alpha * u**beta), u))


def _ewma(x: np.ndarray, dt: np.ndarray, tau_h: float) -> np.ndarray:
    """Filtro de 1ª ordem (inércia térmica) com passo variável."""
    out = np.empty_like(x)
    acc = x[0]
    for i, (xi, dti) in enumerate(zip(x, dt)):
        a = 1.0 - math.exp(-dti / tau_h)
        acc = acc + a * (xi - acc)
        out[i] = acc
    return out


def _corrupt_sensor(values: np.ndarray, dt: np.ndarray, rng: np.random.Generator,
                    args, quantum: float) -> np.ndarray:
    """Aplica picos, quantização, perdas pontuais e blocos de indisponibilidade."""
    v = values.copy()
    n = len(v)
    spikes = rng.random(n) < args.spike_prob
    v[spikes] *= rng.uniform(1.4, 2.5, spikes.sum())
    if quantum > 0:
        v = np.round(v / quantum) * quantum
    v[rng.random(n) < args.missing_prob] = np.nan
    # Blocos de indisponibilidade (falha de comunicação / sensor fora).
    hours = np.cumsum(dt)
    n_outages = rng.poisson(hours[-1] * args.outage_rate_per_h) if n else 0
    for _ in range(n_outages):
        start_h = rng.uniform(0, hours[-1])
        dur_h = rng.uniform(6.0, 72.0)
        v[(hours >= start_h) & (hours < start_h + dur_h)] = np.nan
    return v


def simulate_unit_realistic(profile: pd.DataFrame, turbine: str, scenario_id: int,
                            args, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, Any]]:
    diameter_m = args.bearing_diameter_mm / 1000.0
    length_m = args.bearing_length_mm / 1000.0
    hardness_pa = args.hardness_mpa * 1e6
    theta_rad = math.radians(args.theta_amplitude_deg)
    radius_m = diameter_m / 2.0
    area_m2 = diameter_m * length_m

    # ---------------- parâmetros da unidade (variabilidade de frota) -------- #
    k_mult = float(rng.lognormal(0.0, args.k_sigma))
    load_mult = float(rng.lognormal(0.0, args.load_sigma))
    limit_um = float(np.clip(rng.normal(args.wear_limit_um, args.limit_cv * args.wear_limit_um),
                             0.6 * args.wear_limit_um, 1.4 * args.wear_limit_um))
    initial_wear_um = float(rng.uniform(0.0, args.initial_wear_max_um))
    alpha = float(rng.uniform(1.0, 3.0))         # intensidade da fase acelerada
    beta = float(rng.uniform(2.0, 4.0))          # início da fase acelerada
    runin_amp = float(rng.uniform(0.5, 2.5))     # taxa extra no amaciamento
    runin_tau_h = float(rng.uniform(100.0, 500.0))
    base_clearance_um = float(rng.normal(120.0, 10.0))
    probe_gain = float(rng.normal(1.0, 0.04))    # erro de calibração do sensor
    vib_base = float(rng.lognormal(math.log(1.2), 0.15))

    # ---------------- sequência operacional desta unidade ------------------- #
    n_prof = len(profile)
    dt_med = float(np.median(profile["dt_hours"]))
    max_hours = args.nominal_life_days * 24.0 * args.max_cycles
    n_max = int(max_hours / dt_med) + 1
    block = int(args.block_days * 24.0 / dt_med)
    idx = block_bootstrap_indices(n_prof, n_max, block, rng)
    seq = profile.iloc[idx].reset_index(drop=True)
    dt = seq["dt_hours"].to_numpy(float)
    load_ratio = seq["pressure_load_ratio_proxy"].to_numpy(float)
    activity = seq["activity_proxy_from_pressure_span"].to_numpy(float)
    has_gly = seq["Glycerol"].to_numpy(float) >= 0.5

    load_n = args.load_ref_n * load_mult * load_ratio
    cycles = args.cycles_per_hour * activity * dt
    distance_m = cycles * 4.0 * radius_m * theta_rad
    depth_per_k_m = load_n * distance_m / (hardness_pa * area_m2)
    gly_factor = np.where(has_gly, args.glycerol_factor, 1.0)

    # Calibração de K: mesma ideia do modo legado (vida nominal hipotética),
    # corrigida pelo encurtamento esperado da fase acelerada (α=2, β=3 médios).
    prof_rate = (args.load_ref_n * profile["pressure_load_ratio_proxy"].to_numpy(float)
                 * args.cycles_per_hour * profile["activity_proxy_from_pressure_span"].to_numpy(float)
                 * 4.0 * radius_m * theta_rad / (hardness_pa * area_m2))
    mean_rate = float(np.mean(prof_rate))  # média: vida esperada, não mediana
    if args.k_archard is not None:
        k_ref = args.k_archard
        calibration = "K_archard fornecido pelo usuário"
    else:
        span_um = args.wear_limit_um - 0.5 * args.initial_wear_max_um
        # vida = (L / (K·taxa)) · I(α,β)  ⇒  K = L · I / (taxa · vida)
        k_ref = (span_um * 1e-6) * acceleration_integral(2.0, 3.0) / (
            mean_rate * args.nominal_life_days * 24.0)
        calibration = "K calibrado para vida nominal hipotética (modo realista)"
    k_unit = k_ref * k_mult

    # ---------------- eventos estocásticos ---------------------------------- #
    # Lubrificação degradada: Markov 2 estados com taxas por hora.
    lube = np.zeros(n_max, dtype=bool)
    p_enter = 1.0 - np.exp(-dt / args.lube_mtbf_h)
    p_exit = 1.0 - np.exp(-dt / args.lube_duration_h)
    u = rng.random(n_max)
    state = False
    for i in range(n_max):
        state = (u[i] >= p_exit[i]) if state else (u[i] < p_enter[i])
        lube[i] = state
    lube_factor = np.where(lube, args.lube_wear_factor, 1.0)

    shock = rng.random(n_max) < (1.0 - np.exp(-dt / args.shock_mtbf_h))
    shock_um = np.where(shock, rng.exponential(args.shock_mean_um, n_max), 0.0)

    # Incrementos Gamma (média = Archard modulada, CV = gamma_cv).
    shape_k = 1.0 / args.gamma_cv**2
    gamma_unit = rng.gamma(shape_k, 1.0 / shape_k, n_max)   # média 1, CV gamma_cv
    elapsed = np.r_[0.0, np.cumsum(dt[:-1])]
    runin = 1.0 + runin_amp * np.exp(-elapsed / runin_tau_h)
    base_inc_um = k_unit * depth_per_k_m * 1e6 * gly_factor * lube_factor * runin

    # Integração sequencial: a taxa depende do próprio desgaste (fase acelerada).
    wear = np.empty(n_max)
    inc = np.empty(n_max)
    h = initial_wear_um
    fail_idx = None
    for i in range(n_max):
        wear[i] = h
        accel = 1.0 + alpha * (h / limit_um) ** beta
        inc[i] = base_inc_um[i] * accel * gamma_unit[i] + shock_um[i]
        h += inc[i]
        if h >= limit_um:
            fail_idx = i
            break

    if fail_idx is None:
        n_rows = n_max
        censored = True
        failure_h = math.nan
    else:
        n_rows = fail_idx + 1
        censored = False
        frac = float(np.clip((limit_um - wear[fail_idx]) / max(inc[fail_idx], 1e-12), 0.0, 1.0))
        failure_h = float(elapsed[fail_idx] + dt[fail_idx] * frac)

    sl = slice(0, n_rows)
    wear, inc, elapsed = wear[sl], inc[sl], elapsed[sl]
    dt_s, load_s, act_s, gly_s, lube_s = dt[sl], load_ratio[sl], activity[sl], has_gly[sl], lube[sl]
    rel = wear / limit_um

    # ---------------- sensores observáveis ----------------------------------- #
    # 1) Temperatura da bucha: base térmica + aquecimento por atrito (μ cresce
    #    com a folga e com lubrificação ruim; glicerol reduz atrito) + inércia.
    if "t_oilAvg" in seq.columns and seq["t_oilAvg"].notna().any():
        t_base = seq["t_oilAvg"].to_numpy(float)[sl]
        t_base = pd.Series(t_base).ffill().bfill().fillna(35.0).to_numpy()
    else:
        days = elapsed / 24.0 + rng.uniform(0, 365)
        t_base = 32.0 + 6.0 * np.sin(2 * np.pi * days / 365.0) + rng.normal(0, 0.8, n_rows)
    mu = (0.08 * (1.0 + 0.9 * rel**2) * np.where(lube_s, 1.6, 1.0)
          * np.where(gly_s, 0.85, 1.0))
    heat = 55.0 * mu * load_s * load_mult * act_s
    bearing_temp = _ewma(t_base + heat, dt_s, tau_h=3.0) + rng.normal(0, 0.6, n_rows)

    # 2) Vibração RMS: cresce com a folga (impactos) e com a carga.
    vib = (vib_base * (1.0 + 2.5 * rel**2.5) * (0.6 + 0.4 * load_s)
           * rng.lognormal(0.0, 0.18, n_rows))
    vib = vib + np.where(shock[sl], rng.uniform(1.0, 4.0, n_rows), 0.0)

    # 3) Deslocamento radial (sonda de proximidade): folga + desgaste, com
    #    erro de ganho, deriva de passeio aleatório e sensibilidade térmica.
    drift = np.cumsum(rng.normal(0.0, args.probe_drift_um_sqrt_h * np.sqrt(dt_s)))
    disp = (base_clearance_um + probe_gain * wear + drift
            + 0.8 * (bearing_temp - 40.0) + rng.normal(0.0, args.probe_noise_um, n_rows))

    # 4) Contador de horas de operação acumuladas (horímetro): disponível em SCADA.
    bearing_temp = _corrupt_sensor(bearing_temp, dt_s, rng, args, quantum=0.1)
    vib = _corrupt_sensor(vib, dt_s, rng, args, quantum=0.01)
    disp = _corrupt_sensor(disp, dt_s, rng, args, quantum=1.0)

    # ---------------- montagem do DataFrame ---------------------------------- #
    traj = seq.iloc[sl].copy().reset_index(drop=True)
    traj.insert(0, "turbine", turbine)
    traj.insert(1, "scenario_id", scenario_id)
    traj.insert(2, "unit_id", f"{turbine}-U{scenario_id:03d}")
    traj["sim_elapsed_hours"] = elapsed
    traj["normal_load_proxy_N"] = load_n[sl]
    traj["oscillation_cycles_assumed_interval"] = cycles[sl]
    traj["sliding_distance_assumed_m_interval"] = distance_m[sl]
    traj["bearing_temp_C"] = bearing_temp
    traj["vibration_rms_mm_s"] = vib
    traj["radial_displacement_um"] = disp
    # Estado latente / verdade de campo (NÃO usar como atributo do modelo).
    traj["wear_depth_true_um"] = wear
    traj["wear_increment_true_um"] = inc
    traj["wear_limit_unit_um"] = limit_um
    traj["K_archard_used"] = k_unit
    traj["lube_degraded_state"] = lube_s.astype(int)
    traj["shock_event"] = shock[sl].astype(int)
    traj["is_failure_event_sim"] = 0
    traj["synthetic_data_flag"] = True

    if not censored:
        traj["RUL_sim_hours"] = np.maximum(failure_h - elapsed, 0.0)
    else:
        traj["RUL_sim_hours"] = np.nan

    summary = {
        "turbine": turbine, "scenario_id": scenario_id,
        "rows_output": int(len(traj)),
        "simulated_failure_time_hours": failure_h,
        "simulated_failure_time_days": failure_h / 24.0 if np.isfinite(failure_h) else math.nan,
        "right_censored_at_max_cycles": bool(censored),
        "K_archard_reference": k_ref, "K_multiplier_sampled": k_mult,
        "load_multiplier_sampled": load_mult, "wear_limit_unit_um": limit_um,
        "initial_wear_um": initial_wear_um, "accel_alpha": alpha, "accel_beta": beta,
        "runin_amplitude": runin_amp, "runin_tau_h": runin_tau_h,
        "lube_degraded_fraction": float(lube_s.mean()),
        "shock_count": int(shock[sl].sum()),
        "calibration_method": calibration, "mode": "realistic",
        "rul_label_synthetic": True,
    }
    return traj, summary
