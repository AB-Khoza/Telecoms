"""
env_cf.py
Cell-Free MIMO environment (physics only; no rewards here).

Implements the large-scale gain and SINR model consistent with the baseline paper:
- Large-scale gain (Eq. 2):
    g_{k,m} = (lambda_c / (4 pi))^2 * d_{k,m}^{-n_c} * s_{k,m}
  where s_{k,m} is log-normal shadowing in linear scale, and n_c is the single
  path-loss exponent.

- MRT SINR (Eq. 4), with interference reduced by N_t but no additional array
  gain multiplying the desired signal power. (Only 1/Nt appears in interference.)
"""

import numpy as np


class CellFreeMIMOEnvironment:
    def __init__(
        self,
        M: int = 10,             # number of APs
        K: int = 4,              # number of UEs
        Nt: int = 10,            # antennas per AP
        area_size: float = 1000.0,
        fc: float = 3.5e9,       # carrier frequency [Hz]
        P_max: float = 1.0,      # per-AP total power budget (linear units)
        noise_var: float = 1e-8, # noise variance
        path_loss_exp: float = 3.7,  # n_c in the paper (single exponent)
        shadow_var: float = 6.0,     # log-normal shadowing var [dB]
        use_array_gain_on_signal: bool = False,  # must remain False for Eq. 4
        harden_shadow_with_nt: bool = False,
        rng_seed: int | None = None,
    ):
        self.M = M
        self.K = K
        self.Nt = Nt
        self.area_size = area_size
        self.fc = fc
        self.wavelength = 3.0e8 / fc
        self.P_max = P_max
        self.noise_var = noise_var

        # IMPORTANT: interpret path_loss_exp as the single exponent n_c (NOT an extra term)
        self.path_loss_exp = path_loss_exp
        self.shadow_var = shadow_var

        # Flags (kept for compatibility)
        self.use_array_gain_on_signal = use_array_gain_on_signal  # should be False for Eq. 4
        self.harden_shadow_with_nt = harden_shadow_with_nt

        self.rng = np.random.default_rng(rng_seed)

        self.reset()

    # ---------------- Topology & large-scale channel ----------------

    def reset(self):
        """Sample new AP/UE positions and recompute large-scale channel gains."""
        self._reset_positions()
        self._compute_large_scale_gains()
        return self.get_observation(normalize=False, include_se=True)

    def _reset_positions(self):
        """Uniform placement on a square map."""
        self.ap_positions = self.rng.uniform(0.0, self.area_size, size=(self.M, 2))
        self.user_positions = self.rng.uniform(0.0, self.area_size, size=(self.K, 2))

    def _compute_large_scale_gains(self):
        """
        Large-scale channel gains G[k,m] per Eq. (2):
            G = const * d^{-n_c} * shadow
        where const = (lambda_c / 4π)^2 and n_c = self.path_loss_exp.
        """
        # Distances [K,M]
        self.distances = np.linalg.norm(
            self.user_positions[:, None, :] - self.ap_positions[None, :, :], axis=-1
        )
        d = np.maximum(self.distances, 1.0)  # avoid singularity at < 1 m

        # Constant free-space factor (does not add extra distance exponent)
        const = (self.wavelength / (4.0 * np.pi)) ** 2

        # Single distance exponent n_c (path_loss_exp)
        g_dist = const * (d ** (-self.path_loss_exp))

        # Shadowing in linear scale; optional mild hardening for large Nt
        eff_shadow_var = self.shadow_var
        if self.harden_shadow_with_nt and self.Nt >= 32:
            eff_shadow_var = max(0.5 * self.shadow_var, 2.0)

        shadow_db = self.rng.normal(0.0, np.sqrt(eff_shadow_var), size=(self.K, self.M))
        shadow_lin = 10.0 ** (shadow_db / 10.0)

        # Final large-scale gains (no small-scale fading in this averaged model)
        self.channel_gains = g_dist * shadow_lin  # [K, M]

    # ---------------- PHY computations ----------------

    def sinr(self, association_matrix, power_allocation):
        """
        Compute per-UE SINR given:
          association_matrix A[k,m] in {0,1} -> which APs serve which user
          power_allocation  P[k,m] >= 0     -> AP m's power split to user k
        Caller ensures each AP's column sum(P[:, m]) <= P_max.
        """
        K, M, Nt = self.K, self.M, max(self.Nt, 1)
        A = np.asarray(association_matrix, dtype=np.int8)
        P = np.asarray(power_allocation, dtype=np.float64)
        if A.shape != (K, M) or P.shape != (K, M):
            raise ValueError(f"Bad shapes: A{A.shape}, P{P.shape}, expected ({K},{M}).")

        sinr = np.zeros(K, dtype=np.float64)
        G = self.channel_gains

        for k in range(K):
            serving = np.nonzero(A[k])[0]

            # Desired signal = | sum_m sqrt(P_km * G_km) |^2
            s = 0.0
            for m in serving:
                pm = P[k, m]
                if pm > 0.0:
                    s += np.sqrt(pm * G[k, m])
            signal_power = s * s

            # Cross terms (expand s^2) – optional but harmless with large-scale model
            for i in range(len(serving)):
                for j in range(i + 1, len(serving)):
                    m1, m2 = serving[i], serving[j]
                    p1, p2 = P[k, m1], P[k, m2]
                    if p1 > 0.0 and p2 > 0.0:
                        signal_power += 2.0 * np.sqrt(p1 * G[k, m1] * p2 * G[k, m2])

            # IMPORTANT: as per Eq. (4), DO NOT multiply desired signal by Nt
            # (Array gain is reflected as 1/Nt reduction of inter-user interference)

            # Interference: other users' transmissions, each reduced by 1/Nt
            interf = 0.0
            for j in range(K):
                if j == k:
                    continue
                for m in range(M):
                    if A[j, m] and P[j, m] > 0.0:
                        interf += (P[j, m] * G[k, m]) / Nt

            den = interf + self.noise_var
            sinr[k] = signal_power / den if signal_power > 0.0 else 0.0

        return sinr

    def spectral_efficiency(self, sinr):
        """SE_k = log2(1 + SINR_k)."""
        return np.log2(1.0 + np.asarray(sinr, dtype=np.float64))

    # ---------------- Observations (for agent) ----------------

    def get_observation(self, normalize: bool = False, include_se: bool = False, se=None):
        """Flattened channel gains [K*M]; optionally append SE[K]."""
        gains = self.channel_gains
        if normalize:
            gmax = np.max(gains)
            gains = gains / gmax if gmax > 0 else gains
        feats = [gains.flatten()]
        if include_se:
            if se is None:
                se = np.zeros(self.K, dtype=np.float32)
            feats.append(np.asarray(se, dtype=np.float32))
        return np.concatenate(feats, dtype=np.float32)

    # ---------------- Validation helpers ----------------

    def validate_association_matrix(self, A):
        """Force A to be binary {0,1} and ensure each user has at least one AP."""
        A = np.asarray(A, dtype=np.int8)
        A = (A > 0).astype(np.int8)
        K, M = self.K, self.M
        if A.shape != (K, M):
            raise ValueError(f"A shape {A.shape} != ({K},{M})")
        for k in range(K):
            if A[k].sum() == 0:
                # connect to strongest AP for user k
                m_star = int(np.argmax(self.channel_gains[k]))
                A[k, m_star] = 1
        return A

    # ---------------- Step wrapper ----------------

    def step(self, A, P, return_obs: bool = False, normalize_obs: bool = False):
        """
        Given association A and power split P, compute SE, SINR and sum-rate.
        If return_obs, also return the next observation vector.
        """
        sinr = self.sinr(A, P)
        se = self.spectral_efficiency(sinr)
        sum_rate = float(np.sum(se))
        if return_obs:
            obs = self.get_observation(normalize=normalize_obs, include_se=True, se=se)
            return obs, se, sinr, sum_rate
        return se, sinr, sum_rate

    # ---------------- Introspection ----------------

    def get_network_info(self):
        return {
            "M": self.M, "K": self.K, "Nt": self.Nt,
            "area_size": self.area_size, "fc": self.fc, "P_max": self.P_max,
            "ap_positions": self.ap_positions.copy(),
            "user_positions": self.user_positions.copy(),
            "channel_gains": self.channel_gains.copy(),
        }
