import numpy as np


def _as_vec(x, dim):
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.full(dim, float(arr))
    arr = arr.reshape(-1)
    if arr.size != dim:
        raise ValueError(f"Expected dim={dim}, got {arr.size}")
    return arr


class AdaptiveStiffnessScheduler:
    """
    触觉驱动的实时变刚度规则。

    输入:
        generalized_force: 已经投影到 control_dim 的广义力
        offset: ComplianceController 当前 offset
        dt: 控制周期

    输出:
        k_pos, k_neg: 更新后的正/负方向刚度
    """

    def __init__(
        self,
        dim=6,
        k_init=None,
        k_nom=None,
        k_min=None,
        k_max=None,
        q_min=None,
        q_max=None,
        dq_max=None,
        dx_max=None,
        eta_under=None,
        eta_risk=None,
        eta_return=None,
        rho=0.05,
    ):
        self.dim = int(dim)

        self.k = _as_vec(k_init if k_init is not None else [5, 5, 5, 80, 80, 80], self.dim)
        self.k_nom = _as_vec(k_nom if k_nom is not None else self.k, self.dim)
        self.k_min = _as_vec(k_min if k_min is not None else [0, 0, 0, 30, 30, 30], self.dim)
        self.k_max = _as_vec(k_max if k_max is not None else [30, 30, 30, 200, 200, 200], self.dim)

        # q 是投影后的广义力，单位取决于你的 tactile normalized 输出
        self.q_min = _as_vec(q_min if q_min is not None else [0.02, 0.02, 0.02, 0.0, 0.0, 0.0], self.dim)
        self.q_max = _as_vec(q_max if q_max is not None else [0.35, 0.35, 0.35, 0.8, 0.8, 0.8], self.dim)
        self.dq_max = _as_vec(dq_max if dq_max is not None else [3, 3, 3, 8, 8, 8], self.dim)
        self.dx_max = _as_vec(dx_max if dx_max is not None else [0.05, 0.05, 0.05, 0.2, 0.2, 0.2], self.dim)

        self.eta_under = _as_vec(eta_under if eta_under is not None else [0.8, 0.8, 0.8, 0, 0, 0], self.dim)
        self.eta_risk = _as_vec(eta_risk if eta_risk is not None else [6, 6, 6, 2, 2, 2], self.dim)
        self.eta_return = _as_vec(eta_return if eta_return is not None else [0.6, 0.6, 0.6, 0.2, 0.2, 0.2], self.dim)

        self.rho = float(rho)
        self.prev_q = np.zeros(self.dim, dtype=float)
        self.initialized = False

    def update(self, generalized_force, offset, dt):
        q = _as_vec(generalized_force, self.dim)
        dx = _as_vec(offset, self.dim)
        dt = max(float(dt), 1e-4)

        if not self.initialized:
            dq = np.zeros_like(q)
            self.initialized = True
        else:
            dq = (q - self.prev_q) / dt

        self.prev_q = q.copy()

        abs_q = np.abs(q)
        abs_dq = np.abs(dq)
        abs_dx = np.abs(dx)

        # 力不足：可以适当变硬
        under_force = np.maximum(0.0, self.q_min - abs_q)

        # 风险：力过大、力变化太快、柔顺偏移太大
        over_force = np.maximum(0.0, abs_q - self.q_max)
        impact = np.maximum(0.0, abs_dq - self.dq_max)
        over_deflect = np.maximum(0.0, abs_dx - self.dx_max)

        risk = over_force + 0.3 * impact + 0.5 * over_deflect

        # 稳定时回到名义刚度
        stable_score = np.exp(
            -abs_q / (self.q_max + 1e-6)
            -abs_dq / (self.dq_max + 1e-6)
            -abs_dx / (self.dx_max + 1e-6)
        )

        k_raw = (
            self.k
            + self.eta_under * under_force * dt
            - self.eta_risk * risk * dt
            + self.eta_return * (self.k_nom - self.k) * stable_score * dt
        )

        k_raw = np.clip(k_raw, self.k_min, self.k_max)

        # 低通，避免 K 抖动
        self.k = (1.0 - self.rho) * self.k + self.rho * k_raw

        return self.k.copy()