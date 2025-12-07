import numpy as np
import time
import csv
from collections import deque

class SimpleKalman2D:
    """Kalman filter for a single 2D point (x,y). Very lightweight ."""
    def __init__(self, q=1e-5, r=1e-2):
        # state: [x, y, vx, vy]
        self.x = np.zeros((4,1))
        self.P = np.eye(4) * 1.0
        self.F = np.array([[1,0,1,0],
                           [0,1,0,1],
                           [0,0,1,0],
                           [0,0,0,1]], dtype=float)
        self.H = np.array([[1,0,0,0],
                           [0,1,0,0]], dtype=float)
        self.Q = np.eye(4) * q
        self.R = np.eye(2) * r

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, meas):
        # meas: [x, y]
        z = np.array(meas).reshape((2,1))
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def step(self, meas):
        self.predict()
        self.update(meas)
        return float(self.x[0]), float(self.x[1])

class MovimentoV3:
    """
    MovimentoV3: combina Kalman per-keypoint + z-score outlier rejection +
    threshold adaptativo + heurística leve para classificar parado/movendo.
    """
    def __init__(self, janela_stats=60, z_thresh=3.0, q=1e-5, r=1e-2,
                 forgetting=0.995, export_csv=False, csv_path="events.csv"):
        self.kalman_filters = None
        self.prev_kp = None
        self.janela_stats = janela_stats
        self.mov_deque = deque(maxlen=janela_stats)
        self.z_thresh = z_thresh
        self.forgetting = forgetting  # para média adaptativa
        self.running_mean = None
        self.running_var = None
        self.calibrated = False
        self.calib_start = time.time()
        self.calib_dur = 3.0
        self.alpha_adapt = 0.01  # passo para média adapt
        self.export_csv = export_csv
        self.csv_path = csv_path
        self.last_state = None
        self.event_log = []
        if export_csv:
            with open(self.csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp","event","mov_value","state"])

    def _init_kalman(self, n_points):
        # cria um filtro kalman por keypoint
        self.kalman_filters = [SimpleKalman2D() for _ in range(n_points)]

    def _apply_kalman_all(self, keypoints):
        # keypoints: (N,3) normalized coords (x,y,z)
        kp_xy = keypoints[:, :2]
        if self.kalman_filters is None:
            self._init_kalman(len(kp_xy))

            # initialize state with first meas
            for kf, m in zip(self.kalman_filters, kp_xy):
                kf.x[0,0] = m[0]
                kf.x[1,0] = m[1]

        smoothed = []
        for i, m in enumerate(kp_xy):
            sx, sy = self.kalman_filters[i].step(m)
            smoothed.append((sx, sy))
        return np.array(smoothed)  # (N,2)

    def _motion_metric(self, smoothed, prev_smoothed):
        # calcula a média das normas entre keypoints
        if prev_smoothed is None:
            return 0.0
        dif = np.linalg.norm(smoothed - prev_smoothed, axis=1)
        return float(np.mean(dif))

    def _is_outlier(self, val):
        # z-score baseado na janela (deque)
        if len(self.mov_deque) < 6 or self.running_mean is None:
            return False
        std = np.sqrt(self.running_var) if self.running_var > 0 else 1e-9
        z = abs((val - self.running_mean) / std)
        return z > self.z_thresh

    def _update_running(self, val):
        # EMA-like running mean/var with forgetting factor
        if self.running_mean is None:
            self.running_mean = val
            self.running_var = 0.0
            return
        # prerrequisitos
        mu = self.running_mean
        # update mean with small alpha (smooth adaptation)
        mu_new = self.forgetting * mu + (1 - self.forgetting) * val
        # update var (Welford-like but simplified)
        var_new = self.forgetting * self.running_var + (1 - self.forgetting) * ((val - mu_new)**2)
        self.running_mean = mu_new
        self.running_var = var_new

    def _adaptive_threshold(self):
        # threshold = mean + k * std, k pequeno para não perder micro-movimento
        std = np.sqrt(self.running_var) if self.running_var > 0 else 1e-9
        return self.running_mean + 2.5 * std

    def log_event(self, event, mov, state):
        ts = time.time()
        self.event_log.append((ts, event, mov, state))
        if self.export_csv:
            with open(self.csv_path, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([ts, event, mov, state])

    def esta_parado(self, keypoints):
        """
        Chamada por frame. Retorna (esta_parado: bool, mov_value: float)
        """
        # keypoints can be (N,3) array from mediapipe
        smoothed = self._apply_kalman_all(keypoints)  # (N,2)
        mov = self._motion_metric(smoothed, self.prev_kp)
        self.prev_kp = smoothed.copy()

        # durante calibração inicial, acumula
        if time.time() - self.calib_start <= self.calib_dur:
            self.mov_deque.append(mov)
            self._update_running(mov)
            return False, mov  # ainda calibrando -> assume movimento

        # atualização estatísticas (se não outlier)
        if not self._is_outlier(mov):
            self.mov_deque.append(mov)
            self._update_running(mov)
        else:
            # ignora picos (não contam pra adapt)
            pass

        # se ainda não calibrado e com janela suficiente, marca calibrado
        if not self.calibrated and len(self.mov_deque) >= min(10, self.janela_stats//2):
            self.calibrated = True

        if not self.calibrated:
            return False, mov

        # calcula threshold adaptativo
        threshold = self._adaptive_threshold()

        # heurística leve para classificar:
        # - se mov < threshold => parado
        # - porém, se houver variação recente de pico, esperar pequeno debounce
        esta_parado = mov < threshold

        # debounce: precisa de confirmação por 0.5s (reduz falso positivo)
        now = time.time()
        if self.last_state is None:
            self.last_state = {"state": esta_parado, "since": now}
            state_changed = True
        else:
            if esta_parado != self.last_state["state"]:
                # mudou: atualiza time but require stable for 0.5s
                if now - self.last_state.get("since", now) >= 0.5:
                    # commit change
                    self.last_state = {"state": esta_parado, "since": now}
                    state_changed = True
                else:
                    # ignore rapid flip -> keep old state
                    esta_parado = self.last_state["state"]
                    state_changed = False
            else:
                # estado igual, atualiza since
                self.last_state["since"] = now
                state_changed = False

        # log events
        if state_changed:
            ev = "PARADO" if esta_parado else "MOVIMENTO"
            self.log_event(ev, mov, esta_parado)

        return esta_parado, mov
