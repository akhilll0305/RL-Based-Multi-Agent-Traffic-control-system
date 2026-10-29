"""Model size, inference time and message size of the current system (CPU, one thread, batch 1).

Input sizes follow the envs with approach inputs: single 6, grid4 independent 10 / cooperative 12, grid8 12,
supervisor-system agent 10 + 1 signal; local supervisor 4 x 10 = 40, global 40 + 4 = 44. The security layer is
timed as run in Phase 3: residual detector, full sensor (8-channel LSTM), spike rollback, defense mode.
Run with CUDA_VISIBLE_DEVICES=-1.
"""
import sys, time, statistics
sys.path.insert(0, "src")
import torch, numpy as np
from traffic_rl.core.network import DDQNNetwork
from traffic_rl.supervisor.agent import SupervisorNetwork
from traffic_rl.security.lstm import TrafficLSTM
from traffic_rl.security.layer import SecurityLayer

torch.set_num_threads(1)
LSTM_CKPT = "outputs/checkpoints/security_full/lstm_predictor.pth"


def nparams(m): return sum(p.numel() for p in m.parameters())


def timed(fn, n=2000, warm=200):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return statistics.mean(ts), ts[int(.5 * n)], ts[int(.95 * n)], ts[int(.99 * n)]


def row(name, params, stats):
    mu, p50, p95, p99 = stats
    kb = f"{params * 4 / 1024:9.1f}" if params else f"{'-':>9s}"
    print(f"{name:44s} {params if params else '-':>8} {kb} {mu:9.1f} {p50:8.1f} {p95:8.1f} {p99:8.1f}")


lstm = TrafficLSTM.load(LSTM_CKPT)
lstm.eval()
models = {
    "DDQN agent, single (6 inputs)": (DDQNNetwork(6, 2, 128), torch.zeros(1, 6)),
    "DDQN agent, grid4 independent (10)": (DDQNNetwork(10, 2, 128), torch.zeros(1, 10)),
    "DDQN agent, grid4 coop / grid8 (12)": (DDQNNetwork(12, 2, 128), torch.zeros(1, 12)),
    "DDQN agent, supervisor system (11)": (DDQNNetwork(11, 2, 128), torch.zeros(1, 11)),
    "Local supervisor (40 -> 64 -> 64 -> 4x4)": (SupervisorNetwork(40, 64, 4), torch.zeros(1, 40)),
    "Global supervisor (44 -> 64 -> 64 -> 4x4)": (SupervisorNetwork(44, 64, 4), torch.zeros(1, 44)),
    f"LSTM forecaster ({lstm.input_size} ch, {lstm.hidden_size} hidden, W=20)": (lstm, torch.zeros(1, 20, lstm.input_size)),
}
print(f"CPU, 1 thread, batch 1, torch {torch.__version__}; times in microseconds\n")
print(f"{'Model':44s} {'Params':>8s} {'KB(fp32)':>9s} {'mean':>9s} {'p50':>8s} {'p95':>8s} {'p99':>8s}")
with torch.no_grad():
    for name, (m, x) in models.items():
        m.eval()
        row(name, nparams(m), timed(lambda: m(x)))

# Security layer as in Phase 3: 8 intersections, 10-dim states, defense mode (attack + detection + correction)
rng = np.random.default_rng(0)
tls = [f"tls_{i}" for i in range(1, 9)]
layer = SecurityLayer(mode="defense", attack_type="random", detector="residual", residual_threshold=8.0,
                      persistence=1, spike_rollback=True, full_sensor=True, lstm_checkpoint=LSTM_CKPT)
step = [0]


def states():
    return {t: np.concatenate([np.log1p(rng.poisson(5, 4)), [0, 0.5], np.log1p(rng.poisson(3, 4))]).astype(np.float32)
            for t in tls}


pool = [states() for _ in range(64)]


def sec_step():
    layer.process(pool[step[0] % 64], step[0]); step[0] += 1


print()
with torch.no_grad():
    row("Security layer, 8 intersections per step", 0, timed(sec_step, n=2000, warm=200))

    ag, sup = DDQNNetwork(11, 2, 128).eval(), SupervisorNetwork(44, 64, 4).eval()
    xa, xs = torch.zeros(1, 11), torch.zeros(1, 44)

    def control():
        for _ in range(2): sup(xs)
        for _ in range(8): ag(xa)
    row("2 global supervisors + 8 agents per step", 0, timed(control, n=1000))

print("\nDecision interval = 5 s = 5,000,000 us.")
print("\nMessages per decision step (fp32 = 4 bytes per number), global-supervisor system:")
up, down, summ = 8 * 10 * 4, 8 * 1 * 4, 2 * 4 * 4
print(f"  agent -> supervisor : 8 x 10 numbers = {up} B")
print(f"  supervisor -> agent : 8 x 1 number  = {down} B (an option index would need 1 byte)")
print(f"  supervisor <-> peer : 2 x 4 numbers = {summ} B (0 B for the local supervisor)")
print(f"  total               : {up + down + summ} B per 5 s = {(up + down + summ) / 5:.1f} B/s")
