import numpy as np
import matplotlib.pyplot as plt

# ==============================
# MODEL PARAMETERS
# ==============================

# Network
N = 400  # total neurons
frac_exc = 0.8  # 80% excitatory
N_exc = int(N * frac_exc)
N_inh = N - N_exc
grid_x, grid_y = 20, 20
dxy = 1.0  # distance between neurons
tau_syn = 5.0  # synaptic time constant (ms)
dt = 1.0  # ms timestep

# Izhikevich neuron parameters
a, b, c, d = 0.02, 0.2, -65.0, 8.0
v_thresh = 30.0
v_init = -65.0

# Input currents
I_mean = 5.0
I_std = 2.0

# Calcium dynamics
Ca_inc = 0.01
tau_Ca = 1000.0

# Growth rule parameters
eta = 0.005  # growth rate
Ca_min = 0.05
Ca_max = 0.35
Ca_set = 0.2
sigma = 0.05
tau_decay = 500.0

# Synaptic parameters
w_exc = 0.1
w_inh = -0.4
sigma_conn = 3.0

# Structural plasticity
update_interval = 100  # ms between connectivity updates
max_steps = 10000  # total time steps
lesion_start = 5000  # time step to start lesion

# ==============================
# INITIALIZATION
# ==============================

np.random.seed(42)
x = np.repeat(np.arange(grid_x), grid_y)
# Create a 2D grid of neuron positions

xx, yy = np.meshgrid(np.arange(grid_x), np.arange(grid_y))
coords = np.column_stack((xx.ravel(), yy.ravel()))

# Random jitter
coords = coords + np.random.normal(0, 0.3, coords.shape)

# Adjust number of neurons
if coords.shape[0] > N:
    coords = coords[:N]
elif coords.shape[0] < N:
    # extra = np.random.uniform(0, grid_x, (N - coords.shape[0], 2))
    mean = np.mean(coords, axis=0)
    std = np.std(coords, axis=0)
    extra = np.random.normal(mean, std, (N - coords.shape[0], 2))
    coords = np.vstack([coords, extra])


# Excitatory or inhibitory
is_exc = np.zeros(N, dtype=bool)
is_exc[:N_exc] = True

# Neuron states
v = np.full(N, v_init)
u = b * v
Ca = np.zeros(N)

# Synaptic element counts
axonal = np.ones(N)
dend_exc = np.ones(N)
dend_inh = np.ones(N)

# Connectivity matrix
C = np.zeros((N, N))

# ==============================
# DISTANCE MATRIX
# ==============================
dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
K = np.exp(-(dist**2) / (2 * sigma_conn**2))

# ==============================
# HELPER FUNCTIONS
# ==============================


def izhikevich_step(v, u, I):
    v += dt * (0.04 * v**2 + 5 * v + 140 - u + I)
    u += dt * (a * (b * v - u))
    spikes = v >= v_thresh
    v[spikes] = c
    u[spikes] += d
    return spikes, v, u


def update_calcium(Ca, spikes):
    Ca += Ca_inc * spikes.astype(float)
    Ca -= (Ca / tau_Ca) * dt
    return Ca


def growth_rate(Ca, eta_z=0.35, eps=0.05, nu=0.005):
    """
    Implements Eq. (4) from Butz & van Ooyen (2013):
    dz_i/dt = ν [ 2 * exp( -((Ca_i - ξ_z)/ζ_z)**2 ) - 1 ]
    """
    xi_z = (eta_z + eps) / 2
    zeta_z = (eta_z - eps) / (2 * np.sqrt(-np.log(0.5)))
    dz_dt = nu * (2 * np.exp(-(((Ca - xi_z) / zeta_z) ** 2)) - 1)
    return dz_dt


def update_synaptic_elements(axonal, dend_exc, dend_inh, Ca):
    g = growth_rate(Ca)
    axonal += g
    dend_exc += g
    dend_inh += g
    axonal = np.clip(axonal, 0, None)
    dend_exc = np.clip(dend_exc, 0, None)
    dend_inh = np.clip(dend_inh, 0, None)
    return axonal, dend_exc, dend_inh


def update_connectivity(C, axonal, dend_exc, dend_inh, is_exc):
    """
    Implements Eqs. 6–10:
    - Deletion of synapses when elements decrease
    - Formation of new synapses based on vacant elements and distance kernel
    """
    # 1. Bound elements
    bound_ax = np.sum(C, axis=1)
    bound_dend = np.sum(C, axis=0)

    # 2. Round continuous elements
    total_ax = np.floor(axonal).astype(int)
    total_dend_exc = np.floor(dend_exc).astype(int)
    total_dend_inh = np.floor(dend_inh).astype(int)

    # ---------------------------------------------------
    # A. Deletion (Eq. 6–7)
    # ---------------------------------------------------
    for i in range(N):
        excess = bound_ax[i] - total_ax[i]
        if excess > 0:
            targets = np.where(C[i, :] > 0)[0]
            if len(targets) > 0:
                del_idx = np.random.choice(
                    targets, size=min(excess, len(targets)), replace=False
                )
                C[i, del_idx] = 0

    # ---------------------------------------------------
    # B. Vacant elements (Eq. 8)
    # ---------------------------------------------------
    vacant_ax = np.maximum(total_ax - np.sum(C, axis=1), 0)

    vacant_dend_exc = np.maximum(
        total_dend_exc[is_exc] - np.sum(C[:, is_exc], axis=0), 0
    )
    vacant_dend_inh = np.maximum(
        total_dend_inh[~is_exc] - np.sum(C[:, ~is_exc], axis=0), 0
    )

    vacant_dend = np.zeros(N)
    vacant_dend[is_exc] = vacant_dend_exc
    vacant_dend[~is_exc] = vacant_dend_inh

    # ---------------------------------------------------
    # C. Synapse formation (Eq. 9–10)
    # ---------------------------------------------------
    P = K * np.outer(vacant_ax, vacant_dend)
    P /= np.max([np.sum(vacant_ax), np.sum(vacant_dend)]) + 1e-12

    new_links = (np.random.random(P.shape) < P).astype(int)
    C = np.logical_or(C, new_links).astype(int)

    np.fill_diagonal(C, 0)
    return C


def lesion_input(I, t):
    if t >= lesion_start:
        # Define central LPZ
        lesion_mask = (np.abs(coords[:, 0] - 10) < 2) & (np.abs(coords[:, 1] - 8) < 2)
        I[lesion_mask] = 0.0
    return I


# ==============================
# MAIN SIMULATION
# ==============================

activity_log = []

for t in range(max_steps):
    I_ext = np.random.normal(I_mean, I_std, N)
    I_ext = lesion_input(I_ext, t)

    # Synaptic input
    I_syn = C.T @ (is_exc * w_exc + (~is_exc) * w_inh)
    I_total = I_ext + I_syn

    # Update neuron state
    spikes, v, u = izhikevich_step(v, u, I_total)

    # Update calcium
    Ca = update_calcium(Ca, spikes)

    # Update structure occasionally
    if t % update_interval == 0 and t > 0:
        axonal, dend_exc, dend_inh = update_synaptic_elements(
            axonal, dend_exc, dend_inh, Ca
        )
        C = update_connectivity(C, axonal, dend_exc, dend_inh, is_exc)

    if t % 500 == 0:
        activity_log.append(np.mean(Ca))
    # Save snapshots of calcium and connectivity
    if t in [lesion_start - 1, lesion_start + 1000, max_steps - 1]:
        snapshot = {"t": t, "Ca": Ca.copy(), "C": C.copy()}
        np.save(f"snapshot_{t}.npy", snapshot)

# ==============================
# PLOT
# ==============================


def plot_snapshot(snapshot_file, coords, grid_x, grid_y, lesion_start):
    data = np.load(snapshot_file, allow_pickle=True).item()
    t, Ca, C = data["t"], data["Ca"], data["C"]
    print("printing the connectivity matrix", C)

    # Determine phase
    if t < lesion_start:
        phase = "Before Lesion"
    elif t < lesion_start + 1000:
        phase = "Early Post‐Lesion"
    else:
        phase = "Late Phase (Recovered)"

    plt.figure(figsize=(5, 5))
    plt.scatter(
        coords[:, 0],
        coords[:, 1],
        c=Ca,
        cmap="viridis",
        s=40,
        edgecolor="k",
        linewidths=0.3,
    )
    plt.title(f"{phase}\n(mean [Ca²⁺]={np.mean(Ca):.3f})")
    plt.axis("equal")
    plt.colorbar(label="[Ca²⁺] activity")
    plt.xlabel("x‐position")
    plt.ylabel("y‐position")
    plt.show()


# Example usage
plot_snapshot("snapshot_4999.npy", coords, grid_x, grid_y, lesion_start)
plot_snapshot("snapshot_5999.npy", coords, grid_x, grid_y, lesion_start)
plot_snapshot("snapshot_9999.npy", coords, grid_x, grid_y, lesion_start)
