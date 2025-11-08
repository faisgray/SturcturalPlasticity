import numpy as np
import matplotlib.pyplot as plt

# Total neurons
N = 400

# Proportions
frac_exc = 0.8
frac_inh = 0.2

N_exc = int(N * frac_exc)  # 320 excitatory neurons
N_inh = int(N * frac_inh)  # 80 inhibitory neurons

# Grid dimensions
grid_exc_x, grid_exc_y = 20, 16  # for excitatory neurons
grid_inh_x, grid_inh_y = 10, 8  # for inhibitory neurons

# Distance between grid points
d = 150  # arbitrary unit distance between grid points

# Spatial variance (standard deviation for Gaussian placement)
spatial_variance = 1.5  # can be adjusted as needed

# Create grid positions for excitatory neurons
xx_exc, yy_exc = np.meshgrid(np.arange(grid_exc_x) * d, np.arange(grid_exc_y) * d)
grid_points_exc = np.column_stack((xx_exc.ravel(), yy_exc.ravel()))

# Add Gaussian jitter to each excitatory neuron
coords_exc = grid_points_exc + np.random.normal(
    0, spatial_variance, grid_points_exc.shape
)

# Create grid positions for inhibitory neurons (distributed among excitatory ones)
offset_x = d / 2
offset_y = d / 2
xx_inh, yy_inh = np.meshgrid(
    np.linspace(offset_x, (grid_exc_x - 0.5) * d, grid_inh_x),
    np.linspace(offset_y, (grid_exc_y - 0.5) * d, grid_inh_y),
)
grid_points_inh = np.column_stack((xx_inh.ravel(), yy_inh.ravel()))

# Add Gaussian jitter to each inhibitory neuron
coords_inh = grid_points_inh + np.random.normal(
    0, spatial_variance, grid_points_inh.shape
)

# Combine all neuron coordinates
coords = np.vstack((coords_exc, coords_inh))

# Create neuron type labels
is_exc = np.array([True] * N_exc + [False] * N_inh)

# Plot arrangement (optional visualization)
plt.figure(figsize=(8, 6))
plt.scatter(coords_exc[:, 0], coords_exc[:, 1], color="blue", label="Excitatory", s=20)
plt.scatter(coords_inh[:, 0], coords_inh[:, 1], color="red", label="Inhibitory", s=20)
plt.title("Spatial Arrangement of Excitatory and Inhibitory Neurons")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.legend()
plt.tight_layout()
plt.show()
