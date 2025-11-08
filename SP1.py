import numpy as np
import matplotlib.pyplot as plt

# Parameters for a regular spiking neuron
a, b, c, d = 0.02, 0.2, -65, 8
v, u = -70, b * -70  # initial values
I = 10  # constant input current
T = 1000  # simulation time in ms
dt = 0.25

time = np.arange(0, T, dt)
V = []

for t in time:
    if v >= 30:
        V.append(30)
        v, u = c, u + d
    else:
        v += dt * (0.04 * v**2 + 5 * v + 140 - u + I)
        u += dt * (a * (b * v - u))
        V.append(v)

plt.plot(time, V)
plt.title("Izhikevich Neuron Model - Regular Spiking")
plt.xlabel("Time (ms)")
plt.ylabel("Membrane potential (mV)")
plt.show()
