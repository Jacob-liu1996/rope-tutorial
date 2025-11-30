import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- Configuration ---
# Total number of frames for the animation
total_frames = 300
# Range of x (angle): from 0 to 4π (two full rotations)
angles = np.linspace(0, 4 * np.pi, total_frames)
# Time interval between frames in milliseconds
interval_ms = 30

# --- Data Preparation ---
# Core calculation: Use Numpy broadcasting to calculate all e^(ix) values
# Note: In Python, the imaginary unit i is written as 1j
complex_points = np.exp(1j * angles)

# Extract Real part (x-axis) and Imaginary part (y-axis)
real_parts = complex_points.real
imag_parts = complex_points.imag

# --- Plot Setup ---
fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor('#f0f0f0') # Set background color

# Set axis limits
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.5)
ax.set_aspect('equal') # Ensure the circle looks like a circle, not an ellipse

# Set titles and labels
ax.set_title(r'Rotation on Complex Plane: $z = e^{ix} = \cos(x) + i\sin(x)$', fontsize=16)
ax.set_xlabel(r'Real Axis $\rightarrow \cos(x)$', fontsize=12)
ax.set_ylabel(r'Imaginary Axis $\rightarrow \sin(x)$', fontsize=12)

# Draw static elements (Background)
ax.axhline(y=0, color='k', linewidth=1, zorder=1) # X-axis
ax.axvline(x=0, color='k', linewidth=1, zorder=1) # Y-axis
ax.grid(True, which='both', linestyle='--', alpha=0.5)

# Draw the Unit Circle reference
circle = plt.Circle((0, 0), 1, color='grey', fill=False, linestyle='--', linewidth=1.5, label='Unit Circle (|z|=1)')
ax.add_artist(circle)

# --- Initialize Animation Elements (Dynamic parts) ---
# 1. The moving point (Red dot)
moving_point, = ax.plot([], [], 'ro', markersize=10, zorder=5, label=r'$e^{ix}$ Position')
# 2. The radius line (Blue line from origin to point)
radius_line, = ax.plot([], [], 'b-', linewidth=2, zorder=4)
# 3. The trail (Red tail behind the point)
trail, = ax.plot([], [], 'r-', linewidth=1.5, alpha=0.4, zorder=3)
# 4. Text display for angle/coordinates
angle_text = ax.text(0.05, 0.95, '', transform=ax.transAxes, fontsize=12, 
                     bbox=dict(facecolor='white', alpha=0.7))

ax.legend(loc='upper right')

# --- Animation Init Function ---
# Called before the first frame to clear elements
def init():
    moving_point.set_data([], [])
    radius_line.set_data([], [])
    trail.set_data([], [])
    angle_text.set_text('')
    return moving_point, radius_line, trail, angle_text

# --- Animation Update Function ---
# Called for every frame
def update(frame):
    # Get current frame data
    current_re = real_parts[frame]
    current_im = imag_parts[frame]
    current_angle = angles[frame]

    # 1. Update point position
    moving_point.set_data([current_re], [current_im]) # Pass sequences

    # 2. Update radius line
    radius_line.set_data([0, current_re], [0, current_im])

    # 3. Update trail (show path from start to current)
    trail.set_data(real_parts[:frame+1], imag_parts[:frame+1])

    # 4. Update text info
    angle_in_pi = current_angle / np.pi
    text_content = (f'Angle x: {angle_in_pi:.2f}π\n'
                    f'Coord: ({current_re:.2f}, {current_im:.2f}i)\n'
                    f'Real: {current_re:.2f}\n'
                    f'Imag: {current_im:.2f}')
    angle_text.set_text(text_content)

    return moving_point, radius_line, trail, angle_text

# --- Create and Run Animation ---
# blit=True means only re-drawing changed parts for better performance
ani = FuncAnimation(fig, update, frames=total_frames,
                    init_func=init, blit=True, interval=interval_ms, repeat=True)

print("Generating animation window...")
plt.show()