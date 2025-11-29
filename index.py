
import math
import numpy as np
import librosa
import matplotlib.pyplot as plt
from automata import step
import scipy.io.wavfile as wavfile
import numpy as np
import librosa
import scipy.io.wavfile as wavfile
from grid_generators import generate_grid, generate_random_grid, generate_spectrogram
from matplotlib.animation import FuncAnimation

X = 32              #width of the grid
Y = 32              #height of the grid
V = 512              #number of values 
r1 = 1              #infecting by infected cells inverse coefficient
r2 = 1              #infecting by ill cells inverse coefficient
K = V//2              #disease speed
r = 1               #radius of neighborhood
G = 0           # count of ill and infected neighborhood inverse coefficient
n_fft = 1024        #FFT size
sr = 44100          #sample rate for output

T_on = 10
T_off = 200

hop_length = n_fft // 4

non_zero_frequencies_threshold = 15
zero_value_frequency = 0



input_path = 'input.wav'
output_path = 'original_griffinlim.wav'
ca_output_path = 'CA_griffinlim.wav'

def plot_histogram(hist):
    plt.plot(hist)
    plt.show()


def show_grids_matrix(grids, columns=10):
    """
    Display a list of 2D grids in a matrix layout (10 × n).
    Each grid is visualized as a grayscale image.
    """
    count = len(grids)
    rows = math.ceil(count / columns)

    fig, axes = plt.subplots(rows, columns, figsize=(columns*1.2, rows*1.2))
    axes = axes.flatten()

    for i in range(rows * columns):
        ax = axes[i]
        if i < count:
            ax.imshow(grids[i], cmap='gray', interpolation='nearest')
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def animate_grids(grids, cmap="gray", interval=200):
    fig, ax = plt.subplots()
    img = ax.imshow(grids[0], cmap=cmap, origin="upper")
    ax.axis("off")

    def update(i):
        img.set_data(grids[i])
        ax.set_title(f"t = {i}")

    anim = FuncAnimation(fig, update, frames=len(grids), interval=interval)
    plt.show()
    return anim

def visualize_grids(grids, cmap="gray"):
    """
    Visualize a list of 2D grids side by side.
    grids: list of 2D numpy arrays
    """
    n = len(grids)
    fig, axes = plt.subplots(1, n, figsize=(3*n, 3))

    if n == 1:
        axes = [axes]

    for i, g in enumerate(grids):
        ax = axes[i]
        ax.imshow(g, cmap=cmap, origin='upper')
        ax.set_title(f"Grid {i}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def normalize_array(arr):
    norm_arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    return norm_arr

def generate_original_griffinlim():
    audio, sample_rate = librosa.load(input_path, sr=None)
    n_fft = 1024
    hop_length = 512
    stft_audio = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    magnitude = np.abs(stft_audio)
    scale = 300.0
    mag_scaled = magnitude * scale
    reconstructed = librosa.griffinlim(mag_scaled,         
                                    hop_length=hop_length,
                                    win_length=n_fft)
    max_val = np.max(np.abs(reconstructed))
    if max_val > 0:
        reconstructed = reconstructed / max_val
    wavfile.write(output_path, sample_rate, (reconstructed * 32767).astype(np.int16))



# audio, sample_rate = librosa.load(input_path, sr=None)
# n_fft = 1024
# hop_length = 512
# stft_audio = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
# magnitude = np.abs(stft_audio)
# scale = 300.0
# mag_scaled = magnitude * scale
# spectrogram = mag_scaled.T
# grid = generate_grid(spectrogram[120],X,Y,V, n_fft)


grid = generate_random_grid(X,Y,V)

steps = 100
generated, grids = generate_spectrogram(grid,n_fft,steps,r1,r2,V,K,r,G, zero_value_frequency, non_zero_frequencies_threshold )


plot_histogram(generated[-1])

show_grids_matrix(grids)


plt.imshow(generated.T, aspect='auto', origin='lower', cmap='magma',
            extent=[0, generated.shape[0], 0, generated.shape[1]])
plt.show()

audio = librosa.griffinlim(generated.T * 300, 
                                hop_length=hop_length,
                                win_length=n_fft,)

wavfile.write('ca_output_path.wav', sr, (audio * 32767).astype(np.int16))