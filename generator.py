
import math
import numpy as np
import librosa
import matplotlib.pyplot as plt
from automata import step
import scipy.io.wavfile as wavfile
import numpy as np
import librosa
import scipy.io.wavfile as wavfile
from scipy.stats import wasserstein_distance
from cmaes import CMA
from parameters import Parameters

epsilon = 1e-4
magnitude_scale = 300
CA_output_steps = 1000
initial_params = Parameters(
# 0.04,
# 0.05,
#  0.0,
#  0.0,
# 1,
#  0.0,
#  0.0,
#  0,
#  1

 2,
0.06,
0.8,
 0,
 2,
 0.05,
 0.01,
 0.0,
  1,

# super cool sound:
#  10,
# 1,
# 0.3,
#  0.0,
#  1,
#  0.10,
#  0.01,
#  0.0,
#   1,

)

X = 32              #width of the grid
Y = 32              #height of the grid
V = 100             #number of CA values 
W = 200             #number of frequencies
n_fft = 1024        #FFT size
sr = 44100          #sample rate for output
hop_length = n_fft // 4


def generate_random_grid(width, height, V):
    return np.random.randint(0, V, size=(height, width), dtype=np.int32)

def run_CA(X,Y,steps,V,params):
    grid = generate_random_grid(X,Y,V)
    grids = []
    for t in range(steps):
        grid = step(grid,V,params)
        grids.append(grid)
    return grids

def get_values_counts(grid, V, W, params: Parameters ):
    counts = np.zeros(W, dtype=np.float32)
    offset_int = int(params.offset * V) 
    for s in range( int(params.bottom_cut * V), V - int(params.top_cut * V)):
        index = int(offset_int + (s * params.scale))
        if(index > W-1): 
            continue
        counts[index] = np.sum(grid == s)
    return counts 

def plot_spectogram(spectrogram):
    plt.close()
    eps = 1e-9  # to avoid log(0)
    spec_db = 10 * np.log10(spectrogram + eps)
    plt.imshow(
        spec_db.T,
        aspect='auto',
        origin='lower',
        cmap='magma',
      #  extent=[0, spec_db.shape[0], 0, spec_db.shape[1]]
    )
    plt.colorbar(label='Power (dB)')

def normalize_audio(audio):
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio  # silent audio, nothing to normalize
    return audio / peak
    
folder = "test/"


if __name__ == "__main__":
    parameters = initial_params
    grids = run_CA(X,Y,CA_output_steps,V,parameters)
    counts_list = [ get_values_counts(grid, V, W, parameters) for grid in  grids ]
    spectrums = [ counts / (X*Y) for counts in counts_list]
    spectrums = np.array(spectrums)
    Y,X = spectrums.shape
    generated = np.zeros((Y, n_fft//2+1))
    for y in range(Y):
        for x in range(X):
            generated[y][x] = spectrums[y][x]
    audio = normalize_audio(librosa.griffinlim(generated.T, 
                                    hop_length=hop_length,
                                    win_length=n_fft,))
    
    wavfile.write(folder+'output.wav', sr, (audio * 32767).astype(np.int16))
    parameters.save(folder+"parameters.txt")
    plot_spectogram(generated)
    plt.savefig(folder+'generated_spectrum.png', bbox_inches='tight')

