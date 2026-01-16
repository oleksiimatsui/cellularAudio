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

generations_count = 900

epsilon = 1e-4
CA_steps = 7
magnitude_scale = 300
CA_output_steps = 100
count_of_states_to_compare = 3
initial_params = Parameters( 
        # 9.889488658681318,
        # 1.1599279657085335,
        # 1.0,
        # 0.165466102635402,
        # 8,
        # 0.0,
        # 0.33,
        # 0.0,
        # 4.0,
10.0,
1.6406090232984665,
 1.0,
 0.0,
6,
 0.0,
 0.3469144984250639,
 0.6544835000429804,
 2.878856915485268
)


X = 32              #width of the grid
Y = 32              #height of the grid
V = 100             #number of CA values 
W = 513             #number of frequencies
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

def search_CA( spectrum, generations_count, CA_steps, initial_params: Parameters, count_of_states_to_compare, epsilon ):
    target_hist = spectrum[:W] / float(np.sum(spectrum))
    optimizer = CMA(
        mean=initial_params.to_vector(),
        sigma=0.5,
        population_size=8 + int(3 * np.log(len(initial_params.to_vector()))),
    )

    best_loss = float('inf')
    best_params = None
    best_grids = None
    loss_history = []

    # main optimization loop
    for generation in range(generations_count):
        solutions = []
        params_batch = []

        for _ in range(optimizer.population_size):
            x = optimizer.ask()
            params = Parameters.from_vector(x)
            params_batch.append((x, params))

        # evaluate all candidates
        losses = []
        for x, params in params_batch:
            grids = run_CA(X, Y, CA_steps, V, params)
            counts_list = [ get_values_counts(grid, V, W, params) for grid in  grids[-count_of_states_to_compare:] ]
            loss = min(
                wasserstein_distance(c / c.sum(), target_hist)
                if c.sum() > 0 else np.inf
                for c in counts_list
            )
            losses.append(loss)
            solutions.append((x, loss, grids))

        # tell CMA-ES the losses
        optimizer.tell([(sol[0], sol[1]) for sol in solutions])

        # track best
        for x, loss, grids in solutions:
            if loss < best_loss:
                best_loss = loss
                best_params = Parameters.from_vector(x)
                best_grids = grids

        loss_history.append(best_loss)
        print(f"Gen {generation}, loss={best_loss:.6f}")

        if(best_loss <= epsilon):
            break

    return best_params, best_grids, loss_history
 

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


    
folder = "violin_data/"
folder = "clarinet_data 2/"
folder = "test/"

if __name__ == "__main__":

    input_audio, sample_rate = librosa.load(folder+"input.wav", sr=None)
    # extract magnitude spectrum
    stft_audio = librosa.stft(input_audio, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    magnitude = np.abs(stft_audio)
    mag_scaled = magnitude * float( magnitude_scale )
    spectrogram = magnitude.T
    spectrum = spectrogram[spectrogram.shape[0]//2]

    # get result
   # parameters, best_grids, losses = search_CA(spectrum, generations_count, CA_steps, initial_params, count_of_states_to_compare, epsilon)
   # grids = run_CA(X,Y,CA_output_steps,V,parameters)

   # plt.plot(losses)
   # plt.savefig(folder+'loss_history.png', bbox_inches='tight')

    parameters = initial_params
    grids = run_CA(X,Y,CA_output_steps,V,parameters)
   
    counts_list = [ get_values_counts(grid, V, W, parameters) for grid in  grids ]
    multiplier = np.max(spectrogram) / np.max(counts_list)

    spectrums = [counts * multiplier for counts in counts_list]
    generated = np.array(spectrums)


    audio = librosa.griffinlim(generated.T, 
                                    hop_length=hop_length,
                                    win_length=n_fft,)
    wavfile.write(folder+'output.wav', sample_rate, (audio * 32767).astype(np.int16))


    parameters.save(folder+"parameters.txt")

    plot_spectogram(spectrogram)
    plt.savefig(folder+'original_spectrum.png', bbox_inches='tight')

    plot_spectogram(generated)
    plt.savefig(folder+'generated_spectrum.png', bbox_inches='tight')

