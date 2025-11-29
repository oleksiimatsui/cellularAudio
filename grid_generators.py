

import numpy as np
from automata import step
import numpy as np

def generate_random_grid(width, height, V):
    grid = np.zeros((height, width), dtype=np.int32)
    h, w = grid.shape
    for y in range(h):
        for x in range(w):
            grid[y,x] = np.random.randint(low=0, high=V )
    return grid

def generate_tonal_grid(width, height, V):
    # grid = np.full((height, width), V//20, dtype=np.int32)
    grid = np.zeros((height, width), dtype=np.int32)
    grid[height//2,width//2] = V//20
    return grid

def round_to_sum(floats, N):
    floats = np.array(floats, dtype=float)
    ints = np.floor(floats).astype(int)
    missing = int(N - ints.sum())
    if missing > 0:
        frac = floats - np.floor(floats)
        order = np.argsort(-frac)[:missing]
        ints[order] += 1
    return ints

def spectrum_to_counts(spectrum, V, X, Y, n_fft):
    max_bin = n_fft//2
    spectrum_sum = spectrum.sum()
    bin_counts = (spectrum / spectrum_sum) * (X * Y)
    counts = np.zeros(V)
    for i in range(0, max_bin + 1):
        value = bin_to_value(i, max_bin, V)
        counts[ value ] += bin_counts[i]
    return round_to_sum(counts, X * Y)

def generate_grid(spectrum, X, Y, V, n_fft):
    counts = spectrum_to_counts(spectrum, V, X, Y, n_fft)
    vals = []
    for v in range(V):
        vals.extend([v] * counts[v])
    vals = np.array(vals, dtype=np.int32)
    np.random.shuffle(vals)
    grid = vals.reshape(Y, X)
    return grid

def bin_to_value(bin, max_bin, V):
    return int(bin * (V-1) / max_bin)

def value_to_bin(value, max_bin, V, zero_value_frequency, non_zero_frequencies_threshold):
    if(value < non_zero_frequencies_threshold):
        return zero_value_frequency
    return int((value + zero_value_frequency))
    
    #* max_bin / (V-1))


def get_values_counts(grid, V):
    counts = np.zeros(V, dtype=np.float32)
    counts[0] = 0
    for s in range(1, V):
        counts[s] = np.sum(grid == s)
    return counts

def get_spectrum(counts, V, X, Y, n_fft, zero_value_frequency, non_zero_frequencies_threshold):
    spectrum = np.zeros(n_fft//2+1, dtype=np.float32)
    max_bin = n_fft//2
    for i in range(0, V-1):
        bin = value_to_bin(i, max_bin, V, zero_value_frequency, non_zero_frequencies_threshold)
        spectrum[ bin ] = counts[i] / ( X * Y )
    return spectrum

def generate_spectrogram(grid,n_fft,steps,r1,r2,V,K,r,G, zero_value_frequency, non_zero_frequencies_threshold):
    Y, X = grid.shape
    original_grid = grid
    original_spectrum = get_spectrum(get_values_counts(grid, V),V,X,Y,n_fft, zero_value_frequency, non_zero_frequencies_threshold)
    grids = [original_grid]
    spectrogram = [original_spectrum]
    for t in range(steps):
        spectrum = get_spectrum(get_values_counts(grid, V),V,X,Y,n_fft, zero_value_frequency, non_zero_frequencies_threshold)
        spectrogram.append(spectrum)
        grid = step(grid,r1,r2,V,K,r,G)
        grids.append(grid)
    spectrogram = np.array(spectrogram)
    return spectrogram, grids
