
import numpy as np
import librosa
import matplotlib.pyplot as plt
from automata import step
import scipy.io.wavfile as wavfile
import numpy as np
import librosa
import scipy.io.wavfile as wavfile
from automata import generate_spectrogram
from grid_generators import generate_grid


def run_and_synthesize():
    grid = generate_random_grid(X, Y, V)
    spectrogram = []
    for t in range(spectrogram_steps):
        counts = np.zeros(V, dtype=np.float32)
        counts[0] = 0
        for s in range(1, V-1):
            counts[s] = np.sum(grid == s)
        spectrum = np.zeros(n_fft//2+1, dtype=np.float32)
        max_bin = n_fft//2
        for i in range(0, V-1):
            bin = int(i * max_bin / (V-1))
            spectrum[ bin ] = counts[i] / ( X * Y )
            # if(max_count != 0):
            #     spectrum[ bin ] = counts[i] / max_count
            # else:
            #     spectrum[ bin ] = counts[i]
        spectrogram.append(spectrum)
        grid = step(grid,r1,r2,V,K,r)
    spectrogram = np.array(spectrogram)
    # visualize spectrogram-like image (frames x bins)
    fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True)
    ax[0].imshow(spectrogram.T, aspect='auto', origin='lower', cmap='magma',
            extent=[0, spectrogram.shape[0], 0, spectrogram.shape[1]])
    audio = librosa.griffinlim(spectrogram.T * 300, 
                                hop_length=hop_length,
                                win_length=n_fft,)
    plt.show()
    wavfile.write('generated.wav', sr, (audio * 32767).astype(np.int16))