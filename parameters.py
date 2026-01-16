import numpy as np


def normalize(value, range, integer=False):
    # map real number to [0,1] via sigmoid
    x01 = 1.0 / (1.0 + np.exp(-value))
    val = range[0] + x01 * (range[1] - range[0])
    if integer:
        val = int(round(val))
    return val  


class Parameters:
    r1 = 0.04            #infecting by infected cells inverse coefficient
    r2 = 0.5             #infecting by ill cells inverse coefficient
    g = 0.5              #health offset
    i = 0.2              #infection offset
    r = 1                #radius of neighborhood
    bottom_cut = 0       #bottom cut 
    top_cut = 0          #top_cut
    offset = 0           #offset
    scale = 0            #scale

    def __init__(self, r1, r2, g, i, r, bottom_cut, top_cut, offset, scale):
        self.r1 = r1
        self.r2 = r2
        self.g = g
        self.i = i
        self.r = r
        self.bottom_cut = bottom_cut
        self.top_cut = top_cut
        self.offset = offset
        self.scale = scale
    
    @staticmethod
    def dim():
        return 9

    @staticmethod
    def from_vector(v):
        return Parameters(
            np.clip(v[0], 1e-4, 10),
            np.clip(v[1], 1e-4, 10),
            np.clip(v[2], 0, 1),
            np.clip(v[3], 0, 1),
            round(np.clip(v[4], 1, 10)),
            np.clip(v[5], 0, 1),
            np.clip(v[6], 0, 1),
            np.clip(v[7], 0, 4),
            np.clip(v[8], 1, 4),
        )

    def to_vector(self):
        return np.array([self.r1,self.r2,self.g,self.i,self.r, self.bottom_cut, self.top_cut, self.offset, self.scale ])
    

    def save(self, filename):
        with open(filename, "w") as f:
            f.write(f"r1 = {self.r1}\n")
            f.write(f"r2 = {self.r2}\n")
            f.write(f"g = {self.g}\n")
            f.write(f"i = {self.i}\n")
            f.write(f"r = {self.r}\n")
            f.write(f"bottom_cut = {self.bottom_cut}\n")
            f.write(f"top_cut = {self.top_cut}\n")
            f.write(f"offset = {self.offset}\n")
            f.write(f"scale = {self.scale}\n")