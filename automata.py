import numpy as np

from parameters import Parameters

def infected_number(grid, x, y, r, V):
    h, w = grid.shape
    count = 0
    ys = [(y + dy) % h for dy in range(-r, r+1)]
    xs = [(x + dx) % w for dx in range(-r, r+1)]
    for yy in ys:
        for xx in xs:
            # if yy == y and xx == x:
            #     continue
            if grid[yy,xx] > 0 and grid[yy,xx] < V - 1:
                count += 1
    return count

def ill_number(grid, x, y, r, V):
    h, w = grid.shape
    count = 0
    ys = [(y + dy) % h for dy in range(-r, r+1)]
    xs = [(x + dx) % w for dx in range(-r, r+1)]
    for yy in ys:
        for xx in xs:
            # if yy == y and xx == x:
            #     continue
            if grid[yy,xx] == V-1:
                count += 1
    return count

def get_sum(grid, x, y, r):
    h, w = grid.shape
    s = 0
    ys = [(y + dy) % h for dy in range(-r, r+1)]
    xs = [(x + dx) % w for dx in range(-r, r+1)]
    for yy in ys:
        for xx in xs:
            # if yy == y and xx == x:
            #     continue
            s += grid[yy, xx]
    return s

from functools import partial
from multiprocessing import Pool, cpu_count


alpha = 2
def compute_at_point(grid, V, x, y, p: Parameters):
    current = grid[y, x]
    # if cell is healthy, it becomes infected
    if(current == 0):
        A = infected_number(grid, x, y, p.r, V) 
        B = ill_number(grid, x, y, p.r, V) 
        return min(max( int((A/float(p.r1)) + (B/float(p.r2)) + (p.i * V)), 0), V-1)
    # if cell is infected, it becomes more infected
    elif current < V-1:
        A = infected_number(grid, x, y, p.r, V)
        return max(min( get_sum(grid, x, y, p.r)/(float(A)) + (p.g*V), V-1 ), 0 ) 
        # if cell is ill, it dies and reborns
    else:
        return 0
    



def step(grid,  V, params):
    h, w = grid.shape
    new_grid = np.zeros_like(grid)
    for y in range(h):
        for x in range(w):
            new_grid[y, x] = compute_at_point(grid, V, x, y, params)
    return new_grid


def step_parallel(grid, r1, r2, V, K, r, speed):
    h, w = grid.shape
    new_grid = np.zeros_like(grid)
    coords = [ (x, y ) for y in range(h) for x in range(w) ]
    func = partial(compute_at_point, grid, (r1, r2, V, K, r, speed))

    total_tasks = len(coords)
    chunksize = total_tasks // 4

    with Pool() as p:
        values = p.starmap(func, coords, chunksize=chunksize)
        new_grid = np.array(values, dtype=grid.dtype).reshape(h, w)
    return new_grid








