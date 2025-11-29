import numpy as np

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

def step(grid, r1, r2, V, K, r, G):
    h, w = grid.shape
    new_grid = np.zeros_like(grid)
    for y in range(h):
        for x in range(w):
            current = grid[y, x]
            # if cell is healthy, it becomes infected
            if(current == 0):
                A = infected_number(grid, x, y, r, V)
                B = ill_number(grid, x, y, r, V)
                new_grid[y, x] = max( int((A/float(r1)) + (B/float(r2))), 0)
            # if cell is infected, it becomes more infected
            elif current < V-1:
                A = infected_number(grid, x, y, r, V)
                new_grid[y, x] = min( get_sum(grid, x, y, r)//A + K, V-1 )
            # if cell is ill, it dies and reborns
            else:
                new_grid[y, x] = 0
    return new_grid








