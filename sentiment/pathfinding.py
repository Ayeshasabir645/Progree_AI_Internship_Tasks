

import heapq
import time
import random
import os

EMPTY   = 0
WALL    = 1
START   = 2
END     = 3
PATH    = 4
VISITED = 5

SYMBOLS = {
    EMPTY:   ".",
    WALL:    "█",
    START:   "S",
    END:     "E",
    PATH:    "★",
    VISITED: "○",
}

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def euclidean(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

def chebyshev(a, b):
    return max(abs(a[0]-b[0]), abs(a[1]-b[1]))

def create_grid(rows, cols, wall_density=0.28, seed=42):
    random.seed(seed)
    grid = [[EMPTY]*cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if random.random() < wall_density:
                grid[r][c] = WALL
    return grid

def get_neighbors(grid, node):
    rows, cols = len(grid), len(grid[0])
    r, c = node
    directions = [(-1,0),(1,0),(0,-1),(0,1)]  # 4-directional
    neighbors = []
    for dr, dc in directions:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != WALL:
            neighbors.append((nr, nc))
    return neighbors

def astar(grid, start, end, heuristic=manhattan):
    open_set   = []
    heapq.heappush(open_set, (0, start))
    came_from  = {}
    g_score    = {start: 0}
    f_score    = {start: heuristic(start, end)}
    visited    = set()
    nodes_expanded = 0

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        nodes_expanded += 1

        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, nodes_expanded, visited

        for neighbor in get_neighbors(grid, current):
            tentative_g = g_score[current] + 1
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor]   = tentative_g
                f_score[neighbor]   = tentative_g + heuristic(neighbor, end)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None, nodes_expanded, visited

def dijkstra(grid, start, end):
    open_set   = []
    heapq.heappush(open_set, (0, start))
    came_from  = {}
    dist       = {start: 0}
    visited    = set()
    nodes_expanded = 0

    while open_set:
        cost, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        nodes_expanded += 1

        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, nodes_expanded, visited

        for neighbor in get_neighbors(grid, current):
            new_cost = dist[current] + 1
            if new_cost < dist.get(neighbor, float("inf")):
                dist[neighbor]      = new_cost
                came_from[neighbor] = current
                heapq.heappush(open_set, (new_cost, neighbor))

    return None, nodes_expanded, visited

def greedy_bfs(grid, start, end, heuristic=manhattan):
    open_set   = []
    heapq.heappush(open_set, (heuristic(start, end), start))
    came_from  = {}
    visited    = set()
    nodes_expanded = 0

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        nodes_expanded += 1

        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, nodes_expanded, visited

        for neighbor in get_neighbors(grid, current):
            if neighbor not in visited:
                came_from[neighbor] = current
                heapq.heappush(open_set, (heuristic(neighbor, end), neighbor))

    return None, nodes_expanded, visited

def visualize_grid(grid, start, end, path=None, visited=None, title="Grid"):
    rows, cols = len(grid), len(grid[0])
    vis = [row[:] for row in grid]

    if visited:
        for r, c in visited:
            if vis[r][c] == EMPTY:
                vis[r][c] = VISITED

    if path:
        for r, c in path:
            if vis[r][c] not in (START, END):
                vis[r][c] = PATH

    vis[start[0]][start[1]] = START
    vis[end[0]][end[1]]     = END

    print(f"\n  {title}")
    print("  " + "─" * (cols * 2 + 1))
    for row in vis:
        print("  │ " + " ".join(SYMBOLS[cell] for cell in row) + " │")
    print("  " + "─" * (cols * 2 + 1))

def run_experiment(rows, cols, start, end, wall_density=0.28, seed=42):
    grid = create_grid(rows, cols, wall_density, seed)
    grid[start[0]][start[1]] = EMPTY
    grid[end[0]][end[1]]     = EMPTY

    print(f"\n  Grid: {rows}×{cols} | Walls: {wall_density*100:.0f}% | "
          f"Start: {start} | End: {end}")

    algorithms = {
        "A* (Manhattan)":  lambda: astar(grid, start, end, manhattan),
        "A* (Euclidean)":  lambda: astar(grid, start, end, euclidean),
        "A* (Chebyshev)":  lambda: astar(grid, start, end, chebyshev),
        "Dijkstra":        lambda: dijkstra(grid, start, end),
        "Greedy BFS":      lambda: greedy_bfs(grid, start, end, manhattan),
    }

    results = {}
    best_algo = None
    best_path = None
    best_visited = None

    print(f"\n  {'Algorithm':<20} {'Path Len':>9} {'Nodes Exp':>10} {'Time(ms)':>10} {'Found':>6}")
    print("  " + "─" * 60)

    for name, fn in algorithms.items():
        t0 = time.perf_counter()
        path, nodes_exp, visited = fn()
        elapsed = (time.perf_counter() - t0) * 1000

        path_len = len(path) if path else 0
        found    = "✅" if path else "❌"
        results[name] = {
            "path_len":  path_len,
            "nodes_exp": nodes_exp,
            "time_ms":   round(elapsed, 4),
            "found":     bool(path),
        }
        print(f"  {name:<20} {path_len:>9} {nodes_exp:>10} {elapsed:>9.4f}ms {found:>6}")

        if path and (best_path is None or path_len < len(best_path)):
            best_algo    = name
            best_path    = path
            best_visited = visited

    return grid, best_path, best_visited, best_algo, results

def main():
    print("=" * 60)
    print("  Heuristic Graph Pathfinding Agent Search Engine")
    print("  Progree AI Internship 2026 — Ayesha Sabir")
    print("=" * 60)

    experiments = [
        # (rows, cols, start,    end,       density, seed, label)
        (10, 15, (0,0),  (9,14),  0.25, 1,  "Small Grid  10×15"),
        (15, 20, (0,0),  (14,19), 0.28, 42, "Medium Grid 15×20"),
        (20, 25, (0,0),  (19,24), 0.30, 99, "Large Grid  20×25"),
        (12, 18, (1,1),  (10,16), 0.35, 7,  "Dense Grid  12×18 (35% walls)"),
    ]

    all_results = []

    for rows, cols, start, end, density, seed, label in experiments:
        print("\n" + "=" * 60)
        print(f"  EXPERIMENT: {label}")
        print("=" * 60)

        grid, best_path, best_visited, best_algo, results = run_experiment(
            rows, cols, start, end, density, seed
        )

        if best_path:
            visualize_grid(grid, start, end, best_path, best_visited,
                           title=f"Best Path — {best_algo}")
            print(f"\n  🏆 Best Algorithm : {best_algo}")
            print(f"  📍 Path Length    : {len(best_path)} steps")
            print(f"  🔍 Nodes Explored : {results[best_algo]['nodes_exp']}")
            print(f"  ⏱️  Time           : {results[best_algo]['time_ms']} ms")
        else:
            visualize_grid(grid, start, end, title="No path found")
            print("\n  ❌ No path found — try different grid settings")

        all_results.append((label, results))

    print("\n" + "=" * 60)
    print("  OVERALL PERFORMANCE SUMMARY")
    print("=" * 60)

    algo_names = ["A* (Manhattan)", "A* (Euclidean)", "A* (Chebyshev)",
                  "Dijkstra", "Greedy BFS"]

    for label, results in all_results:
        print(f"\n  📊 {label}")
        print(f"  {'Algorithm':<20} {'Path':>6} {'Nodes':>8} {'ms':>10}")
        print("  " + "─" * 48)
        for algo in algo_names:
            r = results[algo]
            status = f"{r['path_len']:>6}" if r["found"] else "  N/A "
            print(f"  {algo:<20} {status} {r['nodes_exp']:>8} {r['time_ms']:>9.4f}")

    print("\n" + "=" * 60)
    print("  KEY OBSERVATIONS")
    print("=" * 60)
    print("""
  1. A* (Manhattan) — Best overall: shortest paths with
     fewest nodes expanded. Ideal for grid navigation.

  2. Dijkstra       — Guarantees optimal path but explores
     more nodes since it has no heuristic guidance.

  3. Greedy BFS     — Fastest runtime but may find
     suboptimal paths; trades accuracy for speed.

  4. A* (Euclidean) — Slightly more nodes than Manhattan
     on grids but still near-optimal performance.

  5. A* (Chebyshev) — Best for 8-directional movement
     but conservative on 4-directional grids.

  CONCLUSION: A* with Manhattan heuristic is the most
  efficient algorithm for grid-based pathfinding tasks.
    """)

    print("=" * 60)
    print("  ✅ Task 3 Complete — Progree AI Internship 2026")
    print("  Algorithms: A* Search | Dijkstra | Greedy BFS")
    print("  Heuristics: Manhattan | Euclidean | Chebyshev")
    print("=" * 60)

if __name__ == "__main__":
    main()