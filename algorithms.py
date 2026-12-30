import math
import random
import time
from typing import Dict, List, Tuple, Any
import numpy as np


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line great-circle distance in kilometers between two GPS points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * R * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def build_distance_matrix(coords: List[Tuple[float, float]]) -> np.ndarray:
    """Build an n x n symmetric Haversine distance matrix."""
    n = len(coords)
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            dist[i, j] = d
            dist[j, i] = d
    return dist


def route_distance(route: List[int], dist_matrix: np.ndarray) -> float:
    """Total closed-loop distance: visits every index in route and returns to route[0]."""
    if len(route) <= 1:
        return 0.0
    total = 0.0
    for i in range(len(route) - 1):
        total += dist_matrix[route[i], route[i + 1]]
    total += dist_matrix[route[-1], route[0]]
    return float(total)


def nearest_neighbor(
    dist_matrix: np.ndarray,
    start_idx: int = 0,
    allowed_indices: List[int] | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    nodes = list(range(len(dist_matrix))) if allowed_indices is None else list(allowed_indices)
    if start_idx not in nodes:
        nodes = [start_idx] + nodes

    unvisited = set(nodes)
    unvisited.remove(start_idx)
    route = [start_idx]
    convergence = []

    current = start_idx
    while unvisited:
        nxt = min(unvisited, key=lambda j: dist_matrix[current, j])
        route.append(nxt)
        unvisited.remove(nxt)
        current = nxt
        convergence.append(route_distance(route, dist_matrix))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_km = route_distance(route, dist_matrix)
    if not convergence:
        convergence = [total_km]

    return {
        "algorithm": "Nearest Neighbor",
        "route": route,
        "distance_km": total_km,
        "time_ms": elapsed_ms,
        "iterations": max(1, len(route) - 1),
        "convergence": convergence,
    }


def hill_climbing_2opt(
    dist_matrix: np.ndarray,
    start_idx: int = 0,
    max_iterations: int = 200,
    allowed_indices: List[int] | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    init = nearest_neighbor(dist_matrix, start_idx=start_idx, allowed_indices=allowed_indices)
    best_route = init["route"][:]
    best_dist = init["distance_km"]
    convergence = [best_dist]
    iterations = 0
    n = len(best_route)

    improved = True
    while improved and iterations < max_iterations and n > 3:
        improved = False
        iterations += 1
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                candidate = best_route[:i] + best_route[i : j + 1][::-1] + best_route[j + 1 :]
                cand_dist = route_distance(candidate, dist_matrix)
                if cand_dist + 1e-9 < best_dist:
                    best_route = candidate
                    best_dist = cand_dist
                    improved = True
        convergence.append(best_dist)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "algorithm": "Hill Climbing (2-opt)",
        "route": best_route,
        "distance_km": best_dist,
        "time_ms": elapsed_ms,
        "iterations": max(1, iterations),
        "convergence": convergence,
    }


def simulated_annealing(
    dist_matrix: np.ndarray,
    start_idx: int = 0,
    initial_temp: float = 100.0,
    cooling_rate: float = 0.992,
    min_temp: float = 0.01,
    max_iterations: int = 1000,
    seed: int = 42,
    allowed_indices: List[int] | None = None,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    init = nearest_neighbor(dist_matrix, start_idx=start_idx, allowed_indices=allowed_indices)
    current = init["route"][:]
    current_dist = init["distance_km"]
    best = current[:]
    best_dist = current_dist
    convergence = [best_dist]

    n = len(current)
    temp = initial_temp
    iterations = 0

    while temp > min_temp and iterations < max_iterations and n > 3:
        iterations += 1
        i, j = sorted(rng.sample(range(1, n), 2))
        candidate = current[:i] + current[i : j + 1][::-1] + current[j + 1 :]
        cand_dist = route_distance(candidate, dist_matrix)
        delta = cand_dist - current_dist

        if delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
            current = candidate
            current_dist = cand_dist
            if current_dist < best_dist:
                best = current[:]
                best_dist = current_dist

        temp *= cooling_rate
        if iterations % 10 == 0 or iterations == max_iterations:
            convergence.append(best_dist)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "algorithm": "Simulated Annealing",
        "route": best,
        "distance_km": best_dist,
        "time_ms": elapsed_ms,
        "iterations": max(1, iterations),
        "convergence": convergence,
    }


def _order_crossover(parent1: List[int], parent2: List[int], rng: random.Random) -> List[int]:
    """TSP-safe Order Crossover (OX) keeping index 0 (start hub) fixed."""
    size = len(parent1)
    if size <= 3:
        return parent1[:]
    a, b = sorted(rng.sample(range(1, size), 2))
    child = [None] * size
    child[0] = parent1[0]
    child[a : b + 1] = parent1[a : b + 1]

    fill = [gene for gene in parent2[1:] if gene not in child]
    idx = 0
    for pos in range(1, size):
        if child[pos] is None:
            child[pos] = fill[idx]
            idx += 1
    return child


def _mutate_swap(route: List[int], mutation_rate: float, rng: random.Random) -> List[int]:
    r = route[:]
    if len(r) > 3 and rng.random() < mutation_rate:
        i, j = rng.sample(range(1, len(r)), 2)
        r[i], r[j] = r[j], r[i]
    return r


def genetic_algorithm(
    dist_matrix: np.ndarray,
    start_idx: int = 0,
    population_size: int = 60,
    generations: int = 120,
    mutation_rate: float = 0.2,
    elite_size: int = 6,
    seed: int = 42,
    allowed_indices: List[int] | None = None,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    nodes = list(range(len(dist_matrix))) if allowed_indices is None else list(allowed_indices)
    if start_idx in nodes:
        nodes.remove(start_idx)

    if len(nodes) <= 2:
        route = [start_idx] + nodes
        d = route_distance(route, dist_matrix)
        return {
            "algorithm": "Genetic Algorithm (OX)",
            "route": route,
            "distance_km": d,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
            "iterations": 1,
            "convergence": [d],
        }

    nn_route = nearest_neighbor(dist_matrix, start_idx=start_idx, allowed_indices=[start_idx] + nodes)["route"]
    population = [nn_route]
    for _ in range(population_size - 1):
        perm = nodes[:]
        rng.shuffle(perm)
        population.append([start_idx] + perm)

    def fitness(r: List[int]) -> float:
        return 1.0 / (1.0 + route_distance(r, dist_matrix))

    best_route = nn_route[:]
    best_dist = route_distance(best_route, dist_matrix)
    convergence = [best_dist]

    for _gen in range(generations):
        population.sort(key=lambda r: route_distance(r, dist_matrix))
        if route_distance(population[0], dist_matrix) < best_dist:
            best_route = population[0][:]
            best_dist = route_distance(best_route, dist_matrix)

        next_gen = [r[:] for r in population[: min(elite_size, len(population))]]
        while len(next_gen) < population_size:
            p1 = max(rng.sample(population, min(4, len(population))), key=fitness)
            p2 = max(rng.sample(population, min(4, len(population))), key=fitness)
            child = _order_crossover(p1, p2, rng)
            child = _mutate_swap(child, mutation_rate, rng)
            next_gen.append(child)

        population = next_gen
        convergence.append(best_dist)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "algorithm": "Genetic Algorithm (OX)",
        "route": best_route,
        "distance_km": best_dist,
        "time_ms": elapsed_ms,
        "iterations": generations,
        "convergence": convergence,
    }


def _optimize_single_bucket(
    algo_name: str,
    dist_matrix: np.ndarray,
    start_idx: int,
    bucket_indices: List[int],
    params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if not bucket_indices:
        return {
            "algorithm": algo_name,
            "route": [start_idx],
            "distance_km": 0.0,
            "time_ms": 0.0,
            "iterations": 0,
            "convergence": [0.0],
        }
    p = params or {}
    allowed = [start_idx] + bucket_indices
    if algo_name == "Nearest Neighbor":
        return nearest_neighbor(dist_matrix, start_idx=start_idx, allowed_indices=allowed)
    if algo_name == "Hill Climbing (2-opt)":
        return hill_climbing_2opt(
            dist_matrix,
            start_idx=start_idx,
            max_iterations=int(p.get("hc_max_iter", 200)),
            allowed_indices=allowed,
        )
    if algo_name == "Simulated Annealing":
        return simulated_annealing(
            dist_matrix,
            start_idx=start_idx,
            initial_temp=float(p.get("sa_temp", 100.0)),
            cooling_rate=float(p.get("sa_cooling", 0.992)),
            max_iterations=int(p.get("sa_max_iter", 1000)),
            seed=int(p.get("seed", 42)),
            allowed_indices=allowed,
        )
    return genetic_algorithm(
        dist_matrix,
        start_idx=start_idx,
        population_size=int(p.get("ga_pop", 60)),
        generations=int(p.get("ga_gen", 120)),
        mutation_rate=float(p.get("ga_mut", 0.2)),
        seed=int(p.get("seed", 42)),
        allowed_indices=allowed,
    )


def run_priority_aware_tsp(
    algo_name: str,
    dist_matrix: np.ndarray,
    start_idx: int,
    stops_meta: List[Dict[str, Any]],
    params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Solves a priority-constrained multi-stop route:
      1. P0 (Medicine / Cold-Chain) locked to the front of the route.
      2. P1 (Commercial / COD) + any P2 aged >= 72h (anti-starvation escalation).
      3. Remaining P2 (Raw Material) fill-in stops.
      4. Returns to start_idx.
    """
    p0_idx, p1_idx, p2_idx = [], [], []
    escalated_ids = []

    for meta in stops_meta:
        idx = meta["matrix_idx"]
        if idx == start_idx:
            continue
        tier = str(meta.get("priority_tier", "P1")).upper()
        age_hours = float(meta.get("age_hours", 0.0))

        if tier == "P0":
            p0_idx.append(idx)
        elif tier == "P2" and age_hours >= 72.0:
            p1_idx.append(idx)
            escalated_ids.append(meta.get("tracking_id", f"IDX-{idx}"))
        elif tier == "P2":
            p2_idx.append(idx)
        else:
            p1_idx.append(idx)

    final_route = [start_idx]
    current_start = start_idx
    total_time_ms = 0.0
    total_iterations = 0
    combined_convergence: List[float] = []

    for bucket in (p0_idx, p1_idx, p2_idx):
        if not bucket:
            continue
        res = _optimize_single_bucket(algo_name, dist_matrix, current_start, bucket, params)
        ordered_bucket = [n for n in res["route"] if n != current_start]
        final_route.extend(ordered_bucket)
        current_start = final_route[-1]
        total_time_ms += res["time_ms"]
        total_iterations += res["iterations"]
        combined_convergence.extend(res["convergence"])

    total_km = route_distance(final_route, dist_matrix)
    return {
        "algorithm": algo_name,
        "route": final_route,
        "distance_km": total_km,
        "time_ms": total_time_ms,
        "iterations": max(1, total_iterations),
        "convergence": combined_convergence if combined_convergence else [total_km],
        "p0_count": len(p0_idx),
        "p1_count": len(p1_idx),
        "p2_count": len(p2_idx),
        "escalated_tracking_ids": escalated_ids,
    }


def compare_algorithms(
    dist_matrix: np.ndarray,
    start_idx: int,
    stops_meta: List[Dict[str, Any]] | None = None,
    params: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Run all 4 algorithms under identical conditions and compute % improvement over NN."""
    names = [
        "Nearest Neighbor",
        "Hill Climbing (2-opt)",
        "Simulated Annealing",
        "Genetic Algorithm (OX)",
    ]
    results = []
    for name in names:
        if stops_meta is not None:
            res = run_priority_aware_tsp(name, dist_matrix, start_idx, stops_meta, params)
        else:
            res = _optimize_single_bucket(
                name, dist_matrix, start_idx, [i for i in range(len(dist_matrix)) if i != start_idx], params
            )
        results.append(res)

    nn_dist = results[0]["distance_km"]
    for res in results:
        if nn_dist > 0:
            res["improvement_pct"] = ((nn_dist - res["distance_km"]) / nn_dist) * 100.0
        else:
            res["improvement_pct"] = 0.0
    return results
