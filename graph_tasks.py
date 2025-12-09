import heapq
import os
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except Exception:
    plt = None
    HAS_MPL = False


def build_metro_graph() -> Tuple[nx.Graph, Dict[str, Tuple[float, float]]]:
    """Повертає спрощену модель київського метро та координати вузлів для візуалізації."""
    graph = nx.Graph()

    # Вузли з координатами для охайного розташування на площині
    nodes = {
        "Академмістечко": {"pos": (0, 8), "line": "M1"},
        "Житомирська": {"pos": (1, 7.5), "line": "M1"},
        "Святошин": {"pos": (2, 7), "line": "M1"},
        "Нивки": {"pos": (3, 6.6), "line": "M1"},
        "Берестейська": {"pos": (4, 6.2), "line": "M1"},
        "Шулявська": {"pos": (5, 5.6), "line": "M1"},
        "Політехнічний": {"pos": (6, 5.1), "line": "M1"},
        "Вокзальна": {"pos": (7, 4.6), "line": "M1"},
        "Університет": {"pos": (8, 4.4), "line": "M1"},
        "Театральна": {"pos": (9, 4.2), "line": "M1"},
        "Хрещатик": {"pos": (10, 4), "line": "M1"},
        "Арсенальна": {"pos": (11, 4), "line": "M1"},
        "Дніпро": {"pos": (12, 4.1), "line": "M1"},
        "Гідропарк": {"pos": (13, 4), "line": "M1"},
        "Лівобережна": {"pos": (14, 4), "line": "M1"},
        "Сирець": {"pos": (3, 10), "line": "M3"},
        "Дорогожичі": {"pos": (4, 9), "line": "M3"},
        "Лук'янівська": {"pos": (5, 8), "line": "M3"},
        "Золоті ворота": {"pos": (9, 5.2), "line": "M3"},
        "Олімпійська": {"pos": (9, 3), "line": "M3"},
        "Палац Україна": {"pos": (9, 2), "line": "M3"},
        "Либідська": {"pos": (9, 1), "line": "M3"},
    }

    edges = [
        # Лінія M1 (умовний час проїзду, хв)
        ("Академмістечко", "Житомирська", 4.0),
        ("Житомирська", "Святошин", 3.5),
        ("Святошин", "Нивки", 3.0),
        ("Нивки", "Берестейська", 3.0),
        ("Берестейська", "Шулявська", 3.0),
        ("Шулявська", "Політехнічний", 2.5),
        ("Політехнічний", "Вокзальна", 2.0),
        ("Вокзальна", "Університет", 2.0),
        ("Університет", "Театральна", 1.5),
        ("Театральна", "Хрещатик", 1.0),
        ("Хрещатик", "Арсенальна", 2.5),
        ("Арсенальна", "Дніпро", 1.5),
        ("Дніпро", "Гідропарк", 2.0),
        ("Гідропарк", "Лівобережна", 2.0),
        # Лінія M3 (північ-південь)
        ("Сирець", "Дорогожичі", 3.0),
        ("Дорогожичі", "Лук'янівська", 3.0),
        ("Лук'янівська", "Золоті ворота", 3.5),
        ("Золоті ворота", "Олімпійська", 4.0),
        ("Олімпійська", "Палац Україна", 2.0),
        ("Палац Україна", "Либідська", 2.5),
        # Пересадка
        ("Театральна", "Золоті ворота", 2.0),
    ]

    for name, attrs in nodes.items():
        graph.add_node(name, line=attrs["line"])

    for start, end, weight in edges:
        graph.add_edge(start, end, weight=weight)

    positions = {name: attrs["pos"] for name, attrs in nodes.items()}
    return graph, positions


def dfs_path(graph: nx.Graph, start: str, goal: str) -> Optional[List[str]]:
    """Нерекурсивний DFS, повертає шлях або None."""
    visited = set()
    stack: List[Tuple[str, List[str]]] = [(start, [start])]

    while stack:
        node, path = stack.pop()
        if node == goal:
            return path
        if node in visited:
            continue
        visited.add(node)
        neighbors = sorted(graph.neighbors(node), reverse=True)
        for neighbor in neighbors:
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))
    return None


def bfs_path(graph: nx.Graph, start: str, goal: str) -> Optional[List[str]]:
    """BFS повертає найкоротший шлях за кількістю ребер або None."""
    visited = {start}
    queue: deque[Tuple[str, List[str]]] = deque([(start, [start])])

    while queue:
        node, path = queue.popleft()
        if node == goal:
            return path
        for neighbor in sorted(graph.neighbors(node)):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None


def dijkstra(
    graph: nx.Graph, source: str
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Повертає найкоротші відстані та попередників для всіх вершин."""
    distances: Dict[str, float] = {node: float("inf") for node in graph.nodes()}
    previous: Dict[str, str] = {}
    distances[source] = 0.0

    heap: List[Tuple[float, str]] = [(0.0, source)]
    while heap:
        current_distance, node = heapq.heappop(heap)
        if current_distance > distances[node]:
            continue
        for neighbor, attrs in graph[node].items():
            weight = float(attrs.get("weight", 1.0))
            new_distance = current_distance + weight
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = node
                heapq.heappush(heap, (new_distance, neighbor))
    return distances, previous


def reconstruct_path(previous: Dict[str, str], target: str) -> List[str]:
    path = [target]
    while path[-1] in previous:
        path.append(previous[path[-1]])
    path.reverse()
    return path


def _color_for_line(line: str) -> str:
    palette = {"M1": "#e63946", "M3": "#457b9d"}
    return palette.get(line, "#444444")


def draw_graph(
    graph: nx.Graph,
    positions: Dict[str, Tuple[float, float]],
    *,
    title: str,
    filename: str,
    highlight_path: Optional[Iterable[str]] = None,
) -> None:
    if not HAS_MPL:
        print(f"Пропускаю візуалізацію '{title}': matplotlib недоступний.")
        return
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    node_colors = [_color_for_line(graph.nodes[n].get("line")) for n in graph.nodes]
    edge_colors = ["#b0b0b0"] * graph.number_of_edges()
    widths = [2.0] * graph.number_of_edges()

    if highlight_path:
        path_edges = {
            tuple(sorted((u, v))) for u, v in zip(highlight_path, highlight_path[1:])
        }
        for idx, (u, v) in enumerate(graph.edges()):
            if tuple(sorted((u, v))) in path_edges:
                edge_colors[idx] = "#ff9f1c"
                widths[idx] = 3.5

    plt.figure(figsize=(10, 8))
    nx.draw(
        graph,
        positions,
        with_labels=True,
        node_color=node_colors,
        edge_color=edge_colors,
        width=widths,
        node_size=800,
        font_size=8,
        font_weight="bold",
    )
    labels = nx.get_edge_attributes(graph, "weight")
    nx.draw_networkx_edge_labels(graph, positions, edge_labels=labels, font_size=7)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def main() -> None:
    graph, positions = build_metro_graph()

    print("Характеристики графа:")
    print(f"  Вершин: {graph.number_of_nodes()}")
    print(f"  Ребер: {graph.number_of_edges()}")
    degrees = {node: deg for node, deg in graph.degree()}
    print(f"  Середній ступінь: {sum(degrees.values()) / len(degrees):.2f}")

    draw_graph(
        graph,
        positions,
        title="Спрощена модель київського метро",
        filename="images/metro_graph.png",
    )

    start, goal = "Академмістечко", "Либідська"
    dfs_route = dfs_path(graph, start, goal)
    bfs_route = bfs_path(graph, start, goal)

    print("\nПошук шляху між станціями:")
    print(f"  Старт: {start}")
    print(f"  Фініш: {goal}")
    print(f"  DFS шлях: {' -> '.join(dfs_route) if dfs_route else 'немає шляху'}")
    print(f"  BFS шлях: {' -> '.join(bfs_route) if bfs_route else 'немає шляху'}")
    if dfs_route and bfs_route:
        print("  Коментар: BFS мінімізує кількість ребер, DFS залежить від порядку обходу.")

    distances, previous = dijkstra(graph, start)
    shortest_path = reconstruct_path(previous, goal)

    print("\nНайкоротші відстані (Дейкстра) від старту:")
    for node, distance in sorted(distances.items(), key=lambda x: x[1]):
        print(f"  {node}: {distance:.1f} хв")

    print("\nНайкоротший маршрут за часом:")
    print(f"  {' -> '.join(shortest_path)}")
    print(f"  Загальний час: {distances[goal]:.1f} хв")

    draw_graph(
        graph,
        positions,
        title="Маршрут Дейкстри",
        filename="images/dijkstra_paths.png",
        highlight_path=shortest_path,
    )


if __name__ == "__main__":
    main()

