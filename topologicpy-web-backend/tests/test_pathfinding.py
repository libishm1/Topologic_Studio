"""Pathfinding, fire spread, RL and engine parity."""
from __future__ import annotations

import math

import numpy as np
import pytest

from app.graphs import fire as fire_model
from app.graphs import pathfinding
from app.graphs.rl import q_learning_path
from app.graphs.topologic_engine import available as topologic_available
from app.store import GraphStore, NavGraph


class TestAStar:
    def test_finds_the_manhattan_optimum(self, grid_graph):
        index = grid_graph.meta["index"]
        start, end = index[(0, 0)], index[(11, 11)]
        result = pathfinding.astar(grid_graph, start, end)
        assert result.found
        # Unit grid, no diagonals: the optimum is 22 steps of length 1.
        assert result.cost == pytest.approx(22.0)
        assert len(result.node_ids) == 23

    def test_same_node(self, grid_graph):
        result = pathfinding.astar(grid_graph, 5, 5)
        assert result.found and result.cost == 0.0

    def test_out_of_range_endpoint(self, grid_graph):
        assert not pathfinding.astar(grid_graph, 0, 9999).found

    def test_disconnected_graph_reports_no_path(self):
        graph = NavGraph(
            points=np.array([[0, 0, 0], [1, 0, 0], [50, 0, 0]], dtype=np.float32),
            edges=np.array([[0, 1]], dtype=np.int32),
            kinds=np.zeros(3, dtype=np.int8),
        )
        assert not pathfinding.astar(graph, 0, 2).found

    def test_blocked_edges_force_a_detour(self, grid_graph):
        index = grid_graph.meta["index"]
        start, end = index[(0, 0)], index[(0, 2)]
        direct = pathfinding.astar(grid_graph, start, end)
        assert direct.cost == pytest.approx(2.0)

        blocked = np.zeros(grid_graph.edge_count, dtype=bool)
        for eid in range(grid_graph.edge_count):
            a, b = grid_graph.edges[eid]
            pair = {int(a), int(b)}
            if pair == {index[(0, 0)], index[(0, 1)]} or pair == {index[(0, 1)], index[(0, 2)]}:
                blocked[eid] = True
        detour = pathfinding.astar(grid_graph, start, end, blocked=blocked)
        assert detour.found
        assert detour.cost > direct.cost

    def test_hazard_weighting_steers_the_route(self, grid_graph):
        index = grid_graph.meta["index"]
        start, end = index[(0, 0)], index[(4, 0)]

        temps = np.full(grid_graph.node_count, 20.0)
        # Make the straight run along y=0 scorching.
        for x in range(5):
            temps[index[(x, 0)]] = 120.0

        cool = pathfinding.astar(grid_graph, start, end)
        assert [int(i) for i in cool.node_ids] == [index[(x, 0)] for x in range(5)]

        weights = pathfinding.hazard_weights(grid_graph, temps, alpha=5.0)
        hot = pathfinding.astar(grid_graph, start, end, weights=weights)
        assert hot.found
        # The route should now leave the hot row rather than run straight down it.
        assert [int(i) for i in hot.node_ids] != [int(i) for i in cool.node_ids]

    def test_hazard_weights_are_identity_without_temperatures(self, grid_graph):
        weights = pathfinding.hazard_weights(grid_graph, None, alpha=5.0)
        assert np.allclose(weights, grid_graph.edge_lengths)


class TestMasksAndComponents:
    def test_lethality_threshold_blocks_hot_edges(self, grid_graph):
        temps = np.full(grid_graph.node_count, 20.0)
        temps[: grid_graph.node_count // 2] = 200.0
        mask = pathfinding.blocked_mask(grid_graph, False, temps, lethality_threshold=100.0)
        assert mask is not None and mask.any()

    def test_lethality_closes_a_link_by_its_hotter_end(self, grid_graph):
        # 150 beside 20 has a mean of 85: under the limit, though the place is over it.
        temps = np.full(grid_graph.node_count, 20.0)
        temps[0] = 150.0
        mask = pathfinding.blocked_mask(grid_graph, False, temps, lethality_threshold=100.0)
        assert mask is not None
        assert mask.tolist() == (grid_graph.edges == 0).any(axis=1).tolist()
        # A link with one end not known is closed by the other, as in the browser.
        temps[1] = np.nan
        assert pathfinding.blocked_mask(grid_graph, False, temps, lethality_threshold=100.0).sum() == mask.sum()

    def test_largest_component_ignores_orphans(self):
        graph = NavGraph(
            points=np.array(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [90, 0, 0]], dtype=np.float32
            ),
            edges=np.array([[0, 1], [1, 2]], dtype=np.int32),
            kinds=np.zeros(4, dtype=np.int8),
        )
        component = pathfinding.largest_component(graph)
        assert component.tolist() == [True, True, True, False]

    def test_components_are_counted_and_cached(self):
        graph = NavGraph(
            points=np.array(
                [[0, 0, 0], [1, 0, 0], [5, 0, 0], [6, 0, 0], [9, 9, 9]], dtype=np.float32
            ),
            edges=np.array([[0, 1], [2, 3]], dtype=np.int32),
            kinds=np.zeros(5, dtype=np.int8),
        )
        count, labels, largest = graph.components()
        assert count == 3
        assert labels[0] == labels[1] != labels[2] == labels[3] != labels[4]
        # Equal sizes: the component holding the lowest node index wins, as the
        # per-request BFS this replaced did.
        assert largest.tolist() == [True, True, False, False, False]
        assert graph.components() is graph.components()

    def test_endpoint_snapping_skips_orphan_nodes(self):
        """A pick near a floating sample must not strand the search."""
        graph = NavGraph(
            points=np.array(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2.05, 0, 0]], dtype=np.float32
            ),
            edges=np.array([[0, 1], [1, 2]], dtype=np.int32),
            kinds=np.zeros(4, dtype=np.int8),
        )
        component = pathfinding.largest_component(graph)
        # Node 3 is nearest but disconnected; resolution must return node 2.
        assert graph.nearest([2.04, 0, 0]) == 3
        assert pathfinding.resolve_endpoint(graph, [2.04, 0, 0], restrict=component) == 2

    def test_resolve_endpoint_accepts_legacy_ids(self, grid_graph):
        assert pathfinding.resolve_endpoint(grid_graph, None, "ifc_7") == 7
        assert pathfinding.resolve_endpoint(grid_graph, None, "ifc_99999") is None


class TestCsr:
    def test_csr_is_symmetric(self, grid_graph):
        indptr, neighbours, edge_ids = grid_graph.csr()
        assert len(neighbours) == 2 * grid_graph.edge_count
        assert indptr[-1] == len(neighbours)
        for node in range(grid_graph.node_count):
            for k in range(indptr[node], indptr[node + 1]):
                nbr = int(neighbours[k])
                back = neighbours[indptr[nbr] : indptr[nbr + 1]]
                assert node in back.tolist()

    def test_isolated_nodes_have_empty_rows(self):
        graph = NavGraph(
            points=np.array([[0, 0, 0], [1, 0, 0], [9, 9, 9]], dtype=np.float32),
            edges=np.array([[0, 1]], dtype=np.int32),
            kinds=np.zeros(3, dtype=np.int8),
        )
        indptr, _, _ = graph.csr()
        assert indptr[3] - indptr[2] == 0


class TestFire:
    def test_radial_bands_start_at_the_seed(self, grid_graph):
        timeline = fire_model.radial_timeline(grid_graph, 0, max_steps=50)
        assert timeline and timeline[0] == [0]

    def test_flood_reaches_the_whole_component(self, grid_graph):
        timeline = fire_model.flood_timeline(grid_graph, 0, max_steps=100)
        assert sum(len(step) for step in timeline) == grid_graph.node_count

    def test_flood_respects_blocked_edges(self, grid_graph):
        blocked = np.ones(grid_graph.edge_count, dtype=bool)
        timeline = fire_model.flood_timeline(grid_graph, 0, 50, blocked)
        assert timeline == [[0]]

    def test_temperature_diffuses_and_stays_bounded(self, grid_graph):
        options = fire_model.FireOptions(model="temperature", max_steps=25)
        steps = list(fire_model.temperature_steps(grid_graph, 0, options))
        assert len(steps) == 25
        first, last = steps[0], steps[-1]
        assert first[0] == pytest.approx(120.0)
        # The seed stays pinned, the rest warms up, nothing exceeds the source.
        assert last.max() <= 120.0 + 1e-6
        assert last.min() >= 20.0 - 1e-6
        assert last.mean() > first.mean()

    def test_temperature_payload_is_sparse(self, grid_graph):
        options = fire_model.FireOptions(model="temperature", max_steps=2)
        first = next(iter(fire_model.temperature_steps(grid_graph, 0, options)))
        payload = fire_model.temperature_payload(first)
        # Only the ignition node is above ambient on step 0.
        assert list(payload) == ["0"]

    def test_temperature_never_overshoots_a_dead_end(self):
        """W1: a degree-1 node must never pass its hotter neighbour. Classic's
        1.2 / degree did (0 - 1 - 2 - 3, seeded at 3, node 0 is the dead end)."""
        graph = NavGraph(
            points=np.array([[i, 0, 0] for i in range(4)], dtype=np.float32),
            edges=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
            kinds=np.zeros(4, dtype=np.int8),
        )
        previous = None
        for temps in fire_model.temperature_steps(graph, 3, fire_model.FireOptions(max_steps=40)):
            if previous is not None:
                assert temps[0] <= max(previous[0], previous[1]) + 1e-9
            previous = temps

    def test_temperature_matches_classic_with_isolated_nodes(self):
        """Regression: ``reduceat`` summed one neighbour for any node followed by
        an isolated one. Compare against Classic's per-node loop, verbatim
        apart from the clip Next has always applied and the W1 cap
        (``min(1, 1.2 / degree)``), which only changes degree-1 nodes."""
        rng = np.random.default_rng(5)
        n = 40
        points = rng.random((n, 3)).astype(np.float32)
        isolated = {3, 4, 11, 25, 39}
        pairs = set()
        while len(pairs) < 70:
            a, b = (int(v) for v in rng.integers(0, n, 2))
            if a != b and a not in isolated and b not in isolated:
                pairs.add((min(a, b), max(a, b)))
        graph = NavGraph(
            points=points,
            edges=np.array(sorted(pairs), dtype=np.int32),
            kinds=np.zeros(n, dtype=np.int8),
        )
        adjacency = {i: [] for i in range(n)}
        for a, b in pairs:
            adjacency[a].append(b)
            adjacency[b].append(a)

        start = 0
        temps = {i: 20.0 for i in range(n)}
        temps[start] = 120.0
        expected = []
        for _ in range(12):
            expected.append([temps[i] for i in range(n)])
            new = dict(temps)
            for node in range(n):
                nbrs = adjacency[node]
                if node == start or not nbrs:
                    continue
                diff = sum(temps[j] for j in nbrs) / len(nbrs) - temps[node]
                if diff > 0:
                    new[node] = min(120.0, temps[node] + diff * min(1.0, 1.2 / len(nbrs)))
            temps = new

        options = fire_model.FireOptions(model="temperature", max_steps=12)
        got = list(fire_model.temperature_steps(graph, start, options))
        np.testing.assert_allclose(np.array(got), np.array(expected), atol=1e-9)

    def test_ignition_times_are_first_touch(self):
        assert fire_model.ignition_times([[0], [1, 2], [2, 3]]) == {0: 0, 1: 1, 2: 1, 3: 2}


class TestRL:
    def test_reaches_the_exit_on_an_open_grid(self, grid_graph):
        index = grid_graph.meta["index"]
        result = q_learning_path(
            grid_graph, index[(0, 0)], index[(2, 2)], episodes=600, max_steps=60, seed=7
        )
        assert result.path[0] == index[(0, 0)]
        # Classic's rollout could emit a repeated node.
        assert len(set(result.path)) == len(result.path)
        assert result.reached_exit

    def test_learns_a_long_route_in_few_episodes(self, grid_graph):
        """Corner to corner is 22 hops. With gamma 0.9 and no shaping the exit
        reward is ~0.1 by then and the old agent rarely found it."""
        index = grid_graph.meta["index"]
        result = q_learning_path(
            grid_graph, index[(0, 0)], index[(11, 11)], episodes=150, max_steps=120, seed=1
        )
        assert result.reached_exit and not result.burned
        assert result.optimal_length == pytest.approx(22.0)
        assert result.length == pytest.approx(22.0)
        # The return is the environment's, not a sum of Q-values: +10 at the
        # exit, minus 0.1 per unit edge for the 21 steps before it.
        assert result.reward == pytest.approx(10.0 - 21 * 0.1)
        assert result.success_rate > 0.5
        assert 0 < len(result.curve) <= 50

    def test_never_crosses_a_blocked_edge(self, grid_graph):
        """A wall down x = 5.5 with one gap at y = 11. Classic's agent ignored
        blocking entirely, so its path went straight through."""
        index = grid_graph.meta["index"]
        blocked = np.zeros(grid_graph.edge_count, dtype=bool)
        for k, (a, b) in enumerate(grid_graph.edges.tolist()):
            pa, pb = grid_graph.points[a], grid_graph.points[b]
            crosses = {pa[0], pb[0]} == {5.0, 6.0} and pa[1] == pb[1]
            if crosses and pa[1] != 11.0:
                blocked[k] = True
        result = q_learning_path(
            grid_graph, index[(0, 0)], index[(11, 0)],
            episodes=300, max_steps=120, seed=3, blocked=blocked,
        )
        assert result.reached_exit
        lookup = {tuple(sorted(e)): k for k, e in enumerate(grid_graph.edges.tolist())}
        used = [lookup[tuple(sorted(p))] for p in zip(result.path, result.path[1:])]
        assert not blocked[used].any()
        assert result.optimal_length == pytest.approx(11 + 22)

    def test_routes_around_a_fire_that_does_not_start_on_the_agent(self, grid_graph):
        index = grid_graph.meta["index"]
        # Fire seeded mid-grid, spreading one hop per step.
        timeline = fire_model.flood_timeline(grid_graph, index[(6, 6)], 120)
        ignite = fire_model.ignition_times(timeline)
        result = q_learning_path(
            grid_graph, index[(0, 0)], index[(11, 0)],
            ignite_time=ignite, episodes=300, max_steps=120, seed=4,
        )
        assert result.reached_exit and not result.burned

    def test_reports_a_burned_rollout(self, grid_graph):
        index = grid_graph.meta["index"]
        # Every node except the start is alight from step 0.
        ignite = {i: 0 for i in range(grid_graph.node_count) if i != index[(0, 0)]}
        result = q_learning_path(
            grid_graph, index[(0, 0)], index[(3, 3)],
            ignite_time=ignite, episodes=20, max_steps=30, seed=2,
        )
        assert result.burned and not result.reached_exit
        assert result.reward == pytest.approx(-10.0)
        # Nothing to learn: the diagnostic says so instead of "train longer".
        assert result.escape_steps is None and "No route escapes" in result.note

    def test_escape_feasibility_is_exact_on_a_race(self, grid_graph):
        """Fire at (6, 6), exit (11, 0): the straight run along y = 0 stays one
        step ahead of the front, so the fewest-move escape is 11 moves."""
        from app.graphs.rl import earliest_escape

        index = grid_graph.meta["index"]
        ignite = fire_model.ignition_times(
            fire_model.flood_timeline(grid_graph, index[(6, 6)], 120)
        )
        start, exit_node = index[(0, 0)], index[(11, 0)]
        assert earliest_escape(grid_graph, start, exit_node, ignite, 120) == 11
        # Exit at (11, 6) is five hops from the fire and eleven-plus from the start.
        assert earliest_escape(grid_graph, start, index[(11, 6)], ignite, 120) is None

    def test_unreachable_exit_is_reported(self, grid_graph):
        index = grid_graph.meta["index"]
        blocked = np.ones(grid_graph.edge_count, dtype=bool)
        result = q_learning_path(
            grid_graph, index[(0, 0)], index[(3, 3)], episodes=5, blocked=blocked
        )
        assert not result.reached_exit and result.note

    def test_is_reproducible_under_a_seed(self, grid_graph):
        index = grid_graph.meta["index"]
        kwargs = dict(episodes=120, max_steps=40, seed=42)
        a = q_learning_path(grid_graph, index[(0, 0)], index[(3, 3)], **kwargs)
        b = q_learning_path(grid_graph, index[(0, 0)], index[(3, 3)], **kwargs)
        assert a.path == b.path

    def test_degenerate_endpoints(self, grid_graph):
        assert q_learning_path(grid_graph, 3, 3, episodes=5).path == [3]
        assert q_learning_path(grid_graph, 0, 99999, episodes=5).path == []


class TestGraphStore:
    def test_round_trip(self, grid_graph):
        store = GraphStore(capacity=4, ttl=1000)
        gid = store.put(grid_graph)
        assert store.get(gid) is grid_graph
        # An id is the only key: there is no default graph.
        assert store.get(None) is None and store.get("") is None

    def test_lru_eviction(self, grid_graph):
        store = GraphStore(capacity=2, ttl=1000)
        ids = [store.put(grid_graph) for _ in range(3)]
        assert store.get(ids[0]) is None
        assert store.get(ids[2]) is not None

    def test_drop(self, grid_graph):
        store = GraphStore(capacity=4, ttl=1000)
        gid = store.put(grid_graph)
        assert store.drop(gid) is True
        assert store.get(gid) is None

    def test_isolation_between_graphs(self, grid_graph):
        """Two builds must not clobber each other, which Classic allowed."""
        store = GraphStore(capacity=4, ttl=1000)
        other = NavGraph(
            points=np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
            edges=np.array([[0, 1]], dtype=np.int32),
            kinds=np.zeros(2, dtype=np.int8),
        )
        a = store.put(grid_graph)
        b = store.put(other)
        assert store.get(a).node_count == grid_graph.node_count
        assert store.get(b).node_count == 2


@pytest.mark.skipif(not topologic_available(), reason="topologicpy backend unavailable")
class TestTopologicParity:
    def test_engines_agree_on_cost(self, grid_graph):
        index = grid_graph.meta["index"]
        start, end = index[(0, 0)], index[(5, 5)]
        fast = pathfinding.shortest_path(grid_graph, start, end, engine="fast")
        topo = pathfinding.shortest_path(
            grid_graph, start, end, engine="topologicpy", allow_fallback=False
        )
        assert fast.found and topo.found
        assert topo.cost == pytest.approx(fast.cost, rel=1e-6)

    def test_topologic_honours_blocked_edges(self, grid_graph):
        index = grid_graph.meta["index"]
        start, end = index[(0, 0)], index[(0, 2)]
        blocked = np.zeros(grid_graph.edge_count, dtype=bool)
        for eid in range(grid_graph.edge_count):
            pair = {int(grid_graph.edges[eid, 0]), int(grid_graph.edges[eid, 1])}
            if pair == {index[(0, 0)], index[(0, 1)]}:
                blocked[eid] = True
        result = pathfinding.shortest_path(
            grid_graph, start, end, engine="topologicpy", blocked=blocked, allow_fallback=False
        )
        assert result.found
        assert index[(0, 1)] not in result.node_ids[:2]

    def test_topologic_applies_hazard_weights(self, grid_graph):
        index = grid_graph.meta["index"]
        start, end = index[(0, 0)], index[(4, 0)]
        temps = np.full(grid_graph.node_count, 20.0)
        for x in range(5):
            temps[index[(x, 0)]] = 120.0
        weights = pathfinding.hazard_weights(grid_graph, temps, alpha=5.0)
        result = pathfinding.shortest_path(
            grid_graph, start, end, engine="topologicpy", weights=weights, allow_fallback=False
        )
        assert result.found
        straight = [index[(x, 0)] for x in range(5)]
        assert result.node_ids != straight

    def test_falls_back_to_fast_when_asked(self, grid_graph):
        result = pathfinding.shortest_path(grid_graph, 0, 0, engine="topologicpy")
        assert result.found


@pytest.mark.skipif(not topologic_available(), reason="topologicpy backend unavailable")
class TestTopologicUsesRealLengths:
    """Guard against the engine silently counting hops instead of distance.

    `TGraph.ByEdgeIndexPairs` builds a topological graph whose edgeDictionaries
    ShortestPath ignores, so `edgeKey="Length"` degenerates into hop counting.
    On a unit-spaced grid that is invisible, because hop count and distance are
    equal - which is exactly how it nearly shipped. These fixtures make the two
    disagree.
    """

    @staticmethod
    def _graph():
        # Two routes from 0 to 3:
        #   via 1: two long legs   (hops 2, distance 2 * sqrt(125) = 22.36)
        #   via 2: two short legs  (hops 2, distance 10)
        # Equal hop counts, very different distances.
        points = np.array(
            [[0, 0, 0], [5, 0, 10], [5, 0, 0], [10, 0, 0]], dtype=np.float32
        )
        edges = np.array([[0, 1], [1, 3], [0, 2], [2, 3]], dtype=np.int32)
        return NavGraph(
            points=points, edges=edges, kinds=np.zeros(4, dtype=np.int8), up_axis="y"
        )

    def test_cost_is_distance_not_hop_count(self):
        graph = self._graph()
        result = pathfinding.shortest_path(
            graph, 0, 3, engine="topologicpy", allow_fallback=False
        )
        assert result.found
        assert result.cost == pytest.approx(10.0, rel=1e-6), (
            "cost 2.0 would mean ShortestPath counted hops instead of length"
        )
        assert result.node_ids == [0, 2, 3], "should take the geometrically shorter route"

    def test_matches_the_fast_engine_on_uneven_geometry(self):
        graph = self._graph()
        fast = pathfinding.shortest_path(graph, 0, 3, engine="fast")
        topo = pathfinding.shortest_path(
            graph, 0, 3, engine="topologicpy", allow_fallback=False
        )
        assert fast.found and topo.found
        assert topo.node_ids == fast.node_ids
        assert topo.cost == pytest.approx(fast.cost, rel=1e-6)

    def test_blocking_forces_the_long_route(self):
        graph = self._graph()
        blocked = np.zeros(graph.edge_count, dtype=bool)
        blocked[2] = True  # edge 0->2, the short way in
        result = pathfinding.shortest_path(
            graph, 0, 3, engine="topologicpy", blocked=blocked, allow_fallback=False
        )
        assert result.found
        assert result.node_ids == [0, 1, 3]
        assert result.cost == pytest.approx(2 * math.sqrt(125), rel=1e-6)


class TestPartsOfTheBuilding:
    """The browser's rule for a pick (src/core/route.js, snap), on the server."""

    @staticmethod
    def _grids(sizes, gap=1.0, joined_blocked=False):
        """Square grids of places 0.5 m apart in a row, optionally joined by links a wall blocks."""
        pts, edges, blocked, starts, ox = [], [], [], [], 0.0
        for size in sizes:
            base = len(pts)
            starts.append(base)
            for j in range(size):
                for i in range(size):
                    pts.append([ox + i * 0.5, j * 0.5, 0.0])
                    n = base + j * size + i
                    if i:
                        edges.append([n - 1, n])
                        blocked.append(False)
                    if j:
                        edges.append([n - size, n])
                        blocked.append(False)
            ox += (size - 1) * 0.5 + gap
        if joined_blocked:
            for a, b in zip(starts, starts[1:]):
                edges.append([a, b])
                blocked.append(True)
        return NavGraph(
            points=np.array(pts, dtype=np.float32),
            edges=np.array(edges, dtype=np.int32),
            kinds=np.zeros(len(pts), dtype=np.int8),
            blocked=np.array(blocked, dtype=bool) if joined_blocked else None,
        ), starts

    def test_a_cut_off_room_of_a_large_model_is_a_real_part(self):
        # 1 % of the graph is 49 places, more than the room's 36.
        graph, starts = self._grids([70, 6])
        mask = pathfinding.routable_mask(graph)
        assert mask[starts[1]], "a pick in the room stays in the room"

    def test_a_small_room_the_graph_keeps_is_a_real_part(self):
        # Nine places: the graph keeps and shows parts of eight or more (src/core/lattice.js, minFragment).
        graph, starts = self._grids([20, 3])
        assert pathfinding.routable_mask(graph)[starts[1]]

    def test_a_point_on_a_node_is_that_node_however_small_its_part(self):
        graph, starts = self._grids([20, 2])
        mask = pathfinding.routable_mask(graph)
        on = graph.points[starts[1]]
        assert pathfinding.resolve_endpoint(graph, on, restrict=mask) == starts[1]
        beside = on + np.array([0.1, 0.1, 0.0])
        assert mask[pathfinding.resolve_endpoint(graph, beside, restrict=mask)], "a free point beside a scrap goes to the floor"

    def test_a_scrap_is_not(self):
        graph, starts = self._grids([20, 2])
        mask = pathfinding.routable_mask(graph)
        assert mask[starts[0]] and not mask[starts[1]]

    def test_links_a_wall_blocks_do_not_join_parts(self):
        graph, starts = self._grids([8, 8, 2], joined_blocked=True)
        assert graph.components()[0] == 3
        assert not pathfinding.same_part(graph, starts[0], starts[1])
        mask = pathfinding.routable_mask(graph)
        assert mask[starts[1]] and not mask[starts[2]], "a sealed shaft is not a place to start from"
