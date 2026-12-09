"""Independent checks of schedule balance, physical paths, and policy labels."""
import importlib.util
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter

spec = importlib.util.spec_from_file_location(
    'interleaved', Path(__file__).resolve().parents[1] / 'generating_levels_interleaved.py')
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


def physically_valid(route, levels, parent=None):
    previous = parent
    for x, holes in zip(route, levels):
        if previous is not None:
            # A route is blocked if another hole lies strictly between endpoints.
            if any(min(previous, x) < h < max(previous, x) for h in holes):
                return False
        previous = x
    return True


class InterleavedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = task.generate(300)

    def test_exact_packet_balance(self):
        for start in range(0, 300, 12):
            actual = Counter((b['design']['structure'], b['design']['condition'])
                             for b in self.blocks[start:start + 12])
            self.assertEqual(Counter({shape: sum(n for (s, _), n in actual.items() if s == shape) for shape in ('1-1-1', '1-2-1', '1-2-2-1')}), Counter({'1-1-1': 4, '1-2-1': 4, '1-2-2-1': 4}))
        self.assertEqual(len({str(b['levels']) for b in self.blocks}), 300)

    def test_physical_routes_and_policies(self):
        for block in self.blocks:
            levels, meta = block['levels'], block['design']
            routes = [(levels[0][0],)]
            # A legal directional move reaches only the nearest gap in that
            # direction. Enumerate from that rule, not a Cartesian assumption.
            for holes in levels[1:]:
                extended = []
                for route in routes:
                    x = route[-1]
                    left, right = [h for h in holes if h < x], [h for h in holes if h > x]
                    targets = ([max(left)] if left else []) + ([min(right)] if right else [])
                    if x in holes:
                        targets.append(x)
                    extended.extend(route + (h,) for h in targets)
                routes = extended
            self.assertEqual(set(routes), {r for r in product(*levels) if physically_valid(r, levels)})
            self.assertEqual({tuple(p['holes']) for p in meta['paths']}, set(routes))
            costs = {p: sum(abs(b - a) for a, b in zip(p, p[1:])) for p in routes}
            self.assertEqual(len(routes), meta['n_paths'])
            self.assertEqual(min(costs.values()), meta['optimal_cost'])
            optimum = min(costs, key=costs.get)
            labels = []
            for k in range(1, len(levels) - 1):
                if len(levels[k]) == 2:
                    available = {p[k] for p in routes if p[:k] == optimum[:k]}
                    immediate = {h: abs(h-optimum[k-1]) for h in available}
                    future = {h: min(c for p,c in costs.items() if p[:k] == optimum[:k] and p[k] == h) for h in available}
                    nearest = {h for h,c in immediate.items() if c == min(immediate.values())}
                    planned = {h for h,c in future.items() if c == min(future.values())}
                    labels.append('agree' if nearest == planned else 'conflict')
            self.assertEqual('_'.join(labels) if labels else 'forced', meta['condition'])
            self.assertEqual([p['cost'] for p in meta['paths']],
                             [costs[tuple(p['holes'])] for p in meta['paths']])

    def test_horizon_predictions(self):
        directions = Counter()
        for block in self.blocks:
            lv, meta = block['levels'], block['design']
            for state in meta['horizon_states']:
                k, parent = state['level_index'], state['parent']
                for h in (1, 2, 3):
                    costs = {}
                    for route in product(*lv[k:k+h]):
                        if not physically_valid(route, lv[k:k+h], parent):
                            continue
                        cost = abs(route[0] - parent) + sum(abs(b-a) for a,b in zip(route, route[1:]))
                        costs[route[0]] = min(costs.get(route[0], float('inf')), cost)
                    policy = state['horizons'][str(h)]
                    self.assertEqual(set(policy['preferred_holes']), {a for a,c in costs.items() if c == min(costs.values())})
                    self.assertEqual(policy['action_excess_cost'], {str(a): c-min(costs.values()) for a,c in costs.items()})
            predictions = meta['horizon_predictions']
            for annotation in meta['route_horizon_annotations']:
                compatible = []
                for h in (1, 2, 3):
                    if all(h in choice['compatible_horizons'] for choice in annotation['choices']):
                        compatible.append(h)
                self.assertEqual(annotation['compatible_horizons'], compatible)
                self.assertEqual(compatible, [h for h in (1,2,3) if annotation['holes'] in predictions[str(h)]])
            valid = {tuple(p['holes']) for p in meta['paths']}
            for routes in predictions.values():
                self.assertTrue(set(map(tuple, routes)) <= valid)

    def test_alignment_and_spawn_balance(self):
        for n in (12, 600):
            blocks = task.generate(n)
            for start in range(0, n, 12):
                groups = {}
                for block in blocks[start:start+12]:
                    lv, m = block['levels'], block['design']
                    for holes in lv:
                        self.assertTrue(all(b-a >= 2 for a,b in zip(sorted(holes), sorted(holes)[1:])))
                    self.assertFalse(any(set(a) & set(b) for a,b in zip(lv,lv[1:])))
                    self.assertNotIn(m['spawn_segment'], sum(lv, []))
                    self.assertEqual(m['spawn_offset_segments'], m['spawn_segment'] - lv[0][0])
                    self.assertTrue(0 <= m['spawn_segment'] < 12)
                    self.assertEqual(m['intended_entry_direction'], 'left' if m['spawn_segment'] > lv[0][0] else 'right')
                    group = (m['structure'], m['condition'])
                    if m['structure'] == '1-2-2-1':
                        self.assertIn(m['n_paths'], (3, 4))
                        group = (m['structure'], m['n_paths'])
                    groups.setdefault(group, []).append(1 if m['spawn_offset_segments'] > 0 else -1)
                for sides in groups.values():
                    self.assertEqual(sum(sides), 0)

    def test_randomized_layouts_and_blocked_routes(self):
        blocks = task.generate(600)
        mazes = [b for b in blocks if b['design']['structure'] == '1-2-2-1']
        counts = Counter(b['design']['n_paths'] for b in mazes)
        self.assertEqual(counts, {3: 100, 4: 100})
        self.assertTrue(any(min(b['levels'][1]) < min(b['levels'][2]) < max(b['levels'][1]) for b in mazes))
        # Hole 9 is blocked by hole 6 when moving right from 1.
        lv = [[1], [3,5], [6,9], [2]]
        m = task.describe(lv)
        self.assertEqual(m['n_paths'], 1)
        self.assertEqual(m['paths'][0]['holes'], [1,3,6,2])
        for predictions in task.horizon_features(lv)['horizon_predictions'].values():
            self.assertEqual(predictions, [[1,3,6,2]])

    def test_practices_and_visibility(self):
        blocks = task.experiment_blocks(task.generate(12))
        self.assertEqual(len(blocks), 18)
        self.assertTrue(all(b['phase'] == 'practice' for b in blocks[:6]))
        self.assertTrue(all(b['phase'] == 'test' for b in blocks[6:]))
        self.assertEqual([b['design']['n_paths'] for b in blocks[4:6]], [3,4])
        for height in (300,600,1080):
            spacing = height / 8
            for b in blocks:
                self.assertLess((2 + len(b['levels']) - 1)*spacing, height)
        for i in range(0,12,12):
            self.assertEqual(Counter(b['design']['n_paths'] for b in blocks[6+i:6+i+12] if b['design']['structure']=='1-2-2-1'), {3:2,4:2})

    def test_reproducibility_and_invalid_counts(self):
        self.assertEqual(self.blocks, task.generate(300))
        self.assertNotEqual(self.blocks, task.generate(300, seed=42))
        for n in (0, -12, 500):
            with self.assertRaises(ValueError):
                task.generate(n)

    def test_emu_sets(self):
        config_dir = task.ROOT / 'app/configs'
        paths = [config_dir / f'{name}.json' for name in task.EMU_SET_NAMES.values()]
        all_layouts = set()
        for path in paths:
            with self.subTest(config=path.name):
                blocks = json.loads(path.read_text())
                self.assertEqual([b['phase'] for b in blocks], ['practice'] * 6 + ['test'] * 600)
                tests = blocks[6:]
                self.assertEqual([b['design']['trial_id'] for b in tests], list(range(600)))
                for packet in range(50):
                    quota = Counter()
                    directions = Counter()
                    for block in tests[packet * 12:(packet + 1) * 12]:
                        design = block['design']
                        levels = block['levels']
                        layout = tuple(tuple(sorted(holes)) for holes in levels)
                        self.assertNotIn(layout, all_layouts)
                        all_layouts.add(layout)
                        self.assertEqual(design['packet_index'], packet)
                        self.assertEqual(block['params']['startCameraMode'], 0)
                        self.assertNotIn(design['spawn_segment'], sum(levels, []))
                        paths_count = sum(physically_valid(route, levels) for route in product(*levels))
                        self.assertEqual(paths_count, design['n_paths'])
                        shape = tuple(map(len, levels))
                        category = paths_count
                        if shape == (1, 2, 1):
                            entry, goal = levels[0][0], levels[-1][0]
                            left, right = levels[1]
                            self.assertLess(left, entry)
                            self.assertLess(entry, right)
                            greedy_gap = abs(left - entry) - abs(right - entry)
                            planning_gap = greedy_gap + abs(left - goal) - abs(right - goal)
                            self.assertNotEqual(greedy_gap * planning_gap, 0)
                            category = 'agree' if greedy_gap * planning_gap > 0 else 'conflict'
                            self.assertEqual(category, design['condition'])
                        quota[shape, category] += 1
                        directions[shape, category, design['intended_entry_direction']] += 1
                    self.assertEqual(quota, {
                        ((1, 1, 1), 1): 4,
                        ((1, 2, 1), 'agree'): 2, ((1, 2, 1), 'conflict'): 2,
                        ((1, 2, 2, 1), 3): 2, ((1, 2, 2, 1), 4): 2,
                    })
                    for (shape, category), count in quota.items():
                        for direction in ('left', 'right'):
                            self.assertEqual(directions[shape, category, direction], count // 2)
        self.assertEqual(len(all_layouts), 1800)

        with tempfile.TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            original = paths[0].read_bytes()
            (tmp / paths[0].name).write_bytes(original)
            for _ in range(2):
                task.generate_emu_sets(tmp)
                self.assertEqual((tmp / paths[0].name).read_bytes(), original)
                for path in paths[1:]:
                    self.assertEqual((tmp / path.name).read_bytes(), path.read_bytes())


if __name__ == '__main__':
    unittest.main()
