"""Meaningful separate-fit contract checks; tiny synthetic updates only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import separate_fit_data as sd
from native_policy import NativeActionPolicy


class SeparateFitTests(unittest.TestCase):
    def test_future_targets_interpolate_and_hold(self):
        hz = 5; t = np.arange(10) / hz; pos = np.stack([0.1 * t, -0.2 * t, np.zeros_like(t)], 1)
        grip = (np.arange(10) >= 3).astype(np.float32)
        targets, held = sd.future_targets(pos, grip, hz)
        self.assertTrue(np.allclose(targets[0, :, 0], np.minimum(0.1 * sd.OFFSETS, 0.1 * t[-1])))
        self.assertTrue(np.allclose(targets[0, :, 1], np.maximum(-0.2 * sd.OFFSETS, -0.2 * t[-1])))
        self.assertTrue(np.all(targets[..., 3:6] == 0))
        self.assertEqual(int(held[0].sum()), 16 - 9)                 # 9 future steps exist, the rest are held
        self.assertTrue(np.all(held[-1]) and np.all(targets[-1, :, :3] == 0))
        self.assertEqual(targets[0, 0, 6], 0.); self.assertEqual(targets[0, 2, 6], 1.)   # +0.6 s = step 3 -> closed
        # non-integer clock (Fractal 3 Hz): +0.2 s lies between step 0 and 1
        t3 = np.arange(4) / 3; p3 = np.stack([t3, t3 * 0, t3 * 0], 1)
        self.assertAlmostEqual(float(sd.future_targets(p3, None, 3)[0][0, 0, 0]), 0.2, places=6)

    def test_gripper_polarity(self):
        raw = np.array([0., 1.])
        self.assertTrue(np.array_equal(sd.close_positive('bridge', raw), [1., 0.]))      # Bridge state 1 = open
        for name in ('fractal', 'bc_z', 'fanuc'):
            self.assertTrue(np.array_equal(sd.close_positive(name, raw), [0., 1.]))
        self.assertIsNone(sd.close_positive('language_table', None))

    def test_train_only_normalization_constant_dims(self):
        t = np.zeros((5, 16, 7), np.float32); t[..., 0] = np.linspace(-.3, .5, 5)[:, None]; t[..., 6] = 1
        t[0, :, 6] = 0
        n = sd.fit_normalizer(t)
        self.assertTrue(np.allclose(sd.decode_targets(sd.normalize_targets(t, n), n), t, atol=1e-6))
        self.assertEqual(n['scale'][1:6], [0.] * 5)
        far = sd.decode_targets(np.full((2, 16, 7), 9., np.float32), n)
        self.assertTrue(np.allclose(far[..., 0], .5) and np.all(far[..., 1:6] == 0))
        self.assertLessEqual(np.abs(sd.normalize_targets(t, n)).max(), 1 + 1e-6)

    def test_endpoint_metrics(self):
        rng = np.random.default_rng(0); y = rng.normal(0, .1, (20, 16, 7)).astype(np.float32)
        perfect = sd.endpoint_metrics(y[None], y, np.zeros((16, 7)))
        self.assertAlmostEqual(perfect['endpoint_error_m'], 0., places=6); self.assertAlmostEqual(perfect['direction_cosine'], 1., places=5)
        zero = sd.endpoint_metrics(np.zeros((1, 20, 16, 7)), y, np.zeros((16, 7)))
        self.assertAlmostEqual(zero['ratio_to_no_motion'], 1., places=6)
        flipped = sd.endpoint_metrics(-y[None], y, np.zeros((16, 7)))
        self.assertAlmostEqual(flipped['direction_cosine'], -1., places=5)

    def test_opengl_flip_once(self):
        image = np.zeros((128, 128, 3), np.uint8); image[0, :, 0] = 255; image[-1, :, 2] = 255
        pixels = sd.prepare_pixels(image)[0]; mean = torch.tensor([.48145466, .4578275, .40821073]); std = torch.tensor([.26862954, .26130258, .27577711])
        self.assertTrue(torch.allclose(pixels[:, 0, 0], (torch.tensor([0., 0., 1.]) - mean) / std))
        self.assertTrue(torch.allclose(pixels[:, -1, 0], (torch.tensor([1., 0., 0.]) - mean) / std))

    def test_zero_state_projection_stays_zero_and_adam_roundtrip(self):
        torch.set_num_threads(2)
        cfg = {'context_dim': 32, 'text_dim': 24, 'adapter_layers': 1, 'attention_dim': 16, 'heads': 4,
               'dropout': 0., 'down_dims': [8, 16], 'step_embed_dim': 16}
        model = NativeActionPolicy(cfg); optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        visual = torch.randn(2, 5, 32); language = torch.randn(2, 4, 24); attention = torch.ones(2, 4, dtype=torch.long)
        state = torch.zeros(2, 9); target = torch.rand(2, 16, 7) * 2 - 1; mask = torch.ones(2, 16, 1)
        for _ in range(3):
            model.train(); loss = model.loss(target, mask, model.context(visual, language, attention, state))
            self.assertTrue(torch.isfinite(loss)); optimizer.zero_grad(); loss.backward(); optimizer.step()
        self.assertEqual(int(torch.count_nonzero(model.state_projection.weight)), 0)
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            path = Path(folder) / 'roundtrip.pt'; torch.save({'state': model.state_dict(), 'optimizer': optimizer.state_dict()}, path)
            payload = torch.load(path, weights_only=False); other = NativeActionPolicy(cfg); other.load_state_dict(payload['state'], strict=True)
            self.assertTrue(all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items()))
            self.assertTrue(all(int(v['step']) == 3 for v in payload['optimizer']['state'].values()))
        model.eval()
        with torch.no_grad(): sample = model.sample(model.context(visual, language, attention, state))
        self.assertEqual(tuple(sample.shape), (2, 16, 7)); self.assertTrue(torch.all(sample.abs() <= 1))

    def test_bound_partitions(self):
        protocol = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
        found = 0
        for name in protocol['datasets']:
            data = HERE / 'data' / name
            if not (data / 'inputs.npz').exists():
                continue
            found += 1
            receipt = json.loads((data / 'inputs_receipt.json').read_text(encoding='utf-8'))
            normalizer = json.loads((data / 'normalizer.json').read_text(encoding='utf-8'))
            with np.load(data / 'inputs.npz', allow_pickle=False) as z, np.load(data / 'plan.npz', allow_pickle=False) as plan:
                split = z['split']
                self.assertEqual(plan['batches'].shape, (protocol['training_updates'], 16))
                self.assertTrue(np.all(split[plan['batches']] == 0))
                self.assertFalse(set(z['episode_id'][split == 0]) & set(z['episode_id'][split == 1]))
                self.assertEqual(int((split == 0).sum()), receipt['train_frames'])
                self.assertGreaterEqual(int((split == 1).sum()), 3000)
                train = np.flatnonzero(split == 0)
                self.assertLessEqual(np.abs(z['targets'][train]).max(), 1 + 1e-5)    # held-out may slightly exceed; not trained on
                self.assertTrue(np.isfinite(z['targets']).all())
                self.assertTrue(np.allclose(sd.decode_targets(z['targets'][train[:64]], normalizer), z['raw_targets'][train[:64]], atol=1e-5))
                self.assertEqual(normalizer['scale'][3:6], [0., 0., 0.])
                self.assertEqual(z['images'].dtype, np.uint8); self.assertEqual(z['images'].shape[1:], (128, 128, 3))
                self.assertEqual(z['input_ids'].shape[0], receipt['unique_texts'])
                if name == 'language_table':
                    self.assertEqual(normalizer['scale'][2], 0.); self.assertEqual(normalizer['scale'][6], 0.)
                else:
                    self.assertGreater(normalizer['scale'][6], 0.)
        self.assertEqual(found, len(protocol['datasets']), 'every dataset must be prepared')

    def test_complete_text_namespace_restore(self):
        from frozen_encoders import restore_text
        flat = torch.nn.Linear(3, 2)
        weights = {'text_model.' + k: v.detach().clone() for k, v in flat.state_dict().items()}
        other = torch.nn.Linear(3, 2); restore_text(other, weights)
        self.assertTrue(all(torch.equal(v, flat.state_dict()[k]) for k, v in other.state_dict().items()))
        bad = weights.copy(); bad.pop('text_model.bias')
        with self.assertRaisesRegex(ValueError, 'complete parameter'): restore_text(other, bad)


if __name__ == '__main__': unittest.main()
