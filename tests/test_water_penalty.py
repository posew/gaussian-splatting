"""CPU regression tests for the water penalty ablation (no rasterizer required)."""
import argparse
import unittest
from types import SimpleNamespace

import torch
from arguments import OptimizationParams
from utils.target_region import TargetRendering


class WaterPenaltyTest(unittest.TestCase):
    def make(self, argv):
        parser = argparse.ArgumentParser()
        op = OptimizationParams(parser)
        opt = op.extract(parser.parse_args(argv))
        return TargetRendering(None, None, False, opt.target_water_weight)

    def forward(self, target, step):
        gt = torch.tensor([.1, .4, .42])[:, None, None].expand(3, 6, 6)
        alpha = torch.tensor(.6, requires_grad=True)
        front = torch.tensor(.1, requires_grad=True)
        def render(*args, **kwargs):
            self.assertTrue(torch.equal(kwargs['override_color'][:, 0], torch.ones(2)))
            aux = torch.stack((alpha, front, front))[:, None, None].expand_as(gt)
            return {'render': aux, 'viewspace_points': None}
        target.bands['view'] = [(2., torch.arange(4))]
        camera = SimpleNamespace(image_name='view', world_view_transform=torch.eye(4))
        model = SimpleNamespace(get_xyz=torch.tensor([[0.,0.,1.],[0.,0.,3.]]))
        composed, loss, _ = target.composite(
            camera, model, None, render, torch.zeros_like(gt), gt, step)
        torch.testing.assert_close(composed, (1-alpha)*gt, atol=1e-5, rtol=0)
        return composed, loss, alpha, front

    def test_switch_keeps_plate_and_front_term(self):
        d = self.make([])
        d0 = self.make(['--target_water_weight', '0'])
        self.assertEqual(d.water_weight, .035)
        self.assertEqual(d0.water_weight, 0.)
        for step, coef in [(1500, 0.), (2500, .0125), (3500, .025)]:
            rgb, loss, _, _ = self.forward(d, step)
            other, loss0, alpha, front = self.forward(d0, step)
            torch.testing.assert_close(rgb, other)
            self.assertAlmostEqual(loss0.item(), .1*coef, places=6)
            self.assertAlmostEqual((loss-loss0).item(), .035*.6, places=6)
            loss0.backward(retain_graph=True)
            self.assertAlmostEqual(alpha.grad.item(), 0.)
            self.assertAlmostEqual(front.grad.item() if front.grad is not None else 0., coef)
            other.sum().backward()
            self.assertLess(alpha.grad.item(), 0.)
        self.assertEqual(d.samples_seen, 2)
        self.assertEqual(d0.samples_seen, 2)

    def test_invalid_weight(self):
        for bad in ('-0.1', 'nan', 'inf'):
            with self.assertRaises(ValueError):
                self.make(['--target_water_weight', bad])


if __name__ == '__main__':
    unittest.main()
