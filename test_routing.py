import unittest
import numpy as np
import routing as r


class RoutingTests(unittest.TestCase):
    def test_two_hops(self):
        net = (np.array([[1],[2]]), np.ones(2,int), np.array([[.001],[.002]]),
               [np.array([0]),np.array([1])], np.array([.0001,.0001]))
        np.testing.assert_allclose(r.cost(net, np.zeros((1,2),int)),
                                   [[.0011,.0041+r.RX*r.BITS]])

    def test_routes(self):
        parents, count, _, layers, _ = r.network(1000, 0)
        seen = {1000}
        for layer in reversed(layers):
            for i in layer:
                self.assertGreater(count[i],0)
                self.assertTrue(set(parents[i,:count[i]]) <= seen)
            seen.update(layer)
        self.assertEqual(len(seen),1001)

    def test_disconnected(self):
        with self.assertRaises(ValueError):
            r.network(1,0)
