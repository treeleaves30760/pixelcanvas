"""Independent scorer sanity tests, including shifted pixel geometry and empty truth."""
import unittest
from types import SimpleNamespace as S
import numpy as np
from fixtures import PAD, make
from metrics import score, centres


def labelled(target=()):
    m=np.zeros((32+2*PAD,40+2*PAD),bool)
    for x,y in target:m[y+PAD,x+PAD]=True
    return S(centres=m,footprint=m.copy(),dot_centres=[],gaps=[])

class Sanity(unittest.TestCase):
    def test_known_half_pixels(self):
        sc=labelled([(j,4) for j in range(3,12)]); points=((103.5,104.5),(111.5,104.5))
        pred=centres(S(paths=[S(hidden=False,points=points)]),(100,100,140,132)); np.testing.assert_array_equal(sc.centres,pred)
        m=score(sc,pred,pred);self.assertEqual((m['p0'],m['r0'],m['iou']),(1.,1.,1.));self.assertEqual(m['target_px'],9)
    def test_offset_diagonal_tolerance_independent_denominators(self):
        sc=labelled([(3,4),(25,25)]); pred=np.zeros_like(sc.centres); pred[PAD+5,PAD+4]=True
        m=score(sc,pred,pred);self.assertEqual(m['r0'],0); self.assertEqual(m['p15'],1); self.assertEqual(m['r15'],.5)
        self.assertEqual((m['tp_gt15'],m['tp_pred15'],m['fn15'],m['fp15']),(1,1,1,0));self.assertEqual(m['iou'],0)
    def test_empty_and_collar_are_not_successes(self):
        sc=labelled(); pred=np.zeros_like(sc.centres); m=score(sc,pred,pred); self.assertIsNone(m['p15']);self.assertIsNone(m['r15']);self.assertIsNone(m['iou'])
        pred[PAD, PAD+1]=1; pred[PAD-1,PAD+2]=1; m=score(sc,pred,pred); self.assertEqual((m['edge_fp'],m['fp15'],m['pred_px'],m['neg_fp'],m['spill_unmatched']),(1,1,1,1,1));self.assertEqual(m['p15'],0);self.assertIsNone(m['r15'])
    def test_truth_not_rederived_from_intensity(self):
        noise=make(1536,102,'noise'); x,y,x1,y1=noise.box
        self.assertGreater(np.ptp(noise.rgb[y:y1,x:x1]),40);self.assertFalse(noise.footprint.any());self.assertFalse(noise.centres.any())
        dots=make(2048,102,'dots');self.assertEqual(len(dots.dot_centres),45); self.assertEqual(dots.centres.sum(),45);self.assertTrue(dots.footprint.any())
    def test_same_layout_across_sides(self):
        for family in ('glyphs','wires','noise'):
            a=make(2048,103,family); b=make(1536,103,family); np.testing.assert_array_equal(a.centres,b.centres);np.testing.assert_array_equal(a.footprint,b.footprint)
            x,y,x1,y1=a.box; z,t,z1,t1=b.box; np.testing.assert_array_equal(a.rgb[y:y1,x:x1],b.rgb[t:t1,z:z1]);
        wire=make(1536,101,'wires');self.assertTrue(wire.centres[:,:PAD].any());self.assertTrue(wire.centres[:,-PAD:].any());self.assertFalse(wire.centres[:4,:].any());

if __name__=='__main__':unittest.main()
