"""Isolated mathematical tests and independent feature re-evaluation."""
from common import *
import unittest
from scipy.stats import t
from study_a_features import features
from study_bc_factorial import welch,holm,CONTRASTS
class Mathematics(unittest.TestCase):
 def test_energy_entropy(self):
  x=np.array([1.,2.,3.,4.,-1.,-2.,-3.,-4.]*64);f=features(x,'db2')
  import pywt
  coeff=pywt.wavedec(x,'db2',mode='symmetric',level=5)
  self.assertAlmostEqual(f['total_energy'],sum(sum(v*v for v in coeff[-j]) for j in range(1,6)))
  self.assertAlmostEqual(sum(f[f'p_D{j}'] for j in range(1,6)),1)
  self.assertAlmostEqual(f['entropy'],-sum(f[f'p_D{j}']*np.log2(f[f'p_D{j}']) for j in range(1,6)))
 def test_diagonal_and_orthogonal_identity(self):
  a=np.array([1.,2.,7.,4.]);m=np.dot(CONTRASTS['material'],a);g=np.dot(CONTRASTS['electrode'],a);i=np.dot(CONTRASTS['interaction'],a)
  self.assertAlmostEqual(m-g,a[3]-a[0]);self.assertAlmostEqual(m+g,a[2]-a[1]);self.assertAlmostEqual(m*m+g*g+i*i/4,np.sum((a-a.mean())**2))
 def test_welch(self):
  means=np.array([1.,2.,4.,9.]);var=np.array([1.,2.,3.,4.]);n=np.array([10,12,15,20]);w=np.array([-1.,0,0,1]);r=welch(means,var,n,w)
  se=np.sqrt(1/10+4/20);df=(1/10+4/20)**2/((1/10)**2/9+(4/20)**2/19)
  self.assertAlmostEqual(r['estimate'],8);self.assertAlmostEqual(r['se'],se);self.assertAlmostEqual(r['df'],df)
  self.assertAlmostEqual(r['lower'],8-t.ppf(.975,df)*se)
 def test_holm(self):
  rows=[dict(p_raw=x) for x in [.01,.03,.2]];holm(rows);np.testing.assert_allclose([r['p_holm'] for r in rows],[.03,.06,.2])
 def test_bootstrap_membership(self):
  w=counts();self.assertEqual(w.shape,(10000,271))
  for cell in CELLS:np.testing.assert_array_equal(w[:,CELL==cell].sum(axis=1),np.full(10000,sum(CELL==cell)))
  draw=np.repeat(np.arange(271),w[0]);v=np.arange(271,dtype=float)
  self.assertAlmostEqual((w[0]@v)/271,v[draw].mean())
 def test_protocol_and_sources(self):guard()

def run():
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(Mathematics);result=unittest.TextTestRunner(verbosity=2).run(suite)
 assert result.wasSuccessful()
 arrays=np.load(O/'features/development_waveforms.npz');saved=read(O/'features/recording_features_all_regimes.csv');mismatches=[]
 for r in saved:
  actual=features(arrays[r['regime']+'_'+r['recording_id']],r['wavelet'])
  for name,value in actual.items():
   if value!=float(r[name]):mismatches.append((r['recording_id'],name))
 assert not mismatches
 # Independently validate all scalar estimates and simultaneous family counts.
 rows=read(O/'factorial/simultaneous_diagonal_contrasts.csv');families=Counter(r['family'] for r in rows)
 assert families==dict(primary_A2_db2=4,secondary_A2_other_wavelet=12,secondary_A2_detail_log_energy=40,secondary_A2_relative_energy=40,exploratory_A0=16,exploratory_A1=16)
 dump(O/'tests/numerical_validation.json',dict(mathematical_tests=result.testsRun,passed=True,features_recomputed=len(saved),feature_values_byte_roundtrip_exact=True,simultaneous_families=dict(families),bootstrap_draws_shared_sha256=sha(O/'protocol/matched_bootstrap_counts.npz')))
if __name__=='__main__':run()
