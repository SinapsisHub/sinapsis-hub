"""Backend-free report math, integrity and smoke acceptance tests."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sinapsis_benchmarking.evidence import Sample, atomic_bytes, build_timing_report, compare_timing, packet_fingerprint
from sinapsis_benchmarking.numerical import array_metrics, detection_agreement, compare_snapshots


class EvidenceTests(unittest.TestCase):
    def make_report(self, latency, fingerprint):
        return build_timing_report(label="model",workload_id="input-v1",scope="infer",collection="images",sync="none",
            device_id=0,warmup=1,samples=[Sample(latency_ms=latency,items=2,fingerprint=fingerprint)],artifact=None)

    def test_timing_comparison_and_input_integrity(self):
        a, b = self.make_report(4, "a"), self.make_report(2, "a")
        result = compare_timing(a,b)
        self.assertEqual(result["mean_speedup"], 2)
        self.assertEqual(b.summary["items_per_second"], 1000)
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            compare_timing(a,self.make_report(2,"different"))
        with self.assertRaisesRegex(ValueError, "Unverified"):
            compare_timing(a,self.make_report(2,None))
        self.assertFalse(compare_timing(a,self.make_report(2,None),True)["content_fingerprints_matched"])

    def test_fingerprint_order_dtype_and_content(self):
        a=np.array([1,2],np.float32); b=np.array([2,1],np.float32)
        fingerprint=lambda *values: packet_fingerprint([SimpleNamespace(content=v) for v in values],"images")
        self.assertEqual(fingerprint(a),fingerprint(a.copy()))
        self.assertNotEqual(fingerprint(a),fingerprint(a.astype(np.float16)))
        self.assertNotEqual(fingerprint(a,b),fingerprint(b,a))

    def test_atomic_no_clobber(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"report.json"
            atomic_bytes(path,b"first",False)
            with self.assertRaises(FileExistsError): atomic_bytes(path,b"second",False)
            self.assertEqual(path.read_bytes(),b"first")
            atomic_bytes(path,b"second",True)
            self.assertEqual(path.read_bytes(),b"second")

    def test_numeric_output(self):
        ref=np.array([[0.,1.,2.]])
        cand=np.array([[.1,1.,2.]])
        r=array_metrics(ref,cand,.01,.001,classification=True)
        self.assertFalse(r["allclose"])
        self.assertEqual(r["reference_top1"],r["candidate_top1"])
        self.assertAlmostEqual(r["mae"],.1/3)
        with self.assertRaises(ValueError): array_metrics(ref,cand[:,:2],.01,.001)
        with self.assertRaises(ValueError): array_metrics(ref,np.full_like(ref,np.nan),.01,.001)

    def test_yolo_matching(self):
        # Three candidates; first two overlap and are same class, third is distinct.
        ref=np.array([[[10,10,50],[10,10,50],[4,4,8],[4,4,8],[.9,.8,.1],[.1,.2,.95]]])
        cand=ref.copy();cand[0,0,2]+=1
        result=detection_agreement(ref,cand,.25,.45,.5,300)
        self.assertEqual(result["matched"],2)
        self.assertEqual(result["agreement_recall"],1)
        self.assertLess(result["min_matched_iou"],1)
        cand[:,4:]=0
        result=detection_agreement(ref,cand,.25,.45,.5,300)
        self.assertEqual(result["matched"],0)
        self.assertEqual(result["agreement_recall"],0)
        self.assertIsNone(result["agreement_precision"])

    def test_snapshot_input_mismatch(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/f"{name}.npz" for name in ("a","b")]
            for i,p in enumerate(paths):
                manifest={"schema_version":1,"kind":"packet_array_snapshot","workload_id":"sample",
                    "input_fingerprint":str(i),"collection":"images","keys":["packet_000000"]}
                np.savez(p,manifest=np.frombuffer(json.dumps(manifest).encode(),dtype=np.uint8),packet_000000=np.ones(1))
            with self.assertRaisesRegex(ValueError,"fingerprints"):
                compare_snapshots(*paths,mode="numeric",rtol=.01,atol=.001,confidence=.25,nms=.45,
                                  match_iou=.5,max_detections=300,allow_unverified=False)


if __name__ == "__main__":
    unittest.main()
