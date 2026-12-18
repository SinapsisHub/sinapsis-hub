"""Required real framework gates: do not run with a fake Agent or Template base."""
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import yaml

from sinapsis.cli import generic_agent_builder
from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
from sinapsis.template import TemplateMetadata
from sinapsis_benchmarking.templates import BenchmarkStart, BenchmarkEnd, NumpyArrayPacketInput, PacketArraySnapshot
from sinapsis_benchmarking.evidence import TimingReport


def metadata(name):
    return TemplateMetadata(template_instance_name=name,agent_name="test")


def test_packet_contract(tmp_path):
    first=BenchmarkStart({"metadata":metadata("BenchmarkStart_Reference"),"expected_items":2})
    last=BenchmarkEnd({"metadata":metadata("BenchmarkEnd_Reference"),"start_template":"BenchmarkStart_Reference","label":"test","workload_id":"fixture",
                       "warmup":1,"runs":2,"output_path":str(tmp_path/"timing.json")})
    snapshot=PacketArraySnapshot({"metadata":metadata("Snapshot"),"benchmark_template":"BenchmarkEnd_Reference",
                                  "output_path":str(tmp_path/"output.npz")})
    for i in range(3):
        packets=[ImagePacket(content=np.ones((1,2))), ImagePacket(content=np.zeros((1,2)))]
        text=TextPacket(content="unrelated")
        c=DataContainer(images=packets,texts=[text])
        c.generic_data["UnrelatedProducer"] = {"value": 7}
        assert first.execute(c) is c
        assert "BenchmarkStart_Reference" in c.generic_data
        assert "BenchmarkStart" not in c.generic_data
        for p in packets:p.content+=1
        assert last.execute(c) is c
        assert snapshot.execute(c) is c
        assert c.images[0] is packets[0] and c.images[1] is packets[1] and c.texts[0] is text
        assert "BenchmarkStart_Reference" not in c.generic_data
        assert "BenchmarkEnd_Reference" in c.generic_data
        assert "BenchmarkEnd" not in c.generic_data
        assert c.generic_data["BenchmarkEnd_Reference"]["complete"] == (i==2)
        assert c.generic_data["UnrelatedProducer"] == {"value": 7}
        assert bool(c.files)==(i==2)
    result=TimingReport.model_validate_json((tmp_path/"timing.json").read_text())
    assert len(result.samples)==2 and all(x.items==2 for x in result.samples)
    assert (tmp_path/"output.npz").exists()
    with pytest.raises(FileExistsError):
        BenchmarkEnd({"metadata":metadata("Other"),"start_template":"BenchmarkStart_Reference","label":"test","workload_id":"fixture",
                      "output_path":str(tmp_path/"timing.json")})


def test_repeatable_numeric_source(tmp_path):
    path=tmp_path/"fixture.npy"; np.save(path,np.ones((1,2)))
    source=NumpyArrayPacketInput({"metadata":metadata("Read"),"sources":[{"path":str(path),"collection":"images"}]})
    first=source.execute(DataContainer()); first.images[0].content[:]=4
    second=source.execute(DataContainer())
    np.testing.assert_array_equal(second.images[0].content,np.ones((1,2)))


@pytest.mark.integration
def test_real_for_loop_agent(tmp_path,monkeypatch):
    """The one essential contract: ForLoop keeps runtime state and starts each iteration with fresh inputs."""
    monkeypatch.chdir(tmp_path)
    cfg=files("sinapsis_benchmarking").joinpath("configs/benchmark_smoke.yaml")
    path=tmp_path/"smoke.yaml";path.write_text(cfg.read_text())
    agent=generic_agent_builder(path)
    agent(container=None)
    report=TimingReport.model_validate_json((tmp_path/"reports/smoke.timing.json").read_text())
    assert report.warmup==1 and len(report.samples)==2
    assert all(x.items==1 for x in report.samples)
    assert len({x.fingerprint for x in report.samples})==1
