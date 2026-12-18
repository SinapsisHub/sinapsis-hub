"""Check native evaluator report compatibility and the Template packet contract."""
import pytest
from sinapsis.data_transport import DataContainer, FilePacket, TextPacket
from sinapsis.template import TemplateMetadata

from sinapsis_lm_eval.gguf_backend import GGUFOptions
from sinapsis_lm_eval.templates import gguf_evaluation
from sinapsis_lm_eval.reports import read_report
from test_reports import make_report


def test_gguf_cpu_options():
    with pytest.raises(ValueError):
        GGUFOptions(gpu_layers=0)
    assert GGUFOptions(gpu_layers=0,verify_cuda=False).gpu_layers==0


def test_gguf_packet_and_file_contract(tmp_path,monkeypatch):
    model=tmp_path/"model.gguf";model.write_bytes(b"GGUF")
    tok=tmp_path/"tokenizer";tok.mkdir()
    exe=tmp_path/"llama-server";exe.touch()
    report=tmp_path/"report.json"
    def evaluate(*args):
        return make_report(model=str(model)).model_copy(update={"backend":"llama.cpp"})
    monkeypatch.setattr(gguf_evaluation,"evaluate_gguf",evaluate)
    attrs={"metadata":TemplateMetadata(template_instance_name="Eval",agent_name="test"),
           "source_file_index":0,"tokenizer_path":str(tok),"server_executable":str(exe),"output_path":str(report)}
    template=gguf_evaluation.LMEvalGGUF(attrs)
    file=FilePacket(content=str(model));text=TextPacket(content="untouched")
    c=DataContainer(files=[file],texts=[text])
    assert template.execute(c) is c
    assert c.files[0] is file and c.texts[0] is text
    assert c.files[-1].content==str(report)
    assert read_report(report).backend=="llama.cpp"
