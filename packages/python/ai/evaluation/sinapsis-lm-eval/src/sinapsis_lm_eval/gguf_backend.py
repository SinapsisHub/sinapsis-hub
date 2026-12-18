"""Native llama.cpp GGUF evaluation, adapted from the verified smoke study."""
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sinapsis_lm_eval.reports import EvaluationSettings, build_report


class GGUFOptions(BaseModel):
    """Native local server controls; requested CUDA is checked against its process allocation."""

    model_config = ConfigDict(extra="forbid")
    gpu_layers: int = Field(default=99, ge=0)
    threads: int = Field(default=8, gt=0)
    parallel: int = Field(default=4, gt=0)
    max_gen_tokens: int = Field(default=256, gt=0)
    startup_timeout: int = Field(default=360, gt=0)
    verify_cuda: bool = True

    @model_validator(mode="after")
    def valid(self):
        if self.verify_cuda and self.gpu_layers == 0:
            raise ValueError("CPU evaluation must set verify_cuda=false")
        return self


def harness_revision(checkout: Path | None) -> str:
    import lm_eval

    installed = version("lm-eval")
    if checkout is None:
        if "dev" in installed:
            raise ValueError("A development lm-eval installation requires harness_checkout for provenance")
        return installed
    root = checkout.resolve(strict=True)
    if not Path(lm_eval.__file__).resolve().is_relative_to(root):
        raise ValueError("Imported lm_eval is not from the supplied checkout")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Use a clean lm-eval checkout")
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return installed + "+" + commit


def gpu_memory_mib(pid: int) -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=20,
    )
    return sum(int(parts[1].strip()) for line in output.splitlines()
               if len(parts := line.split(",")) == 2 and parts[0].strip() == str(pid)
               and parts[1].strip().isdigit())


@contextmanager
def local_server(executable: Path, model: Path, settings: EvaluationSettings, options: GGUFOptions, log_path: Path):
    """Own only this explicitly configured local native server, ending it even on evaluation failure."""
    import requests

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    if options.gpu_layers == 0:
        env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    args = [str(executable), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "-ngl", str(options.gpu_layers), "-t", str(options.threads),
            "-c", str(settings.max_model_len * options.parallel), "-np", str(options.parallel),
            "--seed", str(settings.seed)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        server = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + options.startup_timeout
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited {server.returncode}; see {log_path}")
                try:
                    if requests.get(url+"/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"llama-server readiness timed out; see {log_path}")
            if options.verify_cuda:
                resident = gpu_memory_mib(server.pid)
                if resident <= 0 or resident < model.stat().st_size // (2 * 1024**2):
                    raise RuntimeError(f"CUDA model-scale allocation not confirmed ({resident} MiB); see {log_path}")
            yield url
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def evaluate_gguf(model, tokenizer_path, executable, checkout, settings, options, log_path):
    """Evaluate native teacher-forced likelihood and generation on a matched HF tokenizer."""
    import math
    import requests
    from lm_eval import simple_evaluate
    from lm_eval.api.instance import Instance
    from lm_eval.models.gguf import GGUFLM
    from lm_eval.models.utils import normalize_gen_kwargs
    from transformers import AutoTokenizer

    harness_version = harness_revision(checkout)
    backend_version = subprocess.check_output([str(executable), "--version"], text=True, stderr=subprocess.STDOUT,
                                               timeout=20).strip()
    tok = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True, trust_remote_code=False)

    class ChatGGUF(GGUFLM):
        @property
        def tokenizer_name(self):
            return str(tokenizer_path)

        def chat_template(self, chat_template=False):
            return tok.chat_template if chat_template else None

        def apply_chat_template(self, chat_history, add_generation_prompt=True):
            return tok.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=add_generation_prompt)

        def _generate_one(self, args):
            text, kwargs = args
            response = self.gguf_completion(context=text, stop=kwargs.get("until", ["</s>"]),
                max_tokens=normalize_gen_kwargs(kwargs, self.max_gen_toks)["max_gen_toks"])
            if not response or not response.get("choices") or not isinstance(response["choices"][0].get("text"), str):
                raise RuntimeError("Native GGUF server returned no generation")
            return response["choices"][0]["text"]

    with local_server(executable, model, settings, options, log_path) as url:
        prompt = tok.apply_chat_template([{"role":"user","content":"What is quantization?"}],
                                         tokenize=False, add_generation_prompt=True)
        expected = tok.encode(prompt, add_special_tokens=False)
        response = requests.post(url+"/tokenize", json={"content":prompt,"add_special":False,"parse_special":True}, timeout=30)
        response.raise_for_status()
        if response.json()["tokens"] != expected:
            raise ValueError("HF and native GGUF tokenizers disagree")
        lm = ChatGGUF(base_url=url, max_length=settings.max_model_len, max_gen_toks=options.max_gen_tokens,
                      parallel=options.parallel, temperature=0.0)
        if lm._tokenize(prompt, False) != expected:
            raise ValueError("Native harness and HF tokenizers disagree")
        probe = lm.loglikelihood([Instance(request_type="loglikelihood",doc={},arguments=(prompt,"Test"),idx=0)])
        if len(probe) != 1 or not math.isfinite(probe[0][0]):
            raise RuntimeError("Native teacher-forced loglikelihood probe failed")
        start = time.perf_counter()
        native = simple_evaluate(model=lm, tasks=settings.tasks, num_fewshot=settings.num_fewshot,
            batch_size=1, limit=settings.limit, log_samples=True, bootstrap_iters=settings.bootstrap_iters,
            apply_chat_template=settings.apply_chat_template, fewshot_as_multiturn=settings.fewshot_as_multiturn,
            random_seed=settings.seed,numpy_random_seed=settings.seed,torch_random_seed=settings.seed,
            fewshot_random_seed=settings.seed)
        return build_report(native, model=str(model), backend="llama.cpp", backend_version=backend_version,
                            harness_version=harness_version, settings=settings, runtime_options=options.model_dump(),
                            elapsed_seconds=time.perf_counter()-start)
