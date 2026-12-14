"""Generate minimal Docker recipes and downstream dependency protection."""

import shlex
from pathlib import Path

from sinapsis_infra.core.constants import CONTAINER_ROOT, CONTAINER_VENV, MANIFEST_FILE, UV
from sinapsis_infra.core.models import Acceleration, Backend, Capability, ProvisionPlan
from sinapsis_infra.hardware.cuda import policy_for
from sinapsis_infra.runtimes.llama_cpp.native import SOURCE_NAME, cmake_flags
from sinapsis_infra.provisioning.resolution import binary_policy, constraint_text
from sinapsis_infra.provisioning.project_lock import PROJECT_DIRECTORY, project_sync_options
from sinapsis_infra.provisioning.indexes import REGISTRY, credential_indexes, credential_names, plan_indexes

LOCK_FILE = "requirements.lock"
CONSTRAINTS_FILE = "constraints.txt"
BASE_TAG = "SINX_BASE_IMAGE"
RUNTIME_PYTHON = f"{CONTAINER_VENV}/bin/python"
CONTAINER_USER = "sinx"
CONTAINER_UID = 10001
CONTAINER_GID = 10001
CONTAINER_HOME = f"/home/{CONTAINER_USER}"
UV_CACHE_PATH = f"{CONTAINER_HOME}/.cache/uv"
COPY_OWNER = f"--chown={CONTAINER_UID}:{CONTAINER_GID}"
UV_CACHE_MOUNT = f"--mount=type=cache,id=sinx-uv-user-v1,target={UV_CACHE_PATH},uid={CONTAINER_UID},gid={CONTAINER_GID}"

# Docker's base is deliberately independent from the application requirements.
FOUNDATION = f"""ARG UV_IMAGE
ARG PYTHON_IMAGE
ARG CUDA_IMAGE
FROM ${{UV_IMAGE}} AS uv_source
FROM ${{PYTHON_IMAGE}} AS foundation
COPY --from=uv_source /uv /uvx /usr/local/bin/
ENV VIRTUAL_ENV={CONTAINER_VENV} \\
    PATH={CONTAINER_VENV}/bin:{CONTAINER_ROOT}/bin:$PATH \\
    UV_CONSTRAINT={CONTAINER_ROOT}/{CONSTRAINTS_FILE} \\
    UV_PYTHON_DOWNLOADS=never \\
    UV_LINK_MODE=copy \\
    PYTHONUNBUFFERED=1 \\
    PYTHONDONTWRITEBYTECODE=1
RUN groupadd --gid {CONTAINER_GID} {CONTAINER_USER} && useradd --uid {CONTAINER_UID} --gid {CONTAINER_GID} --create-home {CONTAINER_USER} \\
    && install -d -o {CONTAINER_UID} -g {CONTAINER_GID} {CONTAINER_ROOT} {CONTAINER_ROOT}/bin {CONTAINER_ROOT}/lib /app /models /artifacts /tmp/sinapsis-staging {CONTAINER_HOME}/.cache
USER {CONTAINER_USER}
RUN uv --no-config venv --no-project --no-python-downloads {CONTAINER_VENV} \\
    && touch {CONTAINER_ROOT}/{CONSTRAINTS_FILE} {CONTAINER_ROOT}/{LOCK_FILE}
USER root
"""


def shell_args(values: tuple[str, ...]) -> str:
    """Quote generated arguments for a POSIX Docker RUN instruction."""
    return shlex.join(values)


def apt_install(packages: tuple[str, ...]) -> str:
    """Install selected Debian libraries without persisting the apt cache."""
    if not packages:
        return ""
    return (
        "RUN apt-get update && apt-get install -y --no-install-recommends "
        + shell_args(packages)
        + " && rm -rf /var/lib/apt/lists/*\n"
    )


def sync_args(plan: ProvisionPlan, python: str, lock: str) -> tuple[str, ...]:
    """Install exactly the resolved lock, including source and accelerator options."""
    command = (UV, "--no-config", "pip", "sync", "--python", python, "--require-hashes", lock)
    options = (*plan.index_options, "--index-strategy", REGISTRY.strategy) if plan.index_options else ()
    return (*command, *binary_policy(plan.uv_options), *plan.uv_options, *options)


def sync_step(plan: ProvisionPlan, *, application: bool = False) -> str:
    """Use BuildKit cache for wheel downloads, outside the final image layers."""
    if not plan.lock:
        return ""
    mounts = UV_CACHE_MOUNT + "".join(
        f" --mount=type=secret,id={name},env={name}"
        for name in credential_names(credential_indexes(plan_indexes(plan)))
    )
    if plan.project_lock is not None:
        project = f"{CONTAINER_ROOT}/{PROJECT_DIRECTORY}"
        return (
            f"COPY {COPY_OWNER} {PROJECT_DIRECTORY}/ {project}/\n"
            f"USER {CONTAINER_USER}\n"
            f"RUN {mounts} UV_CACHE_DIR={UV_CACHE_PATH} "
            f"env -u UV_CONSTRAINT -u UV_INDEX UV_PROJECT_ENVIRONMENT={CONTAINER_VENV} "
            + shell_args(
                (
                    UV,
                    "--directory",
                    project,
                    "sync",
                    "--frozen",
                    "--no-dev",
                    "--no-install-project",
                    "--no-python-downloads",
                    "--python",
                    RUNTIME_PYTHON,
                    *project_sync_options(plan),
                )
            )
            + "\nUSER root\n"
        )
    # An application image inherits the base's downstream exclusions (e.g. nvidia-cublas<0).
    # uv checks constraints for exact pins in hash mode. Scope the unset to this full-lock
    # sync so subsequent installs still use the protected constraints written by finish().
    prefix = "env -u UV_CONSTRAINT " if application else ""
    return (
        f"COPY {COPY_OWNER} {LOCK_FILE} {CONTAINER_ROOT}/{LOCK_FILE}\n"
        f"USER {CONTAINER_USER}\n"
        f"RUN {mounts} UV_CACHE_DIR={UV_CACHE_PATH} {prefix}"
        + shell_args(sync_args(plan, RUNTIME_PYTHON, f"{CONTAINER_ROOT}/{LOCK_FILE}"))
        + "\nUSER root\n"
    )


def source_step(plan: ProvisionPlan) -> str:
    """Compile the pinned standalone server only in the builder stage."""
    if not any(a.source for a in plan.native_artifacts):
        return ""
    flags = shell_args(cmake_flags(plan.acceleration, plan.cuda_architectures))
    return (
        f"COPY native/{SOURCE_NAME} /tmp/{SOURCE_NAME}\n"
        f"RUN mkdir -p /tmp/llama-src && tar -xzf /tmp/{SOURCE_NAME} -C /tmp/llama-src --strip-components=1 "
        f"&& cmake -S /tmp/llama-src -B /tmp/llama-build {flags} "
        "&& cmake --build /tmp/llama-build --parallel 4 --target llama-server "
        f"&& cp -a /tmp/llama-build/bin/. {CONTAINER_ROOT}/bin/\n"
    )


def finish(plan: ProvisionPlan) -> str:
    """Install the base contract and preserve non-root runtime execution."""
    options = plan.uv_options
    text = ""
    if plan.target.architecture == "amd64":
        variant = policy_for(plan.cuda_version).variant if plan.acceleration == Acceleration.CUDA else "cpu"
        text += f"ENV UV_TORCH_BACKEND={variant}\n"
    indexes = [options[index + 1] for index, value in enumerate(options) if value == "--index"]
    if indexes:
        text += 'ENV UV_INDEX="' + " ".join(indexes) + '"\n'
    # CUDA libraries distributed as Python wheels are not on the system loader path by default.
    if plan.acceleration == Acceleration.CUDA:
        lib = f"{CONTAINER_VENV}/lib/python{'.'.join(plan.python.split('.')[:2])}/site-packages/nvidia"
        paths = ":".join(
            f"{lib}/{name}/lib"
            for name in (
                "cuda_runtime",
                "cublas",
                "cudnn",
                "cuda_nvrtc",
                "nvjitlink",
                "cusparse",
                "cufft",
                "curand",
                "cusolver",
                "nccl",
            )
        )
        site = lib.rsplit("/", 1)[0]
        paths += f":{lib}/cu13/lib:{lib}/cu13/bin:{site}/tensorrt_libs"
        text += f"ENV LD_LIBRARY_PATH={CONTAINER_ROOT}/lib:{CONTAINER_ROOT}/bin:{paths}:/usr/local/nvidia/lib:/usr/local/nvidia/lib64\n"
    return (
        text
        + f"""COPY {COPY_OWNER} {CONSTRAINTS_FILE} {CONTAINER_ROOT}/{CONSTRAINTS_FILE}
COPY {COPY_OWNER} {MANIFEST_FILE} {CONTAINER_ROOT}/{MANIFEST_FILE}
USER {CONTAINER_USER}
WORKDIR /app
CMD ["python"]
"""
    )


def docker_recipe(plan: ProvisionPlan, *, application: bool = False) -> str:
    """Render a reproducible base or a thin application image extending that base."""
    header = "# syntax=docker/dockerfile:1\n"
    if application:
        return (
            header
            + f"ARG {BASE_TAG}=scratch\nFROM ${{{BASE_TAG}}}\nUSER root\n"
            + sync_step(plan, application=True)
            + finish(plan)
        )
    source = any(a.source for a in plan.native_artifacts)
    builder = bool(plan.build_packages or plan.llama_source or source or plan.cuda_image)
    recipe = header + FOUNDATION + apt_install(plan.system_packages)
    toolkit_path = f"/usr/local/cuda-{plan.cuda_version}"
    if plan.cuda_image:
        recipe += "FROM ${CUDA_IMAGE} AS cuda_toolkit\n"
    if builder:
        recipe += "FROM foundation AS builder\n" + apt_install(plan.build_packages)
        if plan.cuda_image:
            recipe += (
                f"COPY --from=cuda_toolkit {toolkit_path} {toolkit_path}\n"
                f"RUN ln -s {toolkit_path} /usr/local/cuda\n"
                "ENV PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda\n"
                "ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64\n"
            )
        recipe += sync_step(plan) + source_step(plan)
        if plan.cuda_image:
            recipe += (
                f"RUN cp -L /usr/local/cuda/lib64/libcudart.so* /usr/local/cuda/lib64/libcublas.so* "
                f"/usr/local/cuda/lib64/libcublasLt.so* {CONTAINER_ROOT}/lib/\n"
            )
        recipe += f"FROM foundation AS runtime\nCOPY --from=builder {COPY_OWNER} {CONTAINER_ROOT} {CONTAINER_ROOT}\n"
        if Capability.CUDA_DEVEL in plan.capabilities:
            # An explicitly requested development profile intentionally retains its toolchain.
            recipe += (
                f"COPY --from=builder {toolkit_path} {toolkit_path}\n"
                f"RUN ln -s {toolkit_path} /usr/local/cuda\n"
                "ENV PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda\n" + apt_install(plan.build_packages)
            )
    else:
        recipe += sync_step(plan)
    if plan.native_artifacts and not source:
        recipe += f"COPY {COPY_OWNER} native/ {CONTAINER_ROOT}/bin/\n"
    return recipe + finish(plan)


def write_lock_files(directory: Path, plan: ProvisionPlan) -> None:
    """Write locked inputs and exact downstream version constraints."""
    (directory / LOCK_FILE).write_text(plan.lock, encoding="utf-8", newline="\n")
    (directory / CONSTRAINTS_FILE).write_text(protected_constraints(plan), encoding="utf-8", newline="\n")


def protected_constraints(plan: ProvisionPlan) -> str:
    """Disallow accidental incompatible runtime families in a downstream image layer."""
    major = policy_for(plan.cuda_version).major if plan.acceleration == Acceleration.CUDA else None
    blocked: set[str] = set()
    for other in (11, 12, 13):
        if other != major:
            blocked.update(
                f"{name}-cu{other}" for name in ("tensorrt", "nvidia-cuda-runtime", "nvidia-cublas", "nvidia-cudnn")
            )
            blocked.update(f"tensorrt-cu{other}-{part}" for part in ("libs", "bindings"))
    if major != 13:
        blocked.update(("nvidia-cuda-runtime", "nvidia-cublas"))
    if major is None:
        blocked.update(("tensorrt", "onnxruntime-gpu", "torch-tensorrt"))
    if Capability.ONNX in plan.capabilities:
        blocked.add("onnxruntime-gpu")
    if Capability.ONNX_GPU in plan.capabilities:
        blocked.add("onnxruntime")
    return constraint_text(plan.lock) + "".join(f"{name}<0\n" for name in sorted(blocked))
