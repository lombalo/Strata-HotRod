#!/usr/bin/env python3
"""Opt-in NemoChonk Nano integration. Native NCX, separate from the Qwen engine.

The upstream source (including its Tekken-aware server) is pinned as a git
submodule. No model downloads or Qwen-pack conversions are performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party" / "strata-nemochonk"
PIN = "60ae5d102c20aa51bde0eeb77ab4cb21d935973b"
PREFIX = "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-"
MODELS = {
    "IQ3_S": (39_965_122_144, "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409"),
    "IQ3_XXS": (37_009_231_456, "2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276"),
    "IQ2_S": (34_051_706_464, "b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d"),
    "IQ2_XS": (31_086_095_968, "4ad38de37c7f537aa6ee4d23699a890f2b1fd05d9c91f53325353e8ebc15997a"),
    "IQ2_XXS": (28_141_301_344, "b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906"),
}
TOKENIZER_URL = ("https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/"
                 "resolve/d3b310494081437ae27c6617e733d733ce43a098/tokenizer/tokenizer.json")
TOKENIZER_BYTES = 22_176_222
TOKENIZER_SHA = "d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"
SIDECARS = {
    "dmtp5": ("NemoChonk-Nano-95B-A7B-DMTP5.strata", 1_075_544_064,
              "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"),
    "vision": ("NemoChonk-Nano-95B-A7B-Vision.strata", 1_742_110_720,
               "61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf"),
}
SPECIAL = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 9: "[TOOL_CALLS]",
           10: "[IMG]", 11: "<pad>", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]"}


def family_requested(argv):
    return any(v == "--family=nemochonk" or
               (v == "--family" and i + 1 < len(argv) and argv[i + 1] == "nemochonk")
               for i, v in enumerate(argv))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def absolute(path):
    return Path(path).expanduser().resolve()


def model_file(path=None, directory=None, quant=None):
    if path and directory:
        raise ValueError("use --model-path or --gguf-dir, not both")
    if not path:
        if not directory:
            raise ValueError("provide --gguf-dir DIR or --model-path FILE (existing ISTA GGUF)")
        path = absolute(directory) / (PREFIX + (quant or "IQ3_S") + ".gguf")
    path = absolute(path)
    selected = next((q for q in MODELS if path.name == PREFIX + q + ".gguf"), None)
    if not selected or (quant and quant != selected):
        raise ValueError("choose an official ISTA GSQ-RCO filename and matching --model; no Qwen pack or sidecar")
    if not path.is_file():
        raise ValueError(f"model not found: {path}; no weights are downloaded automatically")
    expected = MODELS[selected][0]
    if path.stat().st_size != expected:
        raise ValueError(f"{path.name}: expected {expected:,} bytes (ISTA release), got {path.stat().st_size:,}")
    return path, selected


def import_source(offline=False):
    if not (SOURCE / "engine/src/nemochonk/CMakeLists.txt").is_file():
        if offline:
            raise ValueError("NemoChonk source is missing; initialize the pinned submodule first")
        run(["git", "-C", ROOT, "submodule", "update", "--init", "--depth", "1", "--", SOURCE.relative_to(ROOT)])
    head = run(["git", "-C", SOURCE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != PIN:
        raise ValueError(f"NemoChonk source is at {head}, expected {PIN}; use git submodule update --init")
    sys.path.insert(0, str(SOURCE / "terminal/tools"))


def inspect_model(path, quant, verify=False):
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    if g.metadata.get("general.architecture") != "nemochonk":
        raise ValueError("GGUF is not architecture nemochonk")
    geometry = {"block_count": 40, "embedding_length": 3072, "expert_count": 512,
                "expert_used_count": 10, "expert_shared_count": 1, "moe_latent_size": 768,
                "hyper_connection.count": 3, "attention.indexer.top_k": 2048}
    for key, want in geometry.items():
        if g.metadata.get("nemochonk." + key) != want:
            raise ValueError(f"unsupported NemoChonk geometry: {key} (expected {want})")
    if g.metadata.get("split.count", 1) != 1:
        raise ValueError("expected the single-file ISTA GSQ-RCO model")
    tokens = g.metadata.get("tokenizer.ggml.tokens", [])
    if len(tokens) != 262144 or any(tokens[i] != token for i, token in SPECIAL.items()):
        raise ValueError("GGUF vocabulary does not match the NemoChonk Nano Tekken control IDs")
    names = {t.name for t in g.tensors}
    up = sum(n.endswith(".ffn_up_exps.weight") for n in names)
    down = sum(n.endswith(".ffn_down_exps.weight") for n in names)
    if len(names) != len(g.tensors) or up != 28 or down != 28:
        raise ValueError(f"expected 28 latent MoE up/down pairs, got {up}/{down}")
    for t in g.tensors:
        if t.name.endswith(".ffn_up_exps.weight") and t.shape != [768, 4096, 512]:
            raise ValueError(f"unexpected up expert geometry: {t.name}")
        if t.name.endswith(".ffn_down_exps.weight") and t.shape != [4096, 768, 512]:
            raise ValueError(f"unexpected down expert geometry: {t.name}")
    if not {"token_embd.weight", "output.weight"} <= names:
        raise ValueError("GGUF lacks embedding or output tensor")
    size = path.stat().st_size
    for t in g.tensors:
        n = t.expected_bytes()
        if not n or any(d <= 0 for d in t.shape) or g.data_start + t.offset + n > size:
            raise ValueError(f"unsupported, malformed or truncated tensor: {t.name} ({t.type_name})")
    if verify and sha256(path) != MODELS[quant][1]:
        raise ValueError("GGUF SHA-256 differs from the published ISTA checkpoint")
    print(f"[nemochonk] {quant}: {size / 2**30:.2f} GiB, {len(names)} tensors; local GGUF header OK", flush=True)
    return tokens


def detect_arch(gpu):
    out = run(["nvidia-smi", "-i", str(gpu), "--query-gpu=compute_cap",
               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+", out):
        raise ValueError("cannot detect CUDA architecture; pass --cuda-arch 89 for RTX 4060 Ti")
    return out.replace(".", "")


def build_engine(build_dir, arch, jobs, cuda_compiler=None):
    if not re.fullmatch(r"(75|80|86|89|90|100|120)a?", arch):
        raise ValueError("unsupported CUDA architecture for this experimental port")
    cmake = shutil.which("cmake")
    nvcc = cuda_compiler or shutil.which("nvcc")
    if not nvcc and Path("/opt/cuda/bin/nvcc").is_file():
        nvcc = "/opt/cuda/bin/nvcc"
    if not cmake or not nvcc:
        raise ValueError("CMake >= 3.24 and a CUDA toolkit (nvcc) are required; on Arch check /opt/cuda/bin/nvcc")
    build_dir.mkdir(parents=True, exist_ok=True)
    args = [cmake, "-S", SOURCE / "engine/src/nemochonk", "-B", build_dir,
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}", "-DNCX_FLEET_RPATH=OFF"]
    if not (build_dir / "CMakeCache.txt").exists() and shutil.which("ninja"):
        args += ["-G", "Ninja"]
    run(args)
    run([cmake, "--build", build_dir, "--target", "ncx", "--parallel", str(jobs)])
    native = build_dir / "ncx"
    if not native.is_file():
        raise ValueError(f"native executable missing: {native}")
    engine = build_dir / "strata-nemochonk"
    if engine.is_symlink():
        engine.unlink()
    elif engine.exists():
        raise ValueError(f"refusing to overwrite existing {engine}; remove or rename it yourself")
    engine.symlink_to(native.name)
    run([engine, "--version"])
    return engine


def ensure_python(state, offline=False):
    # Independent environment: no changes to HotRod's Qwen dependencies.
    venv = state / "venv"
    python = venv / "bin/python"
    req = SOURCE / "terminal/requirements.txt"
    stamp = venv / ".nemochonk-requirements"
    wanted = PIN + ":" + sha256(req)
    if python.is_file() and stamp.is_file() and stamp.read_text().strip() == wanted:
        return python
    if offline:
        raise ValueError("the NemoChonk Python environment is not prepared; run setup without --offline first")
    if not python.is_file():
        run([sys.executable, "-m", "venv", venv])
    run([python, "-m", "pip", "install", "-r", req])
    stamp.write_text(wanted + "\n")
    return python


def download_tokenizer(cache, offline=False):
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / "tokenizer.hf.json"
    if dest.is_file() and dest.stat().st_size == TOKENIZER_BYTES and sha256(dest) == TOKENIZER_SHA:
        return dest
    if offline:
        raise ValueError("pinned tokenizer not cached; provide --tokenizer-source or run setup online")
    fd, temp = tempfile.mkstemp(dir=cache, prefix=".tokenizer-")
    temp = Path(temp)
    try:
        with os.fdopen(fd, "wb") as f:
            req = urllib.request.Request(TOKENIZER_URL, headers={"User-Agent": "Strata-HotRod-NemoChonk"})
            with urllib.request.urlopen(req, timeout=60) as r:
                left = TOKENIZER_BYTES
                while chunk := r.read(min(1 << 20, left + 1)):
                    left -= len(chunk)
                    if left < 0:
                        raise ValueError("tokenizer download exceeds pinned size")
                    f.write(chunk)
        if temp.stat().st_size != TOKENIZER_BYTES or sha256(temp) != TOKENIZER_SHA:
            raise ValueError("tokenizer download failed pinned size/SHA-256 check")
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def prepare_tokenizer(python, state, tokens, source=None, offline=False):
    # Tekken rule is deliberately not guessed from the GGUF's 'tekken-*' pre name.
    # Use the audited upstream converter and its byte-exact Mistral template.
    if source:
        source = absolute(source)
    else:
        source = download_tokenizer(state / "tokenizer-source", offline)
    if not source.is_file():
        raise ValueError(f"tokenizer source not found: {source}")
    digest = sha256(source)
    target = state / ("tokenizer-" + digest[:16] + "-" + PIN[:8])
    files = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")
    if not all((target / name).is_file() for name in files):
        with tempfile.TemporaryDirectory(dir=state) as tmp:
            converted = Path(tmp) / "converted"
            script = """import sys
from pathlib import Path
from nemochonk_tokenizer import convert_tekken, convert_files, bundled_template
p, out, tpl = map(Path, sys.argv[1:])
if p.name == 'tekken.json':
    convert_tekken(p, out)
else:
    convert_files(p, tpl, out)
"""
            env = dict(os.environ, PYTHONPATH=str(SOURCE / "terminal/tools"))
            run([python, "-c", script, source, converted,
                 SOURCE / "terminal/data/nemochonk-chat_template.jinja"], env=env)
            if target.exists():
                raise ValueError(f"incomplete tokenizer cache: {target}; remove it and retry")
            converted.rename(target)
    vocab = json.loads((target / "vocab.json").read_text(encoding="utf-8"))
    cfg = json.loads((target / "tokenizer.json").read_text(encoding="utf-8"))
    if cfg.get("pre") != "nemochonk" or len(vocab) != 262144:
        raise ValueError("converted tokenizer is not the audited NemoChonk vocabulary")
    # Slots below 1000 include unused placeholders whose spelling can differ.
    if any(vocab.get(v) != i for i, v in SPECIAL.items()) or any(
            vocab.get(token) != i for i, token in enumerate(tokens[1000:], 1000)):
        raise ValueError("tokenizer token IDs differ from the GGUF; refusing to serve")
    return target


def sidecar(kind, path):
    if path is None:
        return None
    p = absolute(path)
    name, size, digest = SIDECARS[kind]
    if not p.is_file() or p.name != name or p.stat().st_size != size or sha256(p) != digest:
        raise ValueError(f"{kind} requires the exact upstream {name}; ISTA GGUF sidecars are not NCX packs")
    return str(p)


def make_config(a, path, quant, engine, tokenizer, state):
    args = ["--model", str(path), "--ctx", str(a.context), "--kv",
            {"int8": "q8_0", "int4": "q4_0"}.get(a.kv, a.kv)]
    if a.pool_workers:
        args += ["--cpu-experts", str(a.pool_workers)]
    cfg = {
        "arch": "nemochonk", "backend": "cuda", "exe": str(engine),
        "engine": "ncx", "args": args, "args_written": list(args),
        "cwd": str(ROOT), "tokenizer": str(tokenizer), "gpu": a.gpu,
        "model_name": PREFIX + quant, "port": a.port, "host": a.host,
        "log": str(state / "engine.log"), "reasoning_effort": a.reasoning_effort,
        "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 64},
        "vram_reserve_mib": a.vram_reserve_mib,
        "env": {"STRATA_RAM_KEEP_GIB": str(a.ram_keep_gib)},
        "drafting": "off",
        "hotrod_nemochonk_source": PIN,
        "prefill_warm": False,
    }
    if a.dmtp5:
        cfg["nemochonk_dmtp5"] = sidecar("dmtp5", a.dmtp5)
        cfg["drafting"] = "on"
    if a.vision_pack:
        cfg["nemochonk_vision"] = sidecar("vision", a.vision_pack)
        cfg["nemochonk_vision_device"] = a.vision_device
    if a.ram_gib is not None:
        cfg["user_args"] = ["--ram-gib", str(a.ram_gib)]
    return cfg


def start_config(config, python, api_key=None, *, open_page=False, offline=False):
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if cfg.get("hotrod_nemochonk_source") != PIN or cfg.get("arch") != "nemochonk":
        raise ValueError("not a HotRod NemoChonk config for the pinned engine")
    if not Path(cfg["exe"]).is_file():
        raise ValueError("native engine missing; run setup again")
    host = cfg.get("host", "127.0.0.1")
    if host not in ("127.0.0.1", "::1", "localhost") and not api_key:
        raise ValueError("a non-loopback bind requires --api-key or STRATA_API_KEY")
    env = dict(os.environ)
    if api_key:
        env["STRATA_API_KEY"] = api_key
    argv = [str(python), "-m", "serve.server", "--engine", "strata",
            "--config", str(config), "--host", host, "--port", str(cfg["port"])]
    if open_page:
        argv.append("--open")
    if offline:
        argv.append("--offline")
    # Run the Tekken-aware upstream API/UI with its own import path; never load
    # the Qwen frontend into this process or route tokens through llama.cpp.
    env.pop("PYTHONPATH", None)
    return subprocess.call(argv, cwd=SOURCE / "terminal", env=env)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def nonnegative(value):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["nemochonk"], default="nemochonk")
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--gguf-dir", type=Path)
    p.add_argument("--data-dir", type=Path, default=Path(os.getenv("STRATA_DATA_DIR", "~/Strata-data")) / "nemochonk")
    p.add_argument("--build-dir", type=Path, default=ROOT / "build-nemochonk")
    p.add_argument("--cuda-arch", help="CUDA compute capability, e.g. 89 (auto-detected by default)")
    p.add_argument("--cuda-compiler")
    p.add_argument("--backend", choices=["cuda"], default="cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--jobs", type=positive, default=min(4, os.cpu_count() or 1))
    p.add_argument("--context", type=positive, default=4096)
    p.add_argument("--kv", choices=["bf16", "q8_0", "q4_0", "int8", "int4"], default="q8_0")
    p.add_argument("--vram-reserve-mib", type=nonnegative, default=600)
    p.add_argument("--ram-keep-gib", type=nonnegative, default=8)
    p.add_argument("--ram-gib", "--resident-budget-gib", type=nonnegative)
    p.add_argument("--pool-workers", type=positive)
    p.add_argument("--port", type=positive, default=8080)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--api-key", default=os.getenv("STRATA_API_KEY"))
    p.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="high")
    p.add_argument("--tokenizer-source", type=Path, help="local official tokenizer.json or tekken.json")
    p.add_argument("--dmtp5", type=Path, help="optional native Strata DMTP5 pack")
    p.add_argument("--vision-pack", type=Path, help="optional native Strata Vision pack")
    p.add_argument("--vision-device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--verify-sha256", action="store_true", help="hash the entire local GGUF before use")
    p.add_argument("--offline", action="store_true", help="refuse downloads; source, environment and tokenizer must already exist")
    p.add_argument("--check", action="store_true", help="check local model header, then exit; no CUDA build")
    p.add_argument("--no-start", action="store_true")
    p.add_argument("--config", type=Path, help="start an existing generated config without building or downloading")
    p.add_argument("--open", action="store_true")
    # Compatibility with explicit family selection via setup.sh; no prompts.
    p.add_argument("--setup", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--build", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        if sys.platform != "linux":
            raise ValueError("this experimental HotRod integration targets Linux CUDA only")
        if a.context > 1_048_576 or a.port > 65535 or a.gpu < 0:
            raise ValueError("context must be <= 1048576, port <= 65535 and GPU index >= 0")
        if a.host not in ("127.0.0.1", "::1", "localhost") and not a.api_key:
            raise ValueError("a non-loopback bind requires --api-key or STRATA_API_KEY")
        if a.config:
            config = absolute(a.config)
            import_source(offline=True)
            python = config.parent / "venv/bin/python"
            if not python.is_file():
                raise ValueError("prepared Python environment not found; run setup again")
            return start_config(config, python, a.api_key, open_page=a.open, offline=a.offline)
        path, quant = model_file(a.model_path, a.gguf_dir, a.model)
        import_source(a.offline)
        tokens = inspect_model(path, quant, a.verify_sha256)
        if a.check:
            return 0
        state = absolute(a.data_dir)
        state.mkdir(parents=True, exist_ok=True)
        build_dir = absolute(a.build_dir)
        arch = a.cuda_arch or detect_arch(a.gpu)
        python = ensure_python(state, a.offline)
        tokenizer = prepare_tokenizer(python, state, tokens, a.tokenizer_source, a.offline)
        engine = build_engine(build_dir, arch, a.jobs, a.cuda_compiler)
        config = state / ("strata-nemochonk-" + quant.lower() + ".json")
        cfg = make_config(a, path, quant, engine, tokenizer, state)
        temp = config.with_suffix(".tmp")
        temp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, config)
        print(f"[nemochonk] config: {config}", flush=True)
        if a.no_start:
            return 0
        return start_config(config, python, a.api_key, open_page=a.open, offline=a.offline)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        p.exit(2, f"nemochonk: {e}\n")


if __name__ == "__main__":
    raise SystemExit(main())
