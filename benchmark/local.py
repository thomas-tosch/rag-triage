"""Local-only llama.cpp inference for study 004 (Windows x64)."""

import ctypes as c
import json
import os
import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from http.client import HTTPConnection

from .dataset import verify
from .pilot import BASE, MODEL
from .runner import peak_bytes

SERVER = BASE / "llama/llama-server.exe"
MODELS = {
    "small": (MODEL, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "large": (
        BASE / "1.7b.gguf",
        "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
    ),
}
SETTINGS = dict(n_predict=48, temperature=0, seed=17, cache_prompt=False, stream=False)
FLAGS = "--offline -ngl 0 -t 8 -tb 8 -c 4096 -np 1 --no-webui --no-slots --no-cache-prompt --no-context-shift".split()


@contextmanager
def serve(size, folder):
    model, sha = MODELS[size]
    verify(model, sha)
    verify(SERVER, "5112dd775d8689f0fb4383c5353db9ac1e652ef98639b82b508fc306df721c4e")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)

    def request(endpoint, data):
        conn = HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            conn.request(
                "POST",
                endpoint,
                json.dumps(data),
                {"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            response = conn.getresponse()
            result = json.load(response)
            if response.status != 200:
                raise RuntimeError(f"Local server {response.status}")
            return result
        finally:
            conn.close()

    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    args = [
        SERVER,
        "-m",
        model,
        *FLAGS,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        key,
    ]
    with (
        (folder / "runtime.log").open("ab") as log,
        subprocess.Popen(
            args,
            env=env,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as proc,
    ):
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("local server exited, inspect runtime.log")
                try:
                    request("/tokenize", dict(content="test"))
                    break
                except (OSError, RuntimeError):
                    time.sleep(0.1)
            else:
                raise TimeoutError("local server did not start")

            def generate(prompt):
                start = time.perf_counter()
                tokens = request(
                    "/tokenize", dict(content=prompt, add_special=True, parse_special=True)
                )["tokens"]
                if len(tokens) + 48 > 4096:
                    raise ValueError("input would exceed context")
                result = request("/completion", dict(prompt=tokens, **SETTINGS))
                elapsed = time.perf_counter() - start
                if result["truncated"] or result["tokens_evaluated"] != len(tokens):
                    raise ValueError("context mismatch")
                handle = int(proc._handle)
                peak = peak_bytes(handle)
                times = [c.c_ulonglong() for _ in range(4)]
                if not c.windll.kernel32.GetProcessTimes(
                    c.c_void_p(handle), *(c.byref(x) for x in times)
                ):
                    raise c.WinError()
                return dict(
                    answer=result["content"],
                    tokens=tokens,
                    generated=result["tokens_predicted"],
                    stop=result["stop_type"],
                    wall_s=elapsed,
                    peak_bytes=peak,
                    cpu_s=(times[2].value + times[3].value) / 1e7,
                )

            yield generate
        finally:
            if proc.poll() is None:
                proc.terminate()
