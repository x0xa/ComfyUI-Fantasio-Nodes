import json
import os
import shutil
import signal
import socket
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from uuid import UUID

import comfy.model_management as management
import folder_paths


DRAMA_ROOT = Path("/opt/reel-speech")
WORKER_SOCKET = Path("/tmp/drama3-worker.sock")
WORKER_GROUP = Path("/tmp/drama3-worker.pgid")
WORKER_LOG = Path("/tmp/drama3-worker.log")
IDLE_MEMORY_MIB = 2048
POLL_SECONDS = 0.25


def wait_for_memory(interruptible):
    for _ in range(45):
        if interruptible:
            management.throw_exception_if_processing_interrupted()
        used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                       text=True, timeout=5)
        if int(used.strip()) < IDLE_MEMORY_MIB:
            return
        time.sleep(1)
    raise RuntimeError("The GPU did not release its model memory")


def stop_worker():
    try:
        group = int(WORKER_GROUP.read_text().strip())
    except (FileNotFoundError, ValueError):
        return False
    with suppress(ProcessLookupError):
        os.killpg(group, signal.SIGKILL)
    WORKER_SOCKET.unlink(missing_ok=True)
    WORKER_GROUP.unlink(missing_ok=True)
    return True


def connect_worker():
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(str(WORKER_SOCKET))
        return connection
    except OSError:
        connection.close()
        return None


def start_worker():
    management.unload_all_models()
    management.soft_empty_cache()
    stop_worker()
    wait_for_memory(interruptible=True)
    environment = os.environ.copy()
    for setting in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        environment.pop(setting, None)
    environment["VIRTUAL_ENV"] = str(DRAMA_ROOT / "env")
    environment["PATH"] = str(DRAMA_ROOT / "env/bin") + os.pathsep + environment["PATH"]
    with WORKER_LOG.open("ab") as log:
        worker = subprocess.Popen([DRAMA_ROOT / "env/bin/python", DRAMA_ROOT / "synthesize.py", WORKER_SOCKET],
                                  env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                  start_new_session=True, close_fds=True)
    WORKER_GROUP.write_text(str(worker.pid))
    while True:
        connection = connect_worker()
        if connection is not None:
            return connection
        if worker.poll() is not None:
            raise RuntimeError("Drama 3 stopped while loading its models")
        management.throw_exception_if_processing_interrupted()
        time.sleep(POLL_SECONDS)


def ask_worker(connection, directory):
    connection.sendall(f"{directory}\n".encode("utf-8"))
    connection.settimeout(POLL_SECONDS)
    reply = b""
    while not reply.endswith(b"\n"):
        management.throw_exception_if_processing_interrupted()
        try:
            chunk = connection.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            break
        reply += chunk
    reply = reply.decode("utf-8", errors="replace").strip()
    if reply != "OK":
        raise RuntimeError(reply[4:] if reply.startswith("ERR:") else "Drama 3 stopped before completing the recordings")


def record_with_worker(directory):
    try:
        connection = connect_worker() or start_worker()
        with connection:
            ask_worker(connection, directory)
    except BaseException:
        stop_worker()
        raise


def install_gpu_load_hook():
    load_models_gpu = management.load_models_gpu

    def load_models_gpu_without_drama(*args, **kwargs):
        if stop_worker():
            wait_for_memory(interruptible=False)
        return load_models_gpu(*args, **kwargs)

    management.load_models_gpu = load_models_gpu_without_drama


install_gpu_load_hook()


class FantasioReelSpeech:
    CATEGORY = "Fantasio/Reels"
    FUNCTION = "record"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"batch": ("STRING",), "phrases": ("STRING",)}}

    def record(self, batch, phrases):
        subfolder = "reel-speech/" + str(UUID(batch))
        directory = Path(folder_paths.get_output_directory()) / subfolder
        directory.mkdir(parents=True, exist_ok=True)
        root = Path(folder_paths.get_input_directory()).resolve()
        lines = json.loads(phrases)
        for line in lines:
            if type(line["id"]) is not int:
                raise ValueError("Invalid speech reference or recording ID")
            if line["reference"] is not None:
                sample = (root / line["reference"]).resolve()
                if not sample.is_relative_to(root) or not sample.is_file():
                    raise ValueError("Invalid speech reference")
                line["reference"] = str(sample)
        manifest = directory / "input.json"
        manifest.write_text(json.dumps(lines))
        try:
            record_with_worker(directory)
            files = json.loads((directory / "result.json").read_text())
            return {"ui": {"audio": [dict(file, subfolder=subfolder, type="output") for file in files]}}
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            manifest.unlink(missing_ok=True)
