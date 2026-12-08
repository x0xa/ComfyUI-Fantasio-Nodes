import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import UUID

import comfy.model_management as management
import folder_paths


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
            management.unload_all_models()
            management.soft_empty_cache()
            self.wait_for_memory()
            try:
                with subprocess.Popen([sys.executable, "/opt/reel-speech/supervise.py", str(directory)],
                                      stdin=subprocess.PIPE) as process:
                    try:
                        while process.poll() is None:
                            management.throw_exception_if_processing_interrupted()
                            time.sleep(0.25)
                    finally:
                        process.stdin.close()
                    if process.wait():
                        raise RuntimeError("Drama 3 stopped before completing the recordings")
            finally:
                self.wait_for_memory(interruptible=False)
            files = json.loads((directory / "result.json").read_text())
            return {"ui": {"audio": [dict(file, subfolder=subfolder, type="output") for file in files]}}
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            manifest.unlink(missing_ok=True)

    @staticmethod
    def wait_for_memory(interruptible=True):
        for _ in range(45):
            if interruptible:
                management.throw_exception_if_processing_interrupted()
            used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                           text=True, timeout=5)
            if int(used.strip()) < 2048:
                return
            time.sleep(1)
        raise RuntimeError("The GPU did not release its model memory")
