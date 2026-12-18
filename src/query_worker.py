"""Unload the NF4 runtime on a visual search. It requires a different Transformers ABI."""

import multiprocessing
import os
import traceback


def _serve(pipe):
    try:
        if os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("MEMDEX_CPU_ALL") == "1":
            from src.nf4_cpu import NF4CPUQueryEncoder
            model = NF4CPUQueryEncoder()
        else:
            from src.nf4 import NF4Encoder
            model = NF4Encoder()
        pipe.send((True, None))
        while True:
            request = pipe.recv()
            if request is None:
                return
            pipe.send((True, model.encode(request, query=True)))
    except EOFError:
        return
    except Exception:
        pipe.send((False, traceback.format_exc()))
    finally:
        pipe.close()


class NF4QueryWorker:
    name = "nf4"

    def __init__(self):
        context = multiprocessing.get_context("spawn")
        self.pipe, remote = context.Pipe()
        self.worker = context.Process(target=_serve, args=(remote,), daemon=True)
        self.worker.start()
        remote.close()
        self._receive()

    def _receive(self):
        if not self.pipe.poll(90):
            self.close()
            raise TimeoutError("NF4 encoder did not respond")
        ok, value = self.pipe.recv()
        if not ok:
            self.close()
            raise RuntimeError(value)
        return value

    def encode(self, texts, query):
        if not query:
            raise ValueError("This worker only encodes search queries")
        self.pipe.send(texts)
        return self._receive()

    def close(self):
        if not self.pipe.closed:
            try:
                self.pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
            self.pipe.close()
        self.worker.join(timeout=8)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join()


def load_encoder(name):
    if name == "nf4":
        return NF4QueryWorker()
    from src.embeddings import Encoder

    return Encoder(name)
