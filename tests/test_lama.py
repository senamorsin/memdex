"""Offline tests for LaMa's ONNX session selection and concurrency."""

import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np

from src.lama import Lama, SessionPool

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


def cuda_session(device_id=0):
    session = Mock()
    session.get_providers.return_value = [CUDA, CPU]
    session.get_provider_options.return_value = {CUDA: {"device_id": str(device_id)}}
    return session


class LamaTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, clear=True))
        self.ort = Mock()
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": self.ort}))
        self.ort.get_available_providers.return_value = [CUDA, CPU]

    def test_cpu_default_and_single_pool_for_concurrent_callers(self):
        with patch("os.cpu_count", return_value=72):
            default = Lama()
        self.assertEqual(
            (default.device, default.workers, default.threads), ("cpu", 1, 4)
        )

        os.environ.update(
            MEMDEX_LAMA_WORKERS="3", MEMDEX_LAMA_THREADS="2", MEMDEX_LAMA_GPUS="0"
        )
        model = Lama()
        self.assertEqual(model.gpus, 0)
        start = threading.Barrier(4, timeout=2)

        def pool():
            start.wait()
            return model.session

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(pool) for _ in range(4)]
            self.assertTrue(all(f.result() is model.session for f in futures))
        self.assertEqual(self.ort.InferenceSession.call_count, 3)
        for call in self.ort.InferenceSession.call_args_list:
            self.assertEqual(call.args[1].intra_op_num_threads, 2)
            self.assertEqual(call.kwargs["providers"], [CPU])

    def test_invalid_configuration_rejected_before_loading_model(self):
        for key in ("MEMDEX_LAMA_WORKERS", "MEMDEX_LAMA_THREADS"):
            for value in ("0", "9", "1.5"):
                with (
                    self.subTest(key=key, value=value),
                    patch.dict(os.environ, {key: value}),
                    self.assertRaises(ValueError),
                ):
                    Lama()
        os.environ["MEMDEX_LAMA_DEVICE"] = "auto"
        with self.assertRaises(ValueError):
            Lama()
        self.ort.InferenceSession.assert_not_called()

    def test_cuda_warms_each_session_with_fallback_disabled(self):
        os.environ.update(MEMDEX_LAMA_DEVICE="cuda", MEMDEX_LAMA_WORKERS="2")
        sessions = [cuda_session(), cuda_session()]
        self.ort.InferenceSession.side_effect = sessions
        model = Lama()
        self.assertEqual(model.gpus, 1)
        self.assertIsInstance(model.session, SessionPool)
        for session, call in zip(
            sessions, self.ort.InferenceSession.call_args_list, strict=True
        ):
            self.assertEqual(call.args[1].intra_op_num_threads, 1)
            self.assertEqual(call.kwargs["providers"][0][0], CUDA)
            self.assertEqual(call.kwargs["providers"][0][1]["device_id"], 0)
            session.disable_fallback.assert_called_once_with()
            session.run.assert_called_once()
            methods = [c[0] for c in session.method_calls]
            self.assertLess(methods.index("disable_fallback"), methods.index("run"))
            outputs, inputs = session.run.call_args.args
            self.assertIsNone(outputs)
            for key, channels in (("image", 3), ("mask", 1)):
                self.assertEqual(inputs[key].shape, (1, channels, 512, 512))
                self.assertEqual(inputs[key].dtype, np.float32)

    def test_cuda_gpu_count_must_evenly_divide_workers(self):
        os.environ.update(MEMDEX_LAMA_DEVICE="cuda", MEMDEX_LAMA_WORKERS="6")
        for value in ("0", "9", "1.5", "4", "8"):
            with (
                self.subTest(gpus=value),
                patch.dict(os.environ, MEMDEX_LAMA_GPUS=value),
                self.assertRaises(ValueError),
            ):
                Lama()
        os.environ.update(MEMDEX_LAMA_WORKERS="8", MEMDEX_LAMA_GPUS="8")
        self.assertEqual(Lama().gpus, 8)
        self.ort.InferenceSession.assert_not_called()

    def test_cuda_workers_distributed_round_robin(self):
        os.environ.update(
            MEMDEX_LAMA_DEVICE="cuda", MEMDEX_LAMA_WORKERS="6", MEMDEX_LAMA_GPUS="3"
        )
        expected = [0, 1, 2, 0, 1, 2]
        sessions = [cuda_session(device_id) for device_id in expected]
        self.ort.InferenceSession.side_effect = sessions
        pool = Lama().session
        actual = [
            call.kwargs["providers"][0][1]["device_id"]
            for call in self.ort.InferenceSession.call_args_list
        ]
        self.assertEqual(actual, expected)
        self.assertTrue(all(type(device_id) is int for device_id in actual))
        for session, device_id in zip(sessions, expected, strict=True):
            session.get_provider_options.assert_called_once_with()
            session.run.assert_called_once()
            session.run.return_value = device_id
        self.assertEqual([pool.run(None, {}) for _ in sessions], expected)

    def test_cuda_rejects_session_on_wrong_device(self):
        os.environ.update(
            MEMDEX_LAMA_DEVICE="cuda", MEMDEX_LAMA_WORKERS="2", MEMDEX_LAMA_GPUS="2"
        )
        misplaced = cuda_session(0)
        self.ort.InferenceSession.side_effect = [cuda_session(0), misplaced]
        with self.assertRaises(RuntimeError):
            _ = Lama().session
        misplaced.get_provider_options.assert_called_once_with()
        misplaced.run.assert_not_called()

    def test_cuda_unavailable_or_silently_replaced(self):
        os.environ["MEMDEX_LAMA_DEVICE"] = "cuda"
        self.ort.get_available_providers.return_value = [CPU]
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            _ = Lama().session
        self.ort.InferenceSession.assert_not_called()

        self.ort.get_available_providers.return_value = [CUDA, CPU]
        session = self.ort.InferenceSession.return_value
        session.get_providers.return_value = [CPU]
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            _ = Lama().session
        session.run.assert_not_called()

    def test_cuda_warmup_failure_propagates(self):
        os.environ["MEMDEX_LAMA_DEVICE"] = "cuda"
        session = self.ort.InferenceSession.return_value = cuda_session()
        session.run.side_effect = RuntimeError("CUDA error")
        with self.assertRaisesRegex(RuntimeError, "CUDA error"):
            _ = Lama().session
        self.assertEqual(self.ort.InferenceSession.call_count, 1)


class SessionPoolTests(unittest.TestCase):
    def test_empty_pool_rejected(self):
        with self.assertRaises(ValueError):
            SessionPool([])

    def test_exclusive_leases_and_reuse_after_failure(self):
        entered = [threading.Event() for _ in range(3)]
        release = [threading.Event() for _ in range(2)]
        used = {}

        class FakeSession:
            def run(self, outputs, index):
                used[index] = self
                entered[index].set()
                if index < 2:
                    release[index].wait(3)
                if index == 0:
                    raise RuntimeError("failed edit")
                return index

        pool = SessionPool([FakeSession(), FakeSession()])
        with ThreadPoolExecutor(max_workers=3) as executor:
            try:
                first = executor.submit(pool.run, None, 0)
                second = executor.submit(pool.run, None, 1)
                self.assertTrue(entered[0].wait(1) and entered[1].wait(1))
                self.assertIsNot(used[0], used[1])
                third = executor.submit(pool.run, None, 2)
                self.assertFalse(entered[2].wait(0.05))
                release[0].set()
                with self.assertRaisesRegex(RuntimeError, "failed edit"):
                    first.result(timeout=1)
                self.assertEqual(third.result(timeout=1), 2)
                self.assertIs(used[2], used[0])
            finally:
                for event in release:
                    event.set()
            self.assertEqual(second.result(timeout=1), 1)
