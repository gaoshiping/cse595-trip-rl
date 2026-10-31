"""CPU-only regression tests for concurrent Ray weight-transfer isolation."""
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


PATCH_DIR = Path(__file__).resolve().parent / "patches"
sys.path.insert(0, str(PATCH_DIR))
from ipc_namespace import namespace_ipc_address, patch_bucketed_weight_transfer


ADDRESS = "ipc:///tmp/rl-colocate-zmq-01000000-replica-1-rank-3.sock"


def fake_transfer_module():
    """Keep the real constructor signatures, replacing all device/socket work."""
    module = types.ModuleType("verl.workers.rollout.vllm_rollout.bucketed_weight_transfer")

    class Sender:
        def __init__(self, zmq_handle, bucket_size_mb=512, use_shm=False):
            self.zmq_handle = zmq_handle
            self.bucket_size_mb = bucket_size_mb
            self.use_shm = use_shm

    class Receiver:
        def __init__(self, zmq_handle, device, use_shm=False):
            self.zmq_handle = zmq_handle
            self.device = device
            self.use_shm = use_shm

    module.BucketedWeightSender = Sender
    module.BucketedWeightReceiver = Receiver
    return module


class IPCNamespaceTests(unittest.TestCase):
    def test_same_run_is_stable_and_independent_runs_are_isolated(self):
        first = namespace_ipc_address(ADDRESS, "/tmp/ray/run_a")
        self.assertEqual(first, namespace_ipc_address(ADDRESS, "/tmp/ray/run_a/"))
        self.assertNotEqual(first, namespace_ipc_address(ADDRESS, "/tmp/ray/run_b"))
        self.assertTrue(first.endswith("replica-1-rank-3.sock"))

    def test_missing_run_and_other_transports_are_unchanged(self):
        for run in (None, ""):
            self.assertEqual(namespace_ipc_address(ADDRESS, run), ADDRESS)
        for address in ("tcp://127.0.0.1:1234", "inproc://weights", "ipc://@abstract", None):
            self.assertEqual(namespace_ipc_address(address, "/tmp/ray/a"), address)

    def test_idempotent_and_new_run_replaces_namespace(self):
        first = namespace_ipc_address(ADDRESS, "/tmp/ray/a")
        self.assertEqual(namespace_ipc_address(first, "/tmp/ray/a"), first)
        second = namespace_ipc_address(first, "/tmp/ray/b")
        self.assertEqual(second, namespace_ipc_address(ADDRESS, "/tmp/ray/b"))
        self.assertEqual(second.count("/ns-"), 1)

    def test_rank_replica_and_original_endpoint_remain_distinct(self):
        addresses = [ADDRESS, ADDRESS.replace("replica-1", "replica-2"),
                     ADDRESS.replace("rank-3", "rank-4"), ADDRESS.replace("01000000", "02000000")]
        self.assertEqual(len({namespace_ipc_address(a, "/tmp/ray/a") for a in addresses}), 4)

    def test_socket_path_length_with_long_unicode_inputs(self):
        long_address = "ipc:///tmp/" + "目录" * 100 + "/" + ADDRESS.rsplit("/", 1)[1]
        address = namespace_ipc_address(long_address, "/tmp/" + "run" * 200)
        self.assertLessEqual(len(os.fsencode(address[len("ipc://"):])), 107)
        self.assertTrue(address.endswith("replica-1-rank-3.sock"))
        self.assertEqual(namespace_ipc_address(address, "/tmp/" + "run" * 200), address)
        other = namespace_ipc_address(long_address.replace("目录", "路径"), "/tmp/" + "run" * 200)
        self.assertNotEqual(address, other)

    def test_simulated_sender_receiver_match_with_positional_and_keyword_arguments(self):
        module = fake_transfer_module()
        patch_bucketed_weight_transfer(module)
        first_init = module.BucketedWeightSender.__init__
        patch_bucketed_weight_transfer(module)
        self.assertIs(module.BucketedWeightSender.__init__, first_init)
        with patch.dict(os.environ, {"RAY_TMPDIR": "/tmp/ray/a"}):
            sender = module.BucketedWeightSender(ADDRESS, 128, True)
            receiver = module.BucketedWeightReceiver(zmq_handle=ADDRESS, device="cuda:3", use_shm=True)
        self.assertEqual(sender.zmq_handle, receiver.zmq_handle)
        self.assertNotEqual(sender.zmq_handle, ADDRESS)
        self.assertEqual((sender.bucket_size_mb, sender.use_shm), (128, True))
        self.assertEqual((receiver.device, receiver.use_shm), ("cuda:3", True))
        with patch.dict(os.environ, {"RAY_TMPDIR": "/tmp/ray/b"}):
            other = module.BucketedWeightReceiver(ADDRESS, "cuda:3")
        self.assertNotEqual(other.zmq_handle, sender.zmq_handle)
        with patch.dict(os.environ, {}, clear=True):
            unchanged = module.BucketedWeightSender(zmq_handle=ADDRESS)
        self.assertEqual(unchanged.zmq_handle, ADDRESS)

    def test_import_hook_patches_only_target_and_keeps_qwen_alias(self):
        # Load the hook under a private name and remove its finder afterwards.
        # No torch, transformers, Ray or ZMQ module is loaded by this test.
        before = list(sys.meta_path)
        try:
            spec = importlib.util.spec_from_file_location("_ipc_test_sitecustomize", PATCH_DIR / "sitecustomize.py")
            hook = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(hook)
            self.assertIsNone(hook._Finder().find_spec("some.unrelated.module", None))

            class Loader:
                def exec_module(self, module):
                    pass

            module = fake_transfer_module()
            hook._Loader(Loader()).exec_module(module)
            with patch.dict(os.environ, {"RAY_TMPDIR": "/tmp/ray/hook"}):
                self.assertEqual(module.BucketedWeightSender(ADDRESS).zmq_handle,
                                 namespace_ipc_address(ADDRESS, "/tmp/ray/hook"))
            qwen = types.ModuleType(hook._TARGET)
            qwen.Qwen3_5DecoderLayer = type("Layer", (), {"block_type": "linear_attention"})
            hook._Loader(Loader()).exec_module(qwen)
            self.assertEqual(qwen.Qwen3_5DecoderLayer().layer_type, "linear_attention")
        finally:
            sys.meta_path[:] = before


if __name__ == "__main__":
    unittest.main()
