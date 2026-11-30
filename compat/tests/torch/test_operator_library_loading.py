"""Native extension absence must be a truthful loader failure, not a namespace."""
import tempfile
import unittest
from pathlib import Path
import jittor
from jittor.compat.shim import activate
activate(auto_scan_extensions=False,build_extensions=False,configure_cuda=False,local_home=False)
import torch

class TestOperatorLibraryLoading(unittest.TestCase):
    def test_missing_library_raises_loader_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                torch.ops.load_library(Path(directory)/'absent.so')
        self.assertEqual(torch.ops.loaded_libraries,set())

    def test_existing_native_abi_not_claimed_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            library=Path(directory)/'native.so';library.write_bytes(b'not a Jittor dispatcher library')
            with self.assertRaisesRegex(OSError,'native Torch dispatcher'):
                torch.ops.load_library(library)
        self.assertEqual(torch.ops.loaded_libraries,set())

    def test_path_type_errors_are_not_hidden(self):
        with self.assertRaises(TypeError):torch.ops.load_library(object())

    def test_existing_real_provider_is_preserved(self):
        from jittor.compat.torch.library import _OpsDispatcher
        class Provider:
            def __init__(self):
                self.loaded_libraries = set()
            def load_library(self, path):
                self.path = path
                self.loaded_libraries.add(path)
                return self
        provider=Provider()
        dispatcher=_OpsDispatcher(provider)
        self.assertIs(dispatcher.load_library('provider-owned-path'),provider)
        self.assertEqual(provider.path,'provider-owned-path')
        self.assertIs(dispatcher.loaded_libraries,provider.loaded_libraries)
        self.assertEqual(dispatcher.loaded_libraries,{'provider-owned-path'})

    def test_unknown_namespace_still_has_normal_dispatch_behavior(self):
        with self.assertRaises(AttributeError):
            torch.ops.not_registered.some_operator()

if __name__=='__main__':unittest.main()
