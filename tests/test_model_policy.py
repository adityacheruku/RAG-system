"""The provisional policy rejects every real model load, including unsafe inputs."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parents[1] / 'Main' / 'flask app'
sys.path.insert(0, str(BACKEND))
from model_policy import ModelPolicyError, load_verified_model


class ModelPolicyTests(unittest.TestCase):
    def test_missing_artifact_is_rejected(self):
        with self.assertRaises(ModelPolicyError):
            load_verified_model('missing-snapshot')

    def test_hash_mismatch_cannot_be_authorized_by_caller_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'model.safetensors').write_bytes(b'not-a-model')
            (root / 'manifest.json').write_text('{"sha256":"wrong"}')
            with self.assertRaises(ModelPolicyError):
                load_verified_model(root)

    def test_unsafe_checkpoint_and_remote_identifier_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'pytorch_model.bin').write_bytes(b'never-unpickle')
            for source in (tmp, 'remote/model', None):
                with self.subTest(source=source), self.assertRaises(ModelPolicyError):
                    load_verified_model(source)

    def test_environment_cannot_override_policy(self):
        with patch.dict(os.environ, {'RAG_MODEL_DIR': 'untrusted', 'RAG_MODEL_ALLOW_UNSAFE': '1'}):
            with self.assertRaises(ModelPolicyError):
                load_verified_model(os.environ['RAG_MODEL_DIR'])


if __name__ == '__main__':
    unittest.main()
