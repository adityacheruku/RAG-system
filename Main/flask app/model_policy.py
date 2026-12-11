"""Fail-closed model execution gate pending an owner-approved artifact policy.

No snapshot or digest is currently approved. In particular, a caller-provided
path, environment variable, or self-supplied checksum cannot authorize loading.
"""


class ModelPolicyError(RuntimeError):
    """Authentic model execution is not authorized by the current policy."""


def load_verified_model(_model_path=None):
    """Reject every authentic load until a reviewed trust anchor is installed.

An enabling implementation must verify the entire immutable snapshot,
    whitelist module classes, require safetensors and prevent unsafe fallback.
    No constructor or deserializer is called by this provisional policy.
    """
    raise ModelPolicyError(
        "Authentic model loading disabled: no approved, verified safetensors snapshot policy is installed."
    )
