"""Isolate verl weight-transfer sockets across independent Ray clusters.

Ray job IDs can repeat across clusters. RAY_TMPDIR already identifies the run
and is inherited by both the sender and receiver; no GPU imports are needed.
"""
import functools
import hashlib
import os
import posixpath
import re


_NAMESPACE = re.compile(r"^ns-[0-9a-f]{16}-")
_RANK_SUFFIX = re.compile(r"(-replica-\d+-rank-\d+)(?:\.sock)?$")
_MAX_SOCKET_PATH_BYTES = 107  # Linux sockaddr_un.sun_path includes a final NUL.


def namespace_ipc_address(address, ray_tmpdir):
    """Return a deterministic, idempotent filesystem IPC address for one run.

    No environment is read here. Non-filesystem transports and absent run IDs
    are unchanged. Only the namespace is added; replica/rank remain visible.
    """
    if not ray_tmpdir or not isinstance(address, str) or not address.startswith("ipc:///"):
        return address
    namespace = hashlib.sha256(os.fsencode(posixpath.normpath(ray_tmpdir))).hexdigest()[:16]
    directory, basename = posixpath.split(address[len("ipc://"):])
    basename = _NAMESPACE.sub("", basename)
    filename = f"ns-{namespace}-{basename}"
    path = posixpath.join(directory, filename)
    if len(os.fsencode(path)) > _MAX_SOCKET_PATH_BYTES:
        # A long directory must not break bind/connect. Keep distinct original
        # endpoints distinct even when their readable names need shortening.
        original = posixpath.join(directory, basename)
        digest = hashlib.sha256(os.fsencode(original)).hexdigest()[:16]
        match = _RANK_SUFFIX.search(basename)
        suffix = match.group(1) if match else ""
        path = f"/tmp/ns-{namespace}-ipc-{digest}{suffix}.sock"
        if len(os.fsencode(path)) > _MAX_SOCKET_PATH_BYTES:
            raise ValueError("IPC replica/rank suffix is too long for a Unix socket path")
    return "ipc://" + path


def _wrap_initializer(initializer):
    @functools.wraps(initializer)
    def initialize(self, zmq_handle, *args, **kwargs):
        address = namespace_ipc_address(zmq_handle, os.environ.get("RAY_TMPDIR"))
        return initializer(self, address, *args, **kwargs)

    initialize._trip_ipc_namespaced = True
    return initialize


def patch_bucketed_weight_transfer(module):
    """Patch only the two verl constructors, without changing transfer logic."""
    for name in ("BucketedWeightSender", "BucketedWeightReceiver"):
        cls = getattr(module, name, None)
        if cls is None or getattr(cls.__init__, "_trip_ipc_namespaced", False):
            continue
        cls.__init__ = _wrap_initializer(cls.__init__)
