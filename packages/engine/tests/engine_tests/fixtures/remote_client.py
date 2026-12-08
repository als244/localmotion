"""Identify the hosts participating in the optional remote client tests."""

import os
import socket
import subprocess


def server_host():
    return os.environ.get("LOCALMOTION_DEMO_SERVER_HOST", socket.gethostname())


def client_hostname():
    host = os.environ["LOCALMOTION_DEMO_CLIENT_HOST"]
    return subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "hostname"],
        text=True,
        timeout=30,
    ).strip()
