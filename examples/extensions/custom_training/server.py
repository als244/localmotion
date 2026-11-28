"""Start in an existing GPU allocation with LOCALMOTION_TOKEN set."""

from localmotion.server import Allocation, Server

server = Server(
    allocation=Allocation.from_environment(),
    service_root="./custom-training-data",
    workload_packages=["example-training-components"],
)
server.serve(host="127.0.0.1", port=8000)
