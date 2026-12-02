"""Verify Qwen training and checkpoint continuation with a lightweight client."""

import importlib.abc
import json
import socket
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {
            "torch",
            "triton",
            "mlops",
            "localmotion",
            "localmotion_workloads",
        }:
            raise AssertionError("client imported " + fullname)


sys.meta_path.insert(0, Block())
here = Path(__file__).resolve().parent
application = next(
    parent for parent in (here, *here.parents) if (parent / "examples").is_dir()
)
sys.path.insert(0, str(application))
sys.path.insert(0, str(here))
from _example_resume import run_continuation  # noqa: E402

from examples.data.text import TokenBatches  # noqa: E402
from localmotion_client import (  # noqa: E402
    SSH,
    BatchConfig,
    Execution,
    LoRA,
    Memory,
    Model,
    Objective,
    Optimizer,
    ServiceClient,
)
from localmotion_client.parallelism import data_parallel  # noqa: E402
from localmotion_client.preparation import PlanningOptions  # noqa: E402
from localmotion_client.text import text_build_candidates  # noqa: E402


def checkpoint(handle, destination, trained, *, lora):
    info = handle.manifest().result().info
    assert info.completed_updates == info.metadata["next_update"] == 3
    handle.download(destination).result()
    with tarfile.open(destination / "ranks/rank-00000.lm") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        assert (manifest["frozen_state_id"] is not None) == lora
        assert ("embed.weight" in manifest["omitted_parameters"]) == lora
        hashes = {row["name"]: row["blake3"] for row in manifest["tensors"]}
        # This fixture uses one worker and untied FP32 weights. Native checkpoint
        # tensor descriptors give their complete geometry without engine imports.
        assert manifest["logical_rank"] == 0 and not manifest["gathered_tensors"]
        tensors = {row["name"]: row for row in manifest["tensors"]}
        weights = {}
        for name, expected in trained.items():
            assert name not in manifest["omitted_parameters"]
            row = tensors[manifest["derived_tensors"].get(name, name)]
            dtype = np.dtype(row["dtype"].removeprefix("torch.")).newbyteorder(
                "<" if manifest["byteorder"] == "little" else ">"
            )
            array = np.frombuffer(
                archive.extractfile(row["member"]).read(), dtype=dtype
            )
            assert array.dtype == np.float32 and row.get("region_offset", 0) == 0
            assert array.size == row["storage_elements"]
            assert tuple(row["shape"]) == np.shape(expected)
            weights[name] = np.ndarray(
                tuple(row["shape"]),
                dtype=array.dtype,
                buffer=array,
                offset=row["storage_offset"] * array.itemsize,
                strides=tuple(n * array.itemsize for n in row["stride"]),
            ).copy()
    return hashes, weights


def qualify(options):
    connection = (
        {"ssh": SSH(options["ssh_host"], options["port"])}
        if options.get("ssh_host")
        else {"base_url": f"http://127.0.0.1:{options['port']}"}
    )
    with (
        TemporaryDirectory(prefix="localmotion-qwen-example-") as temporary,
        ServiceClient(**connection, token=options["token"]) as service,
    ):
        root = Path(temporary)
        data = root / "data"
        data.mkdir()
        tokens = np.arange(97, dtype=np.uint32) % 16
        tokens.tofile(data / "train.bin")
        ((tokens + 1) % 16).tofile(data / "val.bin")
        (data / "meta.json").write_text(json.dumps({"vocab_size": 16}))
        precision = {"compute_dtype": "float32", "grad_dtype": "float32"}
        model_config = {"architecture": {"max_seq_len": 4}}
        if options["lora"]:
            precision["lora_dtype"] = "float32"
            model_config["lora_seed"] = 45
        model = Model.from_pretrained(
            options["checkpoint"],
            config=model_config,
            precision=precision,
            lora=LoRA(2, alpha=2) if options["lora"] else None,
        )
        terms = {
            "tokens": Objective("cross_entropy"),
            "balance": Objective("moe_balance"),
        }
        request = dict(
            model=model,
            objective=Objective.sum(terms),
            optimizer=Optimizer(
                "adamw",
                defaults={"lr": 0.001},
                precision={
                    "gradient_dtype": "float32",
                    "master_dtype": "float32",
                    "opt_state_dtype": "float32",
                },
            ),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": 8,
                    "max_sequence_length": 4,
                    "max_sequences": 2,
                }
            ),
            memory=Memory(6, 0.125),
            execution=Execution(seed=45, reject_overbudget=False),
            operations={
                "step" if options["pieces"] == 1 else "forward_backward": ["metrics"],
                "forward": ["metrics"],
            },
            build_candidates=text_build_candidates(
                microbatch_tokens=[8], parallelism=[data_parallel(1)]
            ),
            planning=PlanningOptions(microbatch_counts=[1]),
        )
        preview = service.describe_training(**request).result()
        request["model"] = preview.config.model
        coefficient = preview.config.model.config["architecture"][
            "router_aux_loss_coef"
        ]
        request["objective"] = Objective.sum(terms, weights={"balance": coefficient})
        first, resumed = run_continuation(
            service,
            root,
            request,
            TokenBatches(data, 4, 2),
            pieces=options["pieces"],
            validation=TokenBatches(data, 4, 2, split="val"),
        )
        metrics, continuation = first.metrics, resumed.metrics
        np.testing.assert_allclose(
            [row["loss"] for row in metrics], options["losses"], rtol=1e-5, atol=2e-5
        )
        np.testing.assert_allclose(
            [row["lr"] for row in metrics], options["rates"], rtol=1e-7, atol=0
        )
        np.testing.assert_allclose(
            first.evaluations,
            options["evaluations"],
            rtol=1e-5,
            atol=2e-5,
        )
        hashes, actual = checkpoint(
            first.checkpoint,
            root / "first-checkpoint",
            options["initial"],
            lora=options["lora"],
        )
        resumed_hashes, _ = checkpoint(
            resumed.checkpoint,
            root / "resumed-checkpoint",
            options["initial"],
            lora=options["lora"],
        )
        assert hashes == resumed_hashes
        for name, value in actual.items():
            initial = np.asarray(options["initial"][name], np.float32)
            np.testing.assert_allclose(
                value - initial,
                np.asarray(options["final"][name], np.float32) - initial,
                rtol=0.003,
                atol=2e-6,
                err_msg=name,
            )
        result = {
            "client_host": socket.gethostname(),
            "runs": [first.run_id, resumed.run_id],
            "pieces": options["pieces"],
            "family": options["family"],
            "metrics": metrics,
            "resumed_metrics": continuation,
            "actual_example": True,
            "independent_loss_and_weights": True,
            "exact_checkpoint_continuation": True,
        }
    assert service._memory.used == service._work.pending.used == (0, 0)
    result["all_client_claims_released"] = True
    return result


raw = sys.stdin.buffer.read((8 << 20) + 1)
assert len(raw) <= 8 << 20
print(json.dumps(qualify(json.loads(raw))))
