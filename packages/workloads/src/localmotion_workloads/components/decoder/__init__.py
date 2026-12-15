"""Shared registration for packed decoder families using the extension API."""

from dataclasses import replace
from functools import partial

from localmotion.training.components import ModelComponent, PreparationComponent
from localmotion_workloads.inputs.text import preparation as inputs
from localmotion_workloads.models.families import family as family_definition
from localmotion_workloads.models.families import source_directory

from .. import expert_parallel, training_options
from ..moe_provider import PROVIDERS, gradient_destination_rules
from ..source import component_source
from . import configuration


def _create_training_decoder(factory, settings):
    model = factory(settings)
    if getattr(settings, "vision", None) is not None:
        from localmotion_workloads.inputs.vision.tower import attach

        attach(model, settings)
    if not callable(getattr(model, "token_features", None)) or not callable(
        getattr(getattr(model, "lm_head", None), "objective", None)
    ):
        raise TypeError(
            f"{settings.family} packed decoder training requires model.token_features "
            "and lm_head.objective to consume vocabulary blocks inside the loss. "
            "Use mlops.modules.LanguageModelHead or implement its bounded objective."
        )
    return model


def _image_build(settings, context, *, base):
    result = base(settings, context)
    if not settings.vision or settings.vision["kind"] not in ("qwen", "glm"):
        return result
    # Frozen patch and merge convolutions have fixed input, kernel and stride.
    # cuDNN selects its workspace from the shape and dtype before replay.
    return replace(
        result,
        allocation_invariants={
            **result.allocation_invariants,
            "extern_kernels.convolution": "localmotion/fixed-vision-patches@1",
        },
    )


def _logical_settings(model):
    # Each local expert bank contains the full tensor under its ordinary name.
    config = dict(model.config)
    config.pop("implementation", None)
    config.pop("expert_options", None)
    return replace(model, config=config, implementation=None)


def register(
    registry,
    settings,
    *,
    create=configuration.create,
    configure=None,
    build=configuration.build,
    input_adapter=inputs.adapter,
    initialization=configuration.initialization,
    capture_context=training_options.capture_context,
    capabilities=None,
    gradient_destinations=None,
    sources=(),
    providers=(),
):
    family = settings.family
    preparation = inputs
    messages = None
    if issubclass(settings, configuration.ImageSettings):
        from localmotion_workloads.inputs.vision import messages
        from localmotion_workloads.inputs.vision import preparation as images

        preparation = images
        build = partial(_image_build, base=build)
        input_adapter = partial(images.adapter, base=input_adapter)
        sources = (*sources, "inputs/vision")
    preset = f"localmotion/{family}_packed@1"
    source = component_source(
        (
            "components/decoder",
            "models/families/__init__.py",
            "models/registration.py",
            "components/training_options.py",
            *(
                (
                    "models/moe",
                    "integrations/__init__.py",
                    "integrations/expert_parallel.py",
                    "models/shared/expert_parallel/__init__.py",
                    "components/expert_parallel.py",
                    "components/expert_allocations.py",
                    "components/moe_allocations.py",
                    "components/moe_provider.py",
                )
                if settings.moe
                else ()
            ),
            *(
                ("components/hybrid_allocations.py",)
                if settings.hybrid or settings.moe
                else ()
            ),
            "components/text_allocations.py",
            "inputs/text/preparation.py",
            "initialization",
            source_directory(family),
            "models/decoder",
            "lora",
            *sources,
        ),
        providers=(
            "mlops",
            *(
                ("fla", "flash_attn_interface", "flash_attn_3", "flash_attn_config")
                if settings.hybrid or settings.moe
                else ()
            ),
            "huggingface_hub",
            "httpx",
            "httpcore",
            "httpx2",
            "httpcore2",
            *((*PROVIDERS, "moonep") if settings.moe else ()),
            *providers,
        ),
    )
    registry.add_preparation(
        PreparationComponent(
            preset,
            partial(preparation.defaults, preset=preset),
            preparation.buffers,
            preparation.representative,
        ),
        source=source,
    )
    registry.add_model(
        ModelComponent(
            f"localmotion/{family}@1",
            settings,
            partial(_create_training_decoder, create),
            preparation.schema,
            logical_settings=_logical_settings if settings.moe else None,
            capabilities=capabilities
            if capabilities is not None
            else ("target_logprobs",)
            + (("router_statistics",) if settings.moe else ()),
            input_adapter=input_adapter,
            process_messages=messages.process if messages else None,
            message_workspace_bytes=messages.WORKSPACE if messages else 0,
            preparation=preset,
            configure=configure or partial(training_options.configure, label=family),
            layout_implementation=expert_parallel.layout_implementation
            if settings.moe
            else None,
            build=build,
            capture_context=capture_context,
            gradient_destination_rules=gradient_destinations
            or (gradient_destination_rules if settings.moe else None),
            initialization=initialization,
            temporary_initialization=initialization,
            parameter_dtypes=family_definition(family).parameter_dtypes,
            frozen_submodules=("visual",)
            if issubclass(settings, configuration.ImageSettings)
            else (),
        ),
        source=source,
    )
