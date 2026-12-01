"""Refine portable text setup using metadata, before acquiring any workers."""

from dataclasses import replace


def resolve(
    service,
    request,
    *,
    model=None,
    defaults_from_model=None,
):
    request = dict(request)
    preview = service.describe_training(**request).result()
    if model is not None and preview.config.model.name != model:
        raise ValueError(f"this application requires the model {model}")
    defaults = dict(request["objective"].defaults)
    for name, path in (defaults_from_model or {}).items():
        value = preview.config.model.config
        for key in path:
            value = value[key]
        defaults[name] = value
    if defaults != request["objective"].defaults:
        request["objective"] = replace(request["objective"], defaults=defaults)
        # Retain the content pin rather than rereading checkpoint payloads.
        request["model"] = preview.config.model
        preview = service.describe_training(**request).result()
    return preview
