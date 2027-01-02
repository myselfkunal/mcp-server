# Model lifecycle: train, register, inspect

How a trained model gets into the Model Registry and back out again.

## The workflow

```
fine_tune(...)                      # train; the job writes the model to remote storage
wait_for_training(name)             # wait for completion
register_model(..., confirmed=False) # preview: check creates_model
register_model(..., confirmed=True)  # register
get_model_version(name, version)     # artifact URI/format/storage for serving
```

The hub module does not import the trainer module, so `--clients hub` loads
standalone. The trainer does not expose where a job wrote its model, so the
`uri` is passed explicitly.

## Registering

`register_model` records where a model already lives. It does not upload
anything, and there is no artifact upload tool.

`uri` must use one of these schemes: `s3`, `gs`, `oci`, `hf`, `pvc`, `https`.
Anything else is rejected, including `file://`, which would point at the
registry server's own filesystem rather than at model storage.

Storage parameters are *names*, not credentials: `storage_key` is a Kubernetes
Secret name, `service_account_name` is a ServiceAccount name, `storage_path` is
a path within the bucket. No tool accepts a raw access key.

`author` and `owner` are not parameters. They come from the server's
configured author, so an agent cannot attribute a registration to someone else.

## Ownership

Non-admin personas can only mutate models that MCP created. A model counts as
MCP-owned when it carries the marker, or any of its versions carries it, or it
has no versions and its owner matches the configured author.

The marker on a version is the authoritative one, because it is written
atomically when the version is created. The marker on the registered model is a
best-effort fast path; if writing it fails, ownership is unaffected.

Editing a version needs the marker on that version. Owning the model is not
enough, because another client can add its own versions to it.

`platform-admin` bypasses the check.

## Versions

`list_model_versions` and `list_registered_models` are bounded. Check
`truncated` in the response and raise `limit` if you need more.

`compare_model_versions` compares 2 to 5 versions of **one** model. Comparing
across different models is not supported.

## Configuration

| Variable | Required | Notes |
|----------|----------|-------|
| `KUBEFLOW_MCP_HUB_URL` | yes, when hub is enabled | Scheme decides TLS |
| `KUBEFLOW_MCP_HUB_AUTHOR` | yes, when hub is enabled | Identifies this deployment |
| `KUBEFLOW_MCP_HUB_PORT` | no | Inferred from scheme |
| `KUBEFLOW_MCP_HUB_TOKEN` | no | Falls back to the in-cluster service-account token |
| `KUBEFLOW_MCP_HUB_CUSTOM_CA` | no | Path to a PEM CA bundle |

`author` has no default on purpose. A shared default would make separate
deployments write the same owner string, and the zero-versions ownership clause
would then match another server's models.
