# Migrate model conversion Agents

Model conversion and inference use independent packages. Choose a conversion Template
for the source model and target runtime, then load the resulting artifact with the
appropriate inference Template. Conversion is not part of a repeated inference loop.

- Select the format and backend extra using `sinapsis-convert formats`.
- Use the configuration for the selected conversion Template in the package's
  `configs/` directory. Set the model path, output path and conversion options.
- Chain artifact-producing Templates through FilePackets and explicit file indices
  where supported; retain the artifact and matching tokenizer or model metadata.
- Run the Agent with `sinx local jobs run path/to/agent.yaml`.
- Check the resulting model's input and output signatures and validate numerical
  agreement or model quality with the corresponding runtime before deployment.

See the [package README](README.md) for installation, Templates, supported
conversion routes and examples, and the [model test matrix](MODEL_TEST_MATRIX.md)
for reproducible model validation workloads.
