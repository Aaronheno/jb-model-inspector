# ONNX & TFLite Model Viewer

A plugin for JetBrains IDEs that opens machine-learning model files as a read-only summary, so you can check a model's inputs, outputs, operators and size without leaving the editor or running Python.

- ONNX (`.onnx`): IR version, opset imports, producer, doc string and metadata. Graph inputs and outputs with element type and shape (symbolic dimensions by name). The nodes with their inputs, outputs and attributes, with a count per op type. Initializers with type, shape, element count and size, and the total parameter count. Models with external data files are recognised and the files are named.
- TensorFlow Lite (`.tflite`): schema version and description, subgraphs, tensors with type, shape and quantization scale and zero point, operators by builtin name, inputs and outputs, and a parameter estimate from the buffer sizes.
- Keras 3 (`.keras`): metadata, model class, optimizer and loss, and the layer list with key settings such as units, filters and activation, with input and output shapes where the file records them.
- Tables can be sorted by clicking a column header and narrowed with the filter field.
- Files on the local disk are read in place, at any size, without loading the weights into memory. A file that is not on the local disk, such as a model inside a `.zip` or `.jar` archive, is read into memory whole and refused if it is larger than 256 MB. Damaged or truncated files show what could be read and where reading stopped.
- The time and memory a hostile or damaged file can cost grow at most in proportion to its size (for a `.keras` file, its size plus that of its unpacked JSON entries, each limited to 64 MB). Closing the tab stops reading the file.

## What it does not do

- It does not edit files, draw graph diagrams or read tensor values.
- It does not read the HDF5 weights inside `.keras` files, or legacy Keras `.h5` files.
- It does not show TFLite operator options or signatures.
- ONNX control-flow subgraphs are summarised by node count. External weight files are not read.
- In very large models the tables stop at 200,000 rows, and long input, output and attribute lists are shortened.

## Install

In the IDE: **Settings | Plugins | Marketplace**, search for "ONNX & TFLite Model Viewer" and press Install. The plugin's page is on the [JetBrains Marketplace](https://plugins.jetbrains.com/plugin/37273-onnx--tflite-model-viewer). To use your own build instead, build the zip (below) and use **Settings | Plugins | gear icon | Install Plugin from Disk** with the file from `build/distributions`.

## Build

Needs JDK 21.

```
./gradlew buildPlugin
```

The plugin archive is written to `build/distributions`.

## Licence

MIT. See `LICENSE` and `NOTICE`.
