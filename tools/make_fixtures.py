"""Writes the test fixtures with the real libraries, plus the TFLite operator-name table.

Run from the project root:
    uv run --python 3.12 --with onnx --with tensorflow python tools/make_fixtures.py

Outputs:
    src/test/resources/fixtures/*.onnx, *.tflite, *.keras  (small real model files)
    src/test/resources/fixtures/*.expected.tsv              (what the real libraries report, for cross-checks)
    src/main/resources/tflite-builtin-ops.tsv               (BuiltinOperator code -> name, from TF's generated schema)
"""
import os
import pathlib
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIX = ROOT / "src" / "test" / "resources" / "fixtures"
FIX.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)


def onnx_model():
    w1 = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
    b1 = rng.standard_normal(4).astype(np.float32)
    w2 = rng.standard_normal((2, 4)).astype(np.float32)
    b2 = rng.standard_normal(2).astype(np.float32)
    inits = [
        # float_data (packed repeated floats) rather than raw_data, to cover both encodings
        helper.make_tensor("conv.weight", TensorProto.FLOAT, w1.shape, w1.flatten().tolist(), raw=False),
        numpy_helper.from_array(b1, "conv.bias"),
        numpy_helper.from_array(w2, "fc.weight"),
        numpy_helper.from_array(b2, "fc.bias"),
    ]
    nodes = [
        helper.make_node("Conv", ["image", "conv.weight", "conv.bias"], ["c"], name="conv",
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("Relu", ["c"], ["r"], name="relu"),
        helper.make_node("GlobalAveragePool", ["r"], ["p"], name="pool"),
        helper.make_node("Flatten", ["p"], ["f"], name="flatten", axis=1),
        helper.make_node("Gemm", ["f", "fc.weight", "fc.bias"], ["logits"], name="fc", alpha=1.0, transB=1),
        helper.make_node("Softmax", ["logits"], ["probs"], name="softmax", axis=1),
        helper.make_node("Relu", ["logits"], ["aux"], name="relu_aux"),
    ]
    graph = helper.make_graph(
        nodes, "tiny_cnn",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["N", 3, 8, 8])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["N", 2]),
         helper.make_tensor_value_info("aux", TensorProto.FLOAT, [None, 2])],
        initializer=inits,
    )
    model = helper.make_model(
        graph, producer_name="make_fixtures", producer_version="1.0", doc_string="Tiny CNN for tests",
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)],
    )
    model.model_version = 7
    helper.set_model_props(model, {"author": "fixture", "license": "MIT"})
    onnx.checker.check_model(model)
    return model


def write_onnx():
    model = onnx_model()
    onnx.save_model(model, FIX / "tiny.onnx")
    ext = onnx_model()
    onnx.save_model(ext, FIX / "external.onnx", save_as_external_data=True, all_tensors_to_one_file=True,
                    location="external.onnx.data", size_threshold=0)
    loaded = onnx.load(FIX / "tiny.onnx", load_external_data=False)
    params = sum(int(np.prod(t.dims)) for t in loaded.graph.initializer)
    with open(FIX / "tiny.onnx.expected.tsv", "w", newline="\n") as f:
        f.write(f"ir_version\t{loaded.ir_version}\n")
        f.write(f"nodes\t{len(loaded.graph.node)}\n")
        f.write(f"params\t{params}\n")
        for n in loaded.graph.node:
            f.write(f"op\t{n.op_type}\n")


def write_keras():
    import keras
    inp = keras.Input(shape=(28, 28, 1), name="image")
    x = keras.layers.Conv2D(8, 3, activation="relu", name="conv")(inp)
    x = keras.layers.MaxPooling2D(2, name="pool")(x)
    x = keras.layers.Flatten(name="flatten")(x)
    x = keras.layers.Dropout(0.25, name="dropout")(x)
    out = keras.layers.Dense(10, activation="softmax", name="probs")(x)
    model = keras.Model(inp, out, name="tiny_functional")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    model.save(FIX / "tiny.keras")

    seq = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(16, activation="relu"),
                            keras.layers.Dense(1)], name="tiny_sequential")
    seq.save(FIX / "seq.keras")
    with open(FIX / "tiny.keras.expected.tsv", "w", newline="\n") as f:
        f.write(f"keras_version\t{keras.__version__}\n")
        for layer in model.layers:
            f.write(f"layer\t{layer.__class__.__name__}\t{layer.name}\n")


def write_tflite():
    import tensorflow as tf
    tf.random.set_seed(7)

    class Tiny(tf.Module):
        def __init__(self):
            super().__init__()
            self.w = tf.Variable(tf.random.normal([3, 3, 1, 4]), name="conv_w")
            self.d = tf.Variable(tf.random.normal([4, 10]), name="dense_w")

        @tf.function(input_signature=[tf.TensorSpec([None, 8, 8, 1], tf.float32, name="image")])
        def __call__(self, x):
            y = tf.nn.relu(tf.nn.conv2d(x, self.w, 1, "SAME"))
            y = tf.reduce_mean(y, axis=[1, 2])
            return {"probs": tf.nn.softmax(tf.matmul(y, self.d))}

    m = Tiny()
    fn = m.__call__.get_concrete_function()

    conv = tf.lite.TFLiteConverter.from_concrete_functions([fn], m)
    (FIX / "tiny.tflite").write_bytes(conv.convert())

    def rep():
        for _ in range(8):
            yield [rng.standard_normal((1, 8, 8, 1)).astype(np.float32)]

    q = tf.lite.TFLiteConverter.from_concrete_functions([fn], m)
    q.optimizations = [tf.lite.Optimize.DEFAULT]
    q.representative_dataset = rep
    q.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    q.inference_input_type = tf.int8
    q.inference_output_type = tf.int8
    (FIX / "quant.tflite").write_bytes(q.convert())

    schema = op_schema()
    for name in ("tiny", "quant"):
        it = tf.lite.Interpreter(model_path=str(FIX / f"{name}.tflite"))
        # the same estimate the viewer makes, computed with TF's own generated FlatBuffers reader
        m = schema.Model.GetRootAsModel((FIX / f"{name}.tflite").read_bytes(), 0)
        sizes = [m.Buffers(i).DataLength() for i in range(m.BuffersLength())]
        params = 0
        for s in range(m.SubgraphsLength()):
            sg = m.Subgraphs(s)
            for t in range(sg.TensorsLength()):
                tensor = sg.Tensors(t)
                if 0 < tensor.Buffer() < len(sizes) and sizes[tensor.Buffer()] > 0:
                    params += int(np.prod([tensor.Shape(k) for k in range(tensor.ShapeLength())]))
        with open(FIX / f"{name}.tflite.expected.tsv", "w", newline="\n") as f:
            f.write(f"tf_version\t{tf.__version__}\n")
            f.write(f"params\t{params}\n")
            f.write(f"buffer_bytes\t{sum(sizes)}\n")
            for d in it.get_input_details():
                f.write(f"input\t{d['name']}\t{list(map(int, d['shape_signature']))}\n")
            for d in it.get_output_details():
                f.write(f"output\t{d['name']}\t{list(map(int, d['shape_signature']))}\n")
            for op in it._get_ops_details():
                f.write(f"op\t{op['op_name']}\n")
            for d in it.get_tensor_details():
                s, z = d["quantization"]
                f.write(f"tensor\t{d['index']}\t{d['name']}\t{s!r}\t{z}\n")


def op_schema():
    try:
        from tensorflow.lite.python import schema_py_generated as schema
    except ImportError:
        from tensorflow.compiler.mlir.lite.schema import schema_py_generated as schema
    return schema


def write_op_table():
    schema = op_schema()
    import tensorflow as tf
    ops = sorted((v, k) for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_") and isinstance(v, int))
    out = ROOT / "src" / "main" / "resources" / "tflite-builtin-ops.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="\n") as f:
        f.write(f"# BuiltinOperator codes from TensorFlow {tf.__version__} schema_py_generated.BuiltinOperator (Apache-2.0)\n")
        for code, name in ops:
            f.write(f"{code}\t{name}\n")


if __name__ == "__main__":
    write_onnx()
    write_keras()
    write_tflite()
    write_op_table()
    print("fixtures written to", FIX, file=sys.stderr)
