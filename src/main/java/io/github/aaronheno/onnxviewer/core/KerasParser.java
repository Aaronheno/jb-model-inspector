package io.github.aaronheno.onnxviewer.core;

import static io.github.aaronheno.onnxviewer.core.ModelInfo.bytes;
import static io.github.aaronheno.onnxviewer.core.ModelInfo.count;

import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads a Keras 3 ".keras" archive: a zip holding metadata.json, config.json and model.weights.h5 (layout as
 * written by keras.saving.save_model in Keras 3.x). Only the two JSON files are read; the HDF5 weights are
 * listed with their size and not opened.
 */
public final class KerasParser {
  private static final int MAX_JSON = 64 << 20;
  private static final int MAX_NESTING = 16;
  private static final int MAX_TEXT = 1024;
  private static final String[] KEY_CONFIG = {"units", "filters", "kernel_size", "strides", "pool_size", "padding",
      "activation", "rate", "axis", "input_dim", "output_dim", "num_heads", "key_dim", "return_sequences",
      "target_shape", "batch_shape", "batch_input_shape"};

  private final ByteInput in;
  private final ModelInfo info;
  private final ModelInfo.Table io;
  private final ModelInfo.Table classes;
  private final ModelInfo.Table layers;
  private final ModelInfo.Table files;
  private final Map<String, Long> classCounts = new LinkedHashMap<>();
  private long layerCount;
  private String lastTopLayer;
  private long textLeft; // characters the layer rows may still hold, set from config.json's size

  private KerasParser(ByteInput in, ModelInfo info) {
    this.in = in;
    this.info = info;
    io = info.table("Inputs/Outputs", "Inputs and outputs", "Kind", "Name", "Type", "Shape");
    classes = info.table("Layers", "Layer types", "Class", "Count");
    layers = info.table("Layers", "Layers", "#", "Name", "Class", "Key config", "Input shape", "Output shape");
    files = info.table("Files", "Archive entries", "Name", "Size", "Compressed", "Method");
  }

  public static void parse(ByteInput in, ModelInfo info) {
    KerasParser p = new KerasParser(in, info);
    try {
      p.archive();
    } finally {
      p.finish();
    }
  }

  private void archive() {
    List<ZipReader.Entry> entries = ZipReader.entries(in);
    ZipReader.Entry meta = null;
    ZipReader.Entry config = null;
    for (ZipReader.Entry e : entries) {
      files.row(e.name(), e.size(), e.compressedSize(), e.method() == 0 ? "stored" : e.method() == 8 ? "deflated" : "method " + e.method());
      if (e.name().equals("metadata.json")) meta = e;
      if (e.name().equals("config.json")) config = e;
      // each note is a header label; an archive of thousands of .h5 entries must not stall the UI (they stay in the table)
      if (e.name().endsWith(".h5") && info.notes.size() < 3) info.notes.add(e.name() + " (" + bytes(e.size()) + ") holds the weights in HDF5 format; weights are not inspected.");
    }
    if (meta != null && json(meta) instanceof Map<?, ?> m) {
      m.forEach((k, v) -> {
        String key = text(k).replace('_', ' ');
        info.overview.put(key.isEmpty() ? key : Character.toUpperCase(key.charAt(0)) + key.substring(1), text(v));
      });
    }
    if (config == null) throw new FormatException(-1, "config.json not found: this zip is not a Keras 3 model archive");
    if (!(json(config) instanceof Map<?, ?> root)) throw new FormatException(-1, "config.json is not a JSON object");
    // nested layers repeat their parent's name, so row text can outgrow the JSON; an honest config stays far below 2x
    textLeft = 2 * config.size() + (1 << 20);
    model(root);
  }

  private Object json(ZipReader.Entry e) {
    return Json.parse(new String(ZipReader.read(in, e, MAX_JSON), StandardCharsets.UTF_8), e.name(), in);
  }

  private void model(Map<?, ?> root) {
    Map<?, ?> cfg = map(root.get("config"));
    info.overview.put("Model class", text(root.get("class_name")));
    if (cfg.get("name") != null) info.overview.put("Model name", text(cfg.get("name")));
    Map<?, ?> compile = map(root.get("compile_config"));
    Object optimizer = compile.get("optimizer");
    if (optimizer != null) info.overview.put("Optimizer", optimizer instanceof Map<?, ?> o ? text(o.get("class_name")) : text(optimizer));
    if (compile.get("loss") != null) info.overview.put("Loss", text(compile.get("loss")));

    layers(cfg, "", 0);

    Object outs = cfg.get("output_layers");
    if (outs != null) outputs(outs, 0);
    else if (lastTopLayer != null) io.row("output", lastTopLayer, "", "");
  }

  private void layers(Map<?, ?> cfg, String prefix, int depth) {
    if (depth > MAX_NESTING) throw new FormatException(-1, "config.json: models nested more than " + MAX_NESTING + " levels deep");
    List<?> list = cfg.get("layers") instanceof List<?> l ? l : List.of();
    // Functional configs record each layer's inbound tensors with their shapes: the producers' output shapes.
    Map<String, String> outputShapes = new HashMap<>();
    for (Object layer : list) kerasTensors(map(layer).get("inbound_nodes"), outputShapes, 0);
    for (Object item : list) {
      Map<?, ?> layer = map(item);
      Map<?, ?> lc = map(layer.get("config"));
      String cls = text(layer.get("class_name"));
      String bare = text(lc.get("name") != null ? lc.get("name") : layer.get("name"));
      String name = cut(prefix + bare);
      TextList key = new TextList(16);
      for (String k : KEY_CONFIG) {
        Object v = lc.get(k);
        if (v == null) continue;
        key.add(k + "=" + (k.endsWith("shape") ? shape(v) : v instanceof Map<?, ?> m ? text(m.get("class_name")) : text(v)));
      }
      Object inputShape = map(layer.get("build_config")).get("input_shape");
      String[] cells = {name, cls, key.toString(), inputShape == null ? "" : shape(inputShape), outputShapes.getOrDefault(bare, "")};
      for (String c : cells) textLeft -= c.length();
      if (textLeft < 0) throw new FormatException(-1, "config.json: the layer list would hold far more text than the file (corrupt or hostile file)");
      layers.row(layerCount++, cells[0], cells[1], cells[2], cells[3], cells[4]);
      classCounts.merge(cls, 1L, Long::sum);
      if (depth == 0) {
        lastTopLayer = name;
        if (cls.equals("InputLayer")) {
          Object s = lc.get("batch_shape") != null ? lc.get("batch_shape") : lc.get("batch_input_shape");
          io.row("input", name, text(lc.get("dtype")), s == null ? "" : shape(s));
        }
      }
      if (lc.get("layers") instanceof List<?>) layers(lc, name + "/", depth + 1);
    }
  }

  private static void kerasTensors(Object node, Map<String, String> out, int depth) {
    if (depth > 64) return;
    if (node instanceof Map<?, ?> m) {
      if ("__keras_tensor__".equals(m.get("class_name"))) {
        Map<?, ?> c = map(m.get("config"));
        if (c.get("keras_history") instanceof List<?> h && !h.isEmpty() && h.get(0) instanceof String producer) {
          out.putIfAbsent(cut(producer), shape(c.get("shape"))); // cut like the layer names it is looked up by
        }
        return;
      }
      for (Object v : m.values()) kerasTensors(v, out, depth + 1);
    } else if (node instanceof List<?> l) {
      for (Object v : l) kerasTensors(v, out, depth + 1);
    }
  }

  /** output_layers is [name, node, tensor] or a nested list of those. */
  private void outputs(Object node, int depth) {
    if (depth > 64 || !(node instanceof List<?> l) || l.isEmpty()) return;
    if (l.get(0) instanceof String name) {
      io.row("output", cut(name), "", "");
      return;
    }
    for (Object v : l) outputs(v, depth + 1);
  }

  private static Map<?, ?> map(Object o) {
    return o instanceof Map<?, ?> m ? m : Map.of();
  }

  /** Python-style text, since that is how Keras users read these values. */
  static String text(Object v) {
    if (v == null) return "None";
    if (v instanceof Boolean b) return b ? "True" : "False";
    if (v instanceof List<?> l) {
      TextList t = new TextList(32);
      for (Object x : l) t.add(text(x));
      return cut("[" + t + "]");
    }
    if (v instanceof Map<?, ?> m) {
      // not m.toString(): that copies the whole subtree again at every nesting level before anything is cut
      TextList t = new TextList(32);
      m.forEach((k, x) -> t.add(cut(String.valueOf(k)) + "=" + text(x)));
      return cut("{" + t + "}");
    }
    return cut(v.toString());
  }

  /** A JSON string may be 64 MB long, far too long for one cell or the header. */
  private static String cut(String s) {
    if (s.length() <= MAX_TEXT) return s;
    int end = Character.isHighSurrogate(s.charAt(MAX_TEXT - 1)) ? MAX_TEXT - 1 : MAX_TEXT; // never half an emoji
    return s.substring(0, end) + "...";
  }

  private static String shape(Object v) {
    if (!(v instanceof List<?> l)) return text(v);
    TextList t = new TextList(64);
    for (Object x : l) t.add(text(x));
    return cut("(" + t + (l.size() == 1 ? ",)" : ")"));
  }

  private void finish() {
    classCounts.forEach(classes::row);
    info.overview.put("Layers", count(layerCount));
    info.summary = "Keras" + (info.overview.containsKey("Keras version") ? " " + info.overview.get("Keras version") : "")
        + " · " + info.overview.getOrDefault("Model class", "?") + " \"" + info.overview.getOrDefault("Model name", "") + "\" · "
        + count(layerCount) + " layers · weights not inspected";
  }
}
