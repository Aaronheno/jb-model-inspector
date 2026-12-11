package io.github.aaronheno.onnxviewer.core;

import static io.github.aaronheno.onnxviewer.core.ModelInfo.bytes;
import static io.github.aaronheno.onnxviewer.core.ModelInfo.count;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Reads a TensorFlow Lite model with {@link FlatBuffers}. Table layouts follow the TFLite schema.fbs (schema
 * version 3) as shipped in TensorFlow 2.22.0; field numbers were checked against that release's generated
 * tensorflow/lite/python/schema_py_generated.py. Buffer contents are never read, only their lengths.
 */
public final class TfliteParser {
  private static final String[] TYPES = {"FLOAT32", "FLOAT16", "INT32", "UINT8", "INT64", "STRING", "BOOL", "INT16",
      "COMPLEX64", "INT8", "FLOAT64", "COMPLEX128", "UINT64", "RESOURCE", "VARIANT", "UINT32", "UINT16", "INT4",
      "BFLOAT16", "INT2", "UINT4", "FLOAT8_E4M3FN", "FLOAT8_E5M2"};
  private static final Map<Integer, String> OPS = loadOps();
  private static final int NAME = 1024;
  private static final int CUSTOM = 32;
  private static final String[] TENSOR_PAST_ROWS = {"(past the first " + count(ModelInfo.MAX_ROWS) + " tensors)", "", "", ""};

  private final FlatBuffers fb;
  private final ModelInfo info;
  private final ModelInfo.Table io;
  private final ModelInfo.Table opTypes;
  private final ModelInfo.Table ops;
  private final ModelInfo.Table tensors;

  private long version = -1;
  private String description = "";
  private int subgraphs;
  private long opCount;
  private long tensorCount;
  private int bufferCount;
  private long params;
  private long weightBytes;
  private final Map<String, Long> opCounts = new LinkedHashMap<>();
  private final Map<String, String> metadata = new LinkedHashMap<>();
  private final Set<String> externalFiles = new LinkedHashSet<>();

  private TfliteParser(ByteInput in, ModelInfo info) {
    this.fb = new FlatBuffers(in);
    this.info = info;
    io = info.table("Inputs/Outputs", "Inputs and outputs", "Kind", "Subgraph", "Name", "Type", "Shape", "Quantization");
    opTypes = info.table("Operators", "Op types", "Op type", "Count");
    ops = info.table("Operators", "Operators", "Subgraph", "#", "Op type", "Inputs", "Outputs");
    tensors = info.table("Tensors", "Tensors", "Subgraph", "#", "Name", "Type", "Shape", "Buffer", "Bytes", "Quantization");
  }

  public static void parse(ByteInput in, ModelInfo info) {
    TfliteParser p = new TfliteParser(in, info);
    try {
      p.model();
    } finally {
      p.finish();
    }
  }

  private void model() {
    ByteInput in = fb.in;
    if (in.size() < 8) throw new FormatException(0, "the file is too small to be a TFLite model");
    String id = new String(in.bytes(4, 4), StandardCharsets.ISO_8859_1);
    if (!id.equals("TFL3")) throw new FormatException(4, "file identifier is \"" + id.replaceAll("\\p{Cntrl}", "?") + "\", expected \"TFL3\"");
    long m = fb.root();
    version = fb.u32(m, 0, 0);
    description = fb.string(m, 3, NAME);

    long codes = fb.ref(m, 1);
    String[] opNames = new String[fb.length(codes, 4)];
    // a real model lists each op type once; past MAX_ROWS one shared name stands in, so millions of entries
    // pointing at one code table cannot fill the heap with copies of its name
    int named = Math.min(opNames.length, ModelInfo.MAX_ROWS);
    java.util.Arrays.fill(opNames, named, opNames.length, "(past the first " + count(ModelInfo.MAX_ROWS) + " op codes)");
    for (int k = 0; k < named; k++) {
      long oc = fb.element(codes, k);
      // the real code is the larger of deprecated_builtin_code (int8, field 0) and builtin_code (int32, field 3)
      int code = Math.max((byte) fb.u8(oc, 0, 0), fb.i32(oc, 3, 0));
      opNames[k] = code == CUSTOM ? "CUSTOM: " + fb.string(oc, 1, NAME)
          : OPS.getOrDefault(code, "unknown builtin " + code);
    }

    long buffers = fb.ref(m, 4);
    long[] bufferSize = new long[fb.length(buffers, 4)];
    bufferCount = bufferSize.length;
    for (int k = 0; k < bufferSize.length; k++) {
      long b = fb.element(buffers, k);
      long data = fb.ref(b, 0);
      // models over 2 GB keep data after the FlatBuffer and record its size in field 2 instead of a data vector
      bufferSize[k] = data >= 0 ? fb.length(data, 1) : fb.i64(b, 2, 0);
      weightBytes += bufferSize[k];
    }

    Map<Long, Long> externalLength = externalBuffers(m);

    long md = fb.ref(m, 6);
    int mdCount = fb.length(md, 4);
    for (int k = 0; k < mdCount; k++) {
      long e = fb.element(md, k);
      String name = fb.string(e, 0, NAME);
      long buf = fb.u32(e, 1, 0);
      String value = buf < bufferSize.length ? bytes(bufferSize[(int) buf]) : "missing buffer " + buf;
      if (name.equals("min_runtime_version") && buf < bufferSize.length) value = bufferText(buffers, (int) buf);
      if (metadata.size() < ModelInfo.MAX_ROWS) metadata.put(name, value); // capped like table rows: each is an overview row
    }

    // shortcut: signature_defs and operator builtin_options are not read, add them if users ask for them
    long sgs = fb.ref(m, 2);
    subgraphs = fb.length(sgs, 4);
    for (int s = 0; s < subgraphs; s++) subgraph(s, fb.element(sgs, s), opNames, bufferSize, externalLength);
  }

  /** Model.external_buffers (field 9): id to length, and the file of each group (field 8). */
  private Map<Long, Long> externalBuffers(long m) {
    Map<Long, Long> lengths = new HashMap<>();
    long groups = fb.ref(m, 8);
    // names past MAX_ROWS are not read (those groups show as "group N"): each entry may point at one long name
    String[] groupNames = new String[Math.min(fb.length(groups, 4), ModelInfo.MAX_ROWS)];
    for (int k = 0; k < groupNames.length; k++) groupNames[k] = fb.string(fb.element(groups, k), 0, NAME);
    long ext = fb.ref(m, 9);
    int n = fb.length(ext, 4);
    for (int k = 0; k < n; k++) {
      long e = fb.element(ext, k);
      // shortcut: tensors in external buffers past the first MAX_ROWS ids count no parameters, raise it if real models get there
      if (lengths.size() < ModelInfo.MAX_ROWS) lengths.put(fb.u32(e, 0, 0), fb.i64(e, 3, 0));
      long group = fb.u32(e, 1, 0);
      if (externalFiles.size() < ModelInfo.MAX_ROWS) externalFiles.add(group < groupNames.length ? groupNames[(int) group] : "group " + group);
    }
    return lengths;
  }

  private String bufferText(long buffers, int index) {
    long data = fb.ref(fb.element(buffers, index), 0);
    if (data < 0) return "";
    String s = fb.string(data, 32);
    int nul = s.indexOf('\0');
    return nul >= 0 ? s.substring(0, nul) : s;
  }

  private void subgraph(int s, long sg, String[] opNames, long[] bufferSize, Map<Long, Long> externalLength) {
    String name = fb.string(sg, 4, NAME);
    String label = name.isEmpty() ? Integer.toString(s) : s + " " + name;

    long tv = fb.ref(sg, 0);
    int nt = fb.length(tv, 4);
    String[][] tensorText = new String[nt][];
    for (int t = 0; t < nt; t++) {
      long tensor = fb.element(tv, t);
      int[] shape = fb.ints(tensor, 0);
      int[] signature = fb.ints(tensor, 7);
      int type = fb.u8(tensor, 1, 0);
      long buffer = fb.u32(tensor, 2, 0);
      String tname = fb.string(tensor, 3, NAME);
      String quant = quantization(fb.ref(tensor, 4));
      long size = buffer > 0 && buffer < bufferSize.length ? bufferSize[(int) buffer] : 0;
      if (size == 0) size = externalLength.getOrDefault(fb.u32(tensor, 10, 0), 0L);
      Long elements = ModelInfo.elements(java.util.Arrays.stream(shape).asLongStream().toArray());
      if (size > 0 && elements != null) params += elements;
      String typeName = type < TYPES.length ? TYPES[type] : "type " + type;
      String shapeText = shape(signature.length == shape.length ? signature : shape);
      tensors.row((long) s, (long) t, tname, typeName, shapeText, buffer, size, quant);
      // past MAX_ROWS one shared entry stands in: every tensor offset may point at one table with a long name
      tensorText[t] = t < ModelInfo.MAX_ROWS ? new String[] {tname, typeName, shapeText, quant} : TENSOR_PAST_ROWS;
      tensorCount++;
    }

    for (int idx : fb.ints(sg, 1)) io.row("input", label, nameOf(tensorText, idx), part(tensorText, idx, 1), part(tensorText, idx, 2), part(tensorText, idx, 3));
    for (int idx : fb.ints(sg, 2)) io.row("output", label, nameOf(tensorText, idx), part(tensorText, idx, 1), part(tensorText, idx, 2), part(tensorText, idx, 3));

    long ov = fb.ref(sg, 3);
    int no = fb.length(ov, 4);
    for (int o = 0; o < no; o++) {
      long op = fb.element(ov, o);
      long code = fb.u32(op, 0, 0);
      String opName = code < opNames.length ? opNames[(int) code] : "invalid opcode index " + code;
      // past the row limit further distinct op types are pooled, so a file of unique indices cannot fill the heap
      boolean pooled = opCounts.size() >= ModelInfo.MAX_ROWS - 1 && !opCounts.containsKey(opName);
      opCounts.merge(pooled ? "(other op types)" : opName, 1L, Long::sum);
      ops.row((long) s, (long) o, opName, names(tensorText, fb.ints(op, 1)), names(tensorText, fb.ints(op, 2)));
      opCount++;
    }
  }

  private static String nameOf(String[][] tensorText, int idx) {
    if (idx == -1) return "-"; // optional input left out
    return idx >= 0 && idx < tensorText.length ? tensorText[idx][0] : "invalid tensor " + idx;
  }

  private static String part(String[][] tensorText, int idx, int k) {
    return idx >= 0 && idx < tensorText.length ? tensorText[idx][k] : "";
  }

  private String names(String[][] tensorText, int[] indices) {
    TextList list = new TextList(64);
    for (int idx : indices) {
      String name = nameOf(tensorText, idx);
      // copied into this cell: every op may list the same long-named tensor, so the copy is charged, not just the index
      if (!list.full()) fb.charge(-1, name.length());
      list.add(name);
    }
    return list.toString();
  }

  private static String shape(int[] dims) {
    TextList list = new TextList(64);
    for (int d : dims) list.add(d < 0 ? "?" : Integer.toString(d));
    return "[" + list + "]";
  }

  /** Reads only the first scale and zero point; per-channel vectors are counted, not loaded. */
  private String quantization(long q) {
    if (q < 0) return "";
    long scales = fb.ref(q, 2);
    int ns = fb.length(scales, 4);
    if (ns == 0) return "";
    long zeros = fb.ref(q, 3);
    long zero = fb.length(zeros, 8) > 0 ? fb.in.i64(zeros + 4) : 0;
    String first = Float.toString(fb.in.f32(scales + 4));
    if (ns == 1) return "scale " + first + ", zero point " + zero;
    return "per-channel x" + ns + " (axis " + fb.i32(q, 6, 0) + "), first scale " + first + ", zero point " + zero;
  }

  private void finish() {
    Map<String, String> o = info.overview;
    if (version >= 0) o.put("Schema version", Long.toString(version));
    if (!description.isEmpty()) o.put("Description", description);
    o.put("Subgraphs", count(subgraphs));
    o.put("Operators", count(opCount));
    o.put("Tensors", count(tensorCount));
    o.put("Buffers", count(bufferCount));
    o.put("Parameters (estimate)", count(params));
    o.put("Weight data", bytes(weightBytes));
    metadata.forEach((k, v) -> o.put("Metadata: " + k, v));
    opCounts.forEach(opTypes::row);
    info.notes.add("The parameter estimate adds up the element counts of tensors that have data in a buffer.");
    if (!externalFiles.isEmpty()) {
      TextList files = new TextList(16); // one header line: a file per buffer would otherwise make it megabytes long
      externalFiles.forEach(files::add);
      info.notes.add("Some weights are stored in external files, which are not read: " + files);
    }
    info.summary = "TFLite" + (version < 0 ? "" : " · schema v" + version) + " · " + count(subgraphs) + " subgraph"
        + (subgraphs == 1 ? "" : "s") + " · " + count(opCount) + " operators · ~" + count(params) + " parameters ("
        + bytes(weightBytes) + " of buffers)";
  }

  private static Map<Integer, String> loadOps() {
    Map<Integer, String> ops = new HashMap<>();
    try (BufferedReader r = new BufferedReader(new InputStreamReader(
        Objects.requireNonNull(TfliteParser.class.getResourceAsStream("/tflite-builtin-ops.tsv")), StandardCharsets.UTF_8))) {
      for (String line; (line = r.readLine()) != null; ) {
        if (line.isBlank() || line.startsWith("#")) continue;
        String[] f = line.split("\t");
        ops.put(Integer.parseInt(f[0]), f[1]);
      }
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    return ops;
  }
}
