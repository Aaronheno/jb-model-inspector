package io.github.aaronheno.onnxviewer.core;

import static io.github.aaronheno.onnxviewer.core.ModelInfo.bytes;
import static io.github.aaronheno.onnxviewer.core.ModelInfo.count;
import static io.github.aaronheno.onnxviewer.core.ModelInfo.num;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Reads an ONNX ModelProto with {@link ProtoReader}. Field numbers follow onnx/onnx.proto as of ONNX 1.23.2
 * (IR version 14); they have been stable since IR version 3. Tensor data (raw_data, float_data and so on) is
 * skipped by length: only names, types and dimensions are read.
 */
public final class OnnxParser {
  private static final String[] TYPES = {"UNDEFINED", "FLOAT", "UINT8", "INT8", "UINT16", "INT16", "INT32", "INT64",
      "STRING", "BOOL", "FLOAT16", "DOUBLE", "UINT32", "UINT64", "COMPLEX64", "COMPLEX128", "BFLOAT16",
      "FLOAT8E4M3FN", "FLOAT8E4M3FNUZ", "FLOAT8E5M2", "FLOAT8E5M2FNUZ", "UINT4", "INT4", "FLOAT4E2M1", "FLOAT8E8M0",
      "UINT2", "INT2", "FLOAT6E2M3", "FLOAT6E3M2"};
  /** Bits per element, by data type; 0 where the size varies (STRING) or is unknown. */
  private static final int[] BITS = {0, 32, 8, 8, 16, 16, 32, 64, 0, 8, 16, 64, 32, 64, 64, 128, 16, 8, 8, 8, 8, 4, 4,
      4, 8, 2, 2, 6, 6};
  private static final int NAME = 1024;
  private static final int TEXT = 16 * 1024;
  private static final int MAX_RANK = 64;
  private static final int MAX_TYPE_DEPTH = 32;

  private final ModelInfo info;
  private final ModelInfo.Table io;
  private final ModelInfo.Table opTypes;
  private final ModelInfo.Table nodes;
  private final ModelInfo.Table inits;

  private Long irVersion;
  private Long modelVersion;
  private String producer = "";
  private String producerVersion = "";
  private String domain = "";
  private String doc = "";
  private String graphName = "";
  private boolean graphSeen;
  private final List<String[]> opsets = new ArrayList<>();
  private final List<String[]> metadata = new ArrayList<>();
  private final List<String[]> inputs = new ArrayList<>();
  private final List<String[]> outputs = new ArrayList<>();
  private final Map<String, Long> opCounts = new LinkedHashMap<>();
  private final Set<String> initNames = new HashSet<>();
  private final Set<String> externalFiles = new LinkedHashSet<>();
  private long nodeCount;
  private long initCount;
  private long params;
  private long paramBytes;
  private long sparseCount;
  private long functionCount;
  private long subgraphNodes;

  private OnnxParser(ModelInfo info) {
    this.info = info;
    io = info.table("Inputs/Outputs", "Inputs and outputs", "Kind", "Name", "Type", "Shape");
    opTypes = info.table("Operators", "Op types", "Op type", "Count");
    nodes = info.table("Operators", "Nodes", "#", "Op type", "Name", "Inputs", "Outputs", "Attributes");
    inits = info.table("Initializers", "Initializers", "#", "Name", "Type", "Shape", "Elements", "Bytes", "Storage");
  }

  public static void parse(ByteInput in, ModelInfo info) {
    OnnxParser p = new OnnxParser(info);
    try {
      p.model(new ProtoReader(in, 0, in.size()));
    } finally {
      p.finish();
    }
  }

  private void model(ProtoReader r) {
    while (r.next()) {
      switch (r.field) {
        case 1 -> irVersion = r.int64();
        case 2 -> producer = r.string(NAME);
        case 3 -> producerVersion = r.string(NAME);
        case 4 -> domain = r.string(NAME);
        case 5 -> modelVersion = r.int64();
        case 6 -> doc = r.string(TEXT);
        case 7 -> graph(r.message());
        case 8 -> keep(opsets, opset(r.message()));
        case 14 -> keep(metadata, entry(r.message()));
        case 25 -> {
          functionCount++;
          r.skip();
        }
        default -> r.skip();
      }
    }
  }

  private void graph(ProtoReader r) {
    graphSeen = true;
    while (r.next()) {
      switch (r.field) {
        case 1 -> node(r.message());
        case 2 -> graphName = r.string(NAME);
        case 5 -> initializer(r.message());
        case 11 -> {
          if (!keep(inputs, valueInfo(r.message()))) io.dropped++;
        }
        case 12 -> {
          if (!keep(outputs, valueInfo(r.message()))) io.dropped++;
        }
        case 15 -> {
          // shortcut: sparse initializers are counted, not listed or added to parameters, read them if models use them
          sparseCount++;
          r.skip();
        }
        default -> r.skip();
      }
    }
  }

  private void node(ProtoReader r) {
    TextList ins = new TextList(64);
    TextList outs = new TextList(64);
    TextList attrs = new TextList(32);
    String name = "";
    String op = "";
    String dom = "";
    while (r.next()) {
      switch (r.field) {
        case 1 -> name(r, ins);
        case 2 -> name(r, outs);
        case 3 -> name = r.string(NAME);
        case 4 -> op = r.string(NAME);
        case 7 -> dom = r.string(NAME);
        case 5 -> {
          if (attrs.full()) {
            r.skip();
            attrs.add("");
          } else {
            attrs.add(attribute(r.message()));
          }
        }
        default -> r.skip();
      }
    }
    String type = dom.isEmpty() || dom.equals("ai.onnx") ? op : op + " (" + dom + ")";
    // past the row limit further distinct op types are pooled, so a file of unique names cannot fill the heap
    boolean pooled = opCounts.size() >= ModelInfo.MAX_ROWS - 1 && !opCounts.containsKey(type);
    opCounts.merge(pooled ? "(other op types)" : type, 1L, Long::sum);
    nodes.row(nodeCount++, type, name, ins.toString(), outs.toString(), attrs.toString());
  }

  private static void name(ProtoReader r, TextList list) {
    if (list.full()) {
      r.skip();
      list.add("");
    } else {
      String s = r.string(NAME);
      list.add(s.isEmpty() ? "-" : s); // an empty name marks an omitted optional input
    }
  }

  private String attribute(ProtoReader r) {
    String name = "?";
    String value = null;
    int type = 0;
    TextList list = new TextList(16);
    while (r.next()) {
      switch (r.field) {
        case 1 -> name = r.string(NAME);
        case 20 -> type = (int) r.int64();
        case 2 -> value = num(r.float32());
        case 3 -> value = Long.toString(r.int64());
        case 4 -> value = '"' + r.string(64) + '"';
        case 5 -> value = tensorText(tensor(r.message()));
        case 6 -> value = graphText(r.message());
        case 7 -> r.floats(f -> list.add(num((float) f)));
        case 8 -> r.varints(v -> list.add(Long.toString(v)));
        case 9 -> list.add('"' + r.string(64) + '"');
        case 10 -> list.add(tensorText(tensor(r.message())));
        case 11 -> list.add(graphText(r.message()));
        case 21 -> value = "@" + r.string(NAME);
        default -> r.skip();
      }
    }
    if (value == null) {
      // proto3 writers omit zero scalars, so fall back to the declared type
      value = !list.isEmpty() ? "[" + list + "]" : switch (type) {
        case 1 -> "0.0";
        case 2 -> "0";
        case 3 -> "\"\"";
        default -> "[]";
      };
    }
    return name + "=" + value;
  }

  /** Subgraphs (If/Loop/Scan bodies) are summarised by node count, without recursing into them. */
  private String graphText(ProtoReader r) {
    // shortcut: subgraph nodes are counted, not listed, add a nested node view if users ask for it
    long n = 0;
    while (r.next()) {
      if (r.field == 1) n++;
      r.skip();
    }
    subgraphNodes += n;
    return "graph(" + count(n) + " nodes)";
  }

  private record Tensor(String name, int type, long[] dims, long stringBytes, boolean external, String location,
                        Long externalLength) {}

  private Tensor tensor(ProtoReader r) {
    String name = "";
    int type = 0;
    long[] dims = new long[MAX_RANK];
    int[] rank = {0};
    long stringBytes = 0;
    boolean external = false;
    String location = null;
    Long length = null;
    while (r.next()) {
      switch (r.field) {
        case 1 -> r.varints(d -> {
          if (rank[0] == MAX_RANK) throw new FormatException(r.position(), "tensor has more than " + MAX_RANK + " dimensions");
          dims[rank[0]++] = d;
        });
        case 2 -> type = (int) r.int64();
        case 8 -> name = r.string(NAME);
        case 6 -> stringBytes += r.skipBytes();
        case 13 -> {
          String[] kv = entry(r.message());
          external = true;
          if (kv[0].equals("location")) location = kv[1];
          if (kv[0].equals("length")) length = parseLong(kv[1]);
        }
        case 14 -> external |= r.int64() == 1;
        default -> r.skip(); // raw_data and the typed *_data fields: skipped by length, never loaded
      }
    }
    return new Tensor(name, type, java.util.Arrays.copyOf(dims, rank[0]), stringBytes, external, location, length);
  }

  private static Long parseLong(String s) {
    try {
      return Long.parseLong(s.trim());
    } catch (NumberFormatException e) {
      return null;
    }
  }

  private void initializer(ProtoReader r) {
    Tensor t = tensor(r);
    Long elements = ModelInfo.elements(t.dims);
    Long size = byteSize(t, elements);
    if (elements != null) params += elements;
    if (size != null) paramBytes += size;
    String storage = "inline";
    if (t.external) {
      String file = t.location == null ? "(no location)" : t.location;
      if (externalFiles.size() < ModelInfo.MAX_ROWS) externalFiles.add(file);
      storage = "external: " + file;
    }
    // shortcut: past MAX_ROWS initializers, older-IR graph inputs that are initializers stay listed as inputs; raise it if real models get there
    if (initNames.size() < ModelInfo.MAX_ROWS) initNames.add(t.name);
    inits.row(initCount++, t.name, typeName(t.type), shapeText(t.dims), elements, size, storage);
  }

  private static Long byteSize(Tensor t, Long elements) {
    if (t.external && t.externalLength != null) return t.externalLength;
    if (t.type == 8) return t.stringBytes;
    int bits = t.type >= 0 && t.type < BITS.length ? BITS[t.type] : 0;
    if (elements == null || bits == 0 || elements > Long.MAX_VALUE / 128) return null;
    return (elements * bits + 7) / 8;
  }

  private static String tensorText(Tensor t) {
    return "tensor " + typeName(t.type) + shapeText(t.dims);
  }

  private static String shapeText(long[] dims) {
    TextList list = new TextList(MAX_RANK);
    for (long d : dims) list.add(Long.toString(d));
    return "[" + list + "]";
  }

  private static String typeName(long type) {
    return type >= 0 && type < TYPES.length ? TYPES[(int) type] : "type " + type;
  }

  /** {name, type, shape}. */
  private String[] valueInfo(ProtoReader r) {
    String name = "";
    String[] type = {"", ""};
    while (r.next()) {
      if (r.field == 1) name = r.string(NAME);
      else if (r.field == 2) type = type(r.message(), 0);
      else r.skip();
    }
    return new String[] {name, type[0], type[1]};
  }

  /** {type, shape}; the shape is empty for non-tensor types and for tensors of unknown rank. */
  private String[] type(ProtoReader r, int depth) {
    if (depth > MAX_TYPE_DEPTH) throw new FormatException(r.position(), "types nested more than " + MAX_TYPE_DEPTH + " deep");
    String[] t = {"?", ""};
    while (r.next()) {
      switch (r.field) {
        case 1 -> t = tensorType(r.message(), "");
        case 8 -> t = tensorType(r.message(), "sparse ");
        case 4 -> t = new String[] {"sequence<" + elementType(r.message(), depth) + ">", ""};
        case 9 -> t = new String[] {"optional<" + elementType(r.message(), depth) + ">", ""};
        case 5 -> t = new String[] {"map<" + mapType(r.message(), depth) + ">", ""};
        case 7 -> {
          r.skip();
          t = new String[] {"opaque", ""};
        }
        default -> r.skip();
      }
    }
    return t;
  }

  /** TypeProto.Sequence and TypeProto.Optional: field 1 is the element type. */
  private String elementType(ProtoReader r, int depth) {
    String s = "?";
    while (r.next()) {
      if (r.field == 1) {
        String[] t = type(r.message(), depth + 1);
        s = t[0] + t[1];
      } else {
        r.skip();
      }
    }
    return s;
  }

  private String mapType(ProtoReader r, int depth) {
    String key = "?";
    String value = "?";
    while (r.next()) {
      if (r.field == 1) key = typeName(r.int64());
      else if (r.field == 2) {
        String[] t = type(r.message(), depth + 1);
        value = t[0] + t[1];
      } else r.skip();
    }
    return key + ", " + value;
  }

  private String[] tensorType(ProtoReader r, String prefix) {
    String elem = "?";
    String shape = "";
    while (r.next()) {
      if (r.field == 1) elem = typeName(r.int64());
      else if (r.field == 2) shape = shape(r.message());
      else r.skip();
    }
    return new String[] {prefix + elem, shape};
  }

  private String shape(ProtoReader r) {
    TextList dims = new TextList(MAX_RANK);
    while (r.next()) {
      if (r.field != 1) {
        r.skip();
        continue;
      }
      ProtoReader d = r.message();
      String dim = "?"; // neither a value nor a name: an unknown dimension
      while (d.next()) {
        if (d.field == 1) dim = Long.toString(d.int64());
        else if (d.field == 2) dim = d.string(NAME);
        else d.skip();
      }
      dims.add(dim);
    }
    return "[" + dims + "]";
  }

  private static String[] opset(ProtoReader r) {
    String dom = "";
    long version = 0;
    while (r.next()) {
      if (r.field == 1) dom = r.string(NAME);
      else if (r.field == 2) version = r.int64();
      else r.skip();
    }
    return new String[] {dom.isEmpty() ? "ai.onnx" : dom, Long.toString(version)};
  }

  /** Adds unless the list holds MAX_ROWS items: a file of millions of 2-byte entries would otherwise fill the heap. */
  private static boolean keep(List<String[]> list, String[] item) {
    return list.size() < ModelInfo.MAX_ROWS && list.add(item);
  }

  private static String[] entry(ProtoReader r) {
    String key = "";
    String value = "";
    while (r.next()) {
      if (r.field == 1) key = r.string(NAME);
      else if (r.field == 2) value = r.string(TEXT);
      else r.skip();
    }
    return new String[] {key, value};
  }

  private void finish() {
    Map<String, String> o = info.overview;
    if (irVersion != null) o.put("IR version", irVersion.toString());
    for (String[] op : opsets) o.put("Opset " + op[0], op[1]);
    if (!producer.isEmpty() || !producerVersion.isEmpty()) o.put("Producer", (producer + " " + producerVersion).trim());
    if (!domain.isEmpty()) o.put("Domain", domain);
    if (modelVersion != null) o.put("Model version", modelVersion.toString());
    if (!doc.isEmpty()) o.put("Doc string", doc);
    if (!graphName.isEmpty()) o.put("Graph name", graphName);
    o.put("Nodes", count(nodeCount));
    o.put("Initializers", count(initCount));
    o.put("Parameters", count(params));
    o.put("Initializer size", bytes(paramBytes));
    if (functionCount > 0) o.put("Local functions", count(functionCount));
    for (String[] kv : metadata) o.put("Metadata: " + kv[0], kv[1]);

    int hidden = 0;
    for (String[] in : inputs) {
      if (initNames.contains(in[0])) hidden++;
      else io.row("input", in[0], in[1], in[2]);
    }
    for (String[] out : outputs) io.row("output", out[0], out[1], out[2]);
    opCounts.forEach(opTypes::row);

    if (!externalFiles.isEmpty()) {
      TextList files = new TextList(16); // one header line: a file per tensor would otherwise make it megabytes long
      externalFiles.forEach(files::add);
      info.notes.add("Tensor data is stored in external files, which are not read: " + files);
    }
    if (hidden > 0) info.notes.add(count(hidden) + " graph inputs are initializers (older IR) and are listed under Initializers.");
    if (sparseCount > 0) info.notes.add(count(sparseCount) + " sparse initializers are not listed or counted.");
    if (subgraphNodes > 0) info.notes.add(count(subgraphNodes) + " nodes inside control-flow subgraphs are counted in attributes, not listed.");

    String opset = opsets.stream().filter(s -> s[0].equals("ai.onnx")).map(s -> " · opset " + s[1]).findFirst().orElse("");
    info.summary = "ONNX" + (irVersion == null ? "" : " · IR " + irVersion) + opset + " · " + count(nodeCount)
        + " nodes · " + count(params) + " parameters (" + bytes(paramBytes) + ")";
    if (irVersion == null && !graphSeen && info.error == null) {
      info.error = "No ONNX model found: the file has no IR version and no graph.";
    }
  }
}
