package io.github.aaronheno.onnxviewer.core;

import static io.github.aaronheno.onnxviewer.core.Fixtures.column;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.Test;

public class OnnxParserTest {
  private static final int FLOAT = 1;
  private static final int INT64 = 7;

  // ---- the real file written by onnx ----

  @Test
  public void readsHeaderOfRealModel() {
    ModelInfo info = Fixtures.parse("tiny.onnx");
    assertNull(info.error);
    assertEquals(Fixtures.expectedValue("tiny.onnx", "ir_version"), info.overview.get("IR version"));
    assertEquals("17", info.overview.get("Opset ai.onnx"));
    assertEquals("3", info.overview.get("Opset ai.onnx.ml"));
    assertEquals("make_fixtures 1.0", info.overview.get("Producer"));
    assertEquals("7", info.overview.get("Model version"));
    assertEquals("Tiny CNN for tests", info.overview.get("Doc string"));
    assertEquals("tiny_cnn", info.overview.get("Graph name"));
    assertEquals("fixture", info.overview.get("Metadata: author"));
    assertEquals("MIT", info.overview.get("Metadata: license"));
    assertTrue(info.summary, info.summary.startsWith("ONNX · IR 14 · opset 17 · 7 nodes · 122 parameters"));
  }

  @Test
  public void readsInputsAndOutputsWithSymbolicDims() {
    ModelInfo.Table io = Fixtures.parse("tiny.onnx").table("Inputs and outputs");
    assertArrayEquals(new Object[] {"input", "image", "FLOAT", "[N, 3, 8, 8]"}, io.rows.get(0));
    assertArrayEquals(new Object[] {"output", "probs", "FLOAT", "[N, 2]"}, io.rows.get(1));
    assertArrayEquals(new Object[] {"output", "aux", "FLOAT", "[?, 2]"}, io.rows.get(2));
  }

  @Test
  public void nodesMatchWhatOnnxReports() {
    ModelInfo info = Fixtures.parse("tiny.onnx");
    ModelInfo.Table nodes = info.table("Nodes");
    List<String> expected = Fixtures.expected("tiny.onnx", "op").stream().map(r -> r[0]).toList();
    assertEquals(expected, column(nodes, 1));
    assertEquals(Fixtures.expectedValue("tiny.onnx", "nodes"), info.overview.get("Nodes"));

    Object[] conv = nodes.find(2, "conv");
    assertEquals("image, conv.weight, conv.bias", conv[3]);
    assertEquals("c", conv[4]);
    assertEquals("kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]", conv[5]);
    assertEquals("alpha=1.0, transB=1", nodes.find(2, "fc")[5]);
    assertEquals("axis=1", nodes.find(2, "softmax")[5]);

    ModelInfo.Table counts = info.table("Op types");
    assertEquals(2L, counts.find(0, "Relu")[1]);
    assertEquals(1L, counts.find(0, "Conv")[1]);
  }

  @Test
  public void initializersWithBothDataEncodings() {
    ModelInfo info = Fixtures.parse("tiny.onnx");
    ModelInfo.Table inits = info.table("Initializers");
    // conv.weight is stored as float_data, the others as raw_data
    assertArrayEquals(new Object[] {0L, "conv.weight", "FLOAT", "[4, 3, 3, 3]", 108L, 432L, "inline"}, inits.rows.get(0));
    assertArrayEquals(new Object[] {2L, "fc.weight", "FLOAT", "[2, 4]", 8L, 32L, "inline"}, inits.rows.get(2));
    assertEquals(Fixtures.expectedValue("tiny.onnx", "params"), info.overview.get("Parameters"));
    assertEquals("488 B", info.overview.get("Initializer size"));
    assertTrue(info.notes.isEmpty());
  }

  @Test
  public void externalDataIsNamedNotRead() {
    ModelInfo info = Fixtures.parse("external.onnx");
    assertNull(info.error);
    assertEquals("122", info.overview.get("Parameters"));
    assertEquals("488 B", info.overview.get("Initializer size"));
    // onnx moves only raw_data tensors out, so conv.weight (stored as float_data) stays inline
    for (Object[] row : info.table("Initializers").rows) {
      assertEquals(row[1].equals("conv.weight") ? "inline" : "external: external.onnx.data", row[6]);
    }
    assertEquals(32L, info.table("Initializers").find(1, "fc.weight")[5]); // from the external "length" entry
    assertEquals(List.of("Tensor data is stored in external files, which are not read: external.onnx.data"), info.notes);
  }

  // ---- hand-crafted models ----

  private static Proto model(Proto graph) {
    return new Proto().varint(1, 9).msg(8, new Proto().varint(2, 21)).msg(7, graph);
  }

  private static ModelInfo parse(Proto p) {
    return Fixtures.parse(p.toBytes(), "x.onnx");
  }

  @Test
  public void formatsEveryAttributeKind() {
    Proto tensorAttr = new Proto().packed(1, 2, 3).varint(2, INT64).bytes(9, new byte[48]);
    Proto subgraph = new Proto().msg(1, new Proto().str(4, "Add")).msg(1, new Proto().str(4, "Mul"));
    Proto node = new Proto().str(4, "Custom").str(7, "com.example").str(1, "a").str(1, "").str(2, "b")
        .msg(5, new Proto().str(1, "f").varint(20, 1).f32(2, 0.5f))
        .msg(5, new Proto().str(1, "i").varint(20, 2).varint(3, -3))
        .msg(5, new Proto().str(1, "s").varint(20, 3).str(4, "same"))
        .msg(5, new Proto().str(1, "t").varint(20, 4).msg(5, tensorAttr))
        .msg(5, new Proto().str(1, "g").varint(20, 5).msg(6, subgraph))
        .msg(5, new Proto().str(1, "floats").varint(20, 6).f32(7, 1.5f).f32(7, 2f))
        .msg(5, new Proto().str(1, "packed").varint(20, 7).packed(8, 1, 2, 3))
        .msg(5, new Proto().str(1, "unpacked").varint(20, 7).varint(8, 4).varint(8, 5))
        .msg(5, new Proto().str(1, "strs").varint(20, 8).str(9, "x").str(9, "y"))
        .msg(5, new Proto().str(1, "zero").varint(20, 1)) // proto3 writers omit 0.0
        .msg(5, new Proto().str(1, "ref").str(21, "outer"));
    ModelInfo info = parse(model(new Proto().msg(1, node)));
    assertNull(info.error);
    Object[] row = info.table("Nodes").rows.get(0);
    assertEquals("Custom (com.example)", row[1]);
    assertEquals("a, -", row[3]);
    assertEquals("f=0.5, i=-3, s=\"same\", t=tensor INT64[2, 3], g=graph(2 nodes), floats=[1.5, 2.0], packed=[1, 2, 3], "
        + "unpacked=[4, 5], strs=[\"x\", \"y\"], zero=0.0, ref=@outer", row[5]);
    assertTrue(info.notes.toString(), info.notes.get(0).contains("2 nodes inside control-flow subgraphs"));
  }

  @Test
  public void readsNonTensorTypesAndUnknownRank() {
    Proto seq = new Proto().str(1, "seq").msg(2, new Proto().msg(4, new Proto().msg(1, new Proto().msg(1,
        new Proto().varint(1, FLOAT).msg(2, new Proto().msg(1, new Proto().varint(1, 3)))))));
    Proto map = new Proto().str(1, "map").msg(2, new Proto().msg(5, new Proto().varint(1, INT64)
        .msg(2, new Proto().msg(1, new Proto().varint(1, FLOAT)))));
    Proto opt = new Proto().str(1, "opt").msg(2, new Proto().msg(9, new Proto().msg(1, new Proto().msg(1,
        new Proto().varint(1, 9).msg(2, new Proto())))));
    Proto anyRank = new Proto().str(1, "any").msg(2, new Proto().msg(1, new Proto().varint(1, 16)));
    Proto scalar = Proto.tensorValue("scalar", FLOAT);
    ModelInfo info = parse(model(new Proto().msg(11, seq).msg(11, map).msg(11, opt).msg(11, anyRank).msg(12, scalar)));
    assertNull(info.error);
    List<Object[]> rows = info.table("Inputs and outputs").rows;
    assertArrayEquals(new Object[] {"input", "seq", "sequence<FLOAT[3]>", ""}, rows.get(0));
    assertArrayEquals(new Object[] {"input", "map", "map<INT64, FLOAT>", ""}, rows.get(1));
    assertArrayEquals(new Object[] {"input", "opt", "optional<BOOL[]>", ""}, rows.get(2));
    assertArrayEquals(new Object[] {"input", "any", "BFLOAT16", ""}, rows.get(3));
    assertArrayEquals(new Object[] {"output", "scalar", "FLOAT", "[]"}, rows.get(4));
  }

  @Test
  public void olderIrInputsThatAreInitializersAreMovedOut() {
    Proto init = new Proto().varint(1, 4).varint(2, FLOAT).str(8, "w").bytes(9, new byte[16]);
    ModelInfo info = parse(model(new Proto().msg(5, init).msg(11, Proto.tensorValue("x", FLOAT, 4))
        .msg(11, Proto.tensorValue("w", FLOAT, 4))));
    assertEquals(1, info.table("Inputs and outputs").rows.size());
    assertTrue(info.notes.get(0).startsWith("1 graph inputs are initializers"));
  }

  @Test
  public void unpackedDimsAndUnusualTypesAreSized() {
    Proto int4 = new Proto().varint(1, 3).varint(1, 5).varint(2, 22).str(8, "q").bytes(9, new byte[8]);
    Proto str = new Proto().varint(1, 2).varint(2, 8).str(8, "s").str(6, "abc").str(6, "de");
    Proto unknown = new Proto().varint(1, 2).varint(2, 99).str(8, "u");
    ModelInfo info = parse(model(new Proto().msg(5, int4).msg(5, str).msg(5, unknown)));
    List<Object[]> rows = info.table("Initializers").rows;
    assertArrayEquals(new Object[] {0L, "q", "INT4", "[3, 5]", 15L, 8L, "inline"}, rows.get(0));
    assertArrayEquals(new Object[] {1L, "s", "STRING", "[2]", 2L, 5L, "inline"}, rows.get(1));
    assertArrayEquals(new Object[] {2L, "u", "type 99", "[2]", 2L, null, "inline"}, rows.get(2));
  }

  @Test
  public void overflowingDimsDoNotCrash() {
    Proto huge = new Proto().packed(1, 1L << 40, 1L << 40).varint(2, FLOAT).str(8, "big");
    ModelInfo info = parse(model(new Proto().msg(5, huge)));
    assertNull(info.error);
    Object[] row = info.table("Initializers").rows.get(0);
    assertNull(row[4]);
    assertNull(row[5]);
  }

  // ---- malformed and hostile input ----

  @Test
  public void everyTruncationOfTheRealFileIsHandled() {
    byte[] full = Fixtures.bytes("tiny.onnx");
    int errors = 0;
    for (int n = 0; n < full.length; n++) {
      ModelInfo info = Fixtures.parse(Arrays.copyOf(full, n), "tiny.onnx");
      assertNotNull(info.summary);
      if (info.error != null) errors++;
    }
    // a cut that falls exactly between two top-level fields is a valid, shorter model; nearly all others are errors
    assertTrue("errors: " + errors, errors > full.length * 9 / 10);
  }

  @Test
  public void truncatedFileKeepsWhatWasRead() {
    byte[] full = Fixtures.bytes("tiny.onnx");
    ModelInfo info = Fixtures.parse(Arrays.copyOf(full, full.length * 2 / 3), "tiny.onnx");
    assertTrue(info.error, info.error.startsWith("Stopped at byte "));
    assertEquals("14", info.overview.get("IR version"));
    assertTrue(info.table("Nodes").rows.size() > 0);
  }

  @Test
  public void hugeLengthIsRejected() {
    byte[] bytes = new Proto().varint(1, 9).tag(7, 2).raw(1L << 62).toBytes();
    ModelInfo info = Fixtures.parse(bytes, "x.onnx");
    assertTrue(info.error, info.error.contains("claims 4611686018427387904 bytes"));
    assertEquals("9", info.overview.get("IR version"));
  }

  @Test
  public void overlongVarintIsRejected() {
    byte[] bytes = new Proto().tag(1, 0).raw((byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF,
        (byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0x01).toBytes();
    assertTrue(Fixtures.parse(bytes, "x.onnx").error.contains("longer than 10 bytes"));
  }

  @Test
  public void groupsAndWrongWireTypesAreRejected() {
    assertTrue(Fixtures.parse(new Proto().tag(3, 3).toBytes(), "x.onnx").error.contains("unsupported wire type 3"));
    assertTrue(Fixtures.parse(new Proto().str(1, "nine").toBytes(), "x.onnx").error.contains("field 1 has wire type 2"));
  }

  @Test
  public void deeplyNestedTypesAreRejected() {
    Proto type = new Proto().msg(1, new Proto().varint(1, FLOAT));
    for (int k = 0; k < 100; k++) type = new Proto().msg(4, new Proto().msg(1, type));
    ModelInfo info = parse(model(new Proto().msg(11, new Proto().str(1, "x").msg(2, type))));
    assertTrue(info.error, info.error.contains("types nested more than 32 deep"));
  }

  @Test
  public void tooManyDimsAreRejected() {
    long[] dims = new long[100];
    Arrays.fill(dims, 1);
    ModelInfo info = parse(model(new Proto().msg(5, new Proto().packed(1, dims).varint(2, FLOAT))));
    assertTrue(info.error, info.error.contains("more than 64 dimensions"));
  }

  @Test
  public void externalFileNoteIsCapped() {
    Proto graph = new Proto();
    for (int k = 0; k < 1000; k++) {
      graph.msg(5, new Proto().varint(2, FLOAT).str(8, "w" + k).msg(13, new Proto().str(1, "location").str(2, "part" + k + ".bin")).varint(14, 1));
    }
    ModelInfo info = parse(model(graph));
    assertNull(info.error);
    String note = info.notes.get(0);
    assertTrue(note, note.startsWith("Tensor data is stored in external files, which are not read: part0.bin, part1.bin"));
    assertTrue(note, note.endsWith(", ... (+984 more)"));
  }

  @Test
  public void distinctOpTypesArePooledPastTheRowLimit() {
    Proto graph = new Proto();
    for (int k = 0; k < ModelInfo.MAX_ROWS + 5; k++) graph.msg(1, new Proto().str(4, "Op" + k));
    ModelInfo info = parse(model(graph));
    assertNull(info.error);
    ModelInfo.Table types = info.table("Op types");
    assertEquals(ModelInfo.MAX_ROWS, types.rows.size());
    assertEquals(0, types.dropped);
    assertEquals(6L, types.find(0, "(other op types)")[1]);
    assertEquals("Op" + (ModelInfo.MAX_ROWS - 1), info.table("Nodes").rows.get(ModelInfo.MAX_ROWS - 1)[1]); // node rows keep their type
    assertEquals(ModelInfo.count(ModelInfo.MAX_ROWS + 5), info.overview.get("Nodes"));
  }

  @Test
  public void notAnOnnxFile() {
    ModelInfo info = Fixtures.parse("hello world, this is text".getBytes(), "x.onnx");
    assertNotNull(info.error);
    assertEquals("Stopped: the file is empty.", Fixtures.parse(new byte[0], "x.onnx").error);
    // a message with only unknown fields parses but holds no model
    assertEquals("No ONNX model found: the file has no IR version and no graph.",
        Fixtures.parse(new Proto().varint(99, 1).toBytes(), "x.onnx").error);
  }

  @Test
  public void randomBytesNeverThrow() {
    Random random = new Random(42);
    byte[] real = Fixtures.bytes("tiny.onnx");
    for (int k = 0; k < 2000; k++) {
      byte[] b = k % 2 == 0 ? new byte[random.nextInt(300)] : real.clone();
      if (k % 2 == 0) random.nextBytes(b);
      else for (int j = 0; j < 5; j++) b[random.nextInt(b.length)] = (byte) random.nextInt();
      assertNotNull(Fixtures.parse(b, "x.onnx").summary);
    }
  }
}
