package io.github.aaronheno.onnxviewer.core;

import static io.github.aaronheno.onnxviewer.core.FlatBuilder.element;
import static io.github.aaronheno.onnxviewer.core.FlatBuilder.slot;
import static io.github.aaronheno.onnxviewer.core.Fixtures.column;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.Test;

public class TfliteParserTest {

  // ---- real files written by the TFLite converter, compared with what the TFLite interpreter reports ----

  @Test
  public void operatorsMatchTheInterpreter() {
    for (String name : List.of("tiny.tflite", "quant.tflite")) {
      ModelInfo info = Fixtures.parse(name);
      assertNull(name, info.error);
      List<String> expected = Fixtures.expected(name, "op").stream().map(r -> r[0]).toList();
      assertEquals(name, expected, column(info.table("Operators"), 2));
      assertEquals(name, "3", info.overview.get("Schema version"));
    }
  }

  @Test
  public void inputsAndOutputsMatchTheInterpreter() {
    for (String name : List.of("tiny.tflite", "quant.tflite")) {
      List<Object[]> rows = Fixtures.parse(name).table("Inputs and outputs").rows;
      List<String[]> expected = Fixtures.expected(name, "input");
      expected.addAll(Fixtures.expected(name, "output"));
      assertEquals(expected.size(), rows.size());
      for (int k = 0; k < rows.size(); k++) {
        assertEquals(expected.get(k)[0], rows.get(k)[2]);
        assertEquals(expected.get(k)[1].replace("-1", "?"), rows.get(k)[4]); // shape_signature, -1 = dynamic
      }
    }
    assertEquals("FLOAT32", Fixtures.parse("tiny.tflite").table("Inputs and outputs").rows.get(0)[3]);
    assertEquals("INT8", Fixtures.parse("quant.tflite").table("Inputs and outputs").rows.get(0)[3]);
  }

  @Test
  public void tensorsAndQuantizationMatchTheInterpreter() {
    ModelInfo info = Fixtures.parse("quant.tflite");
    List<Object[]> rows = info.table("Tensors").rows;
    List<String[]> expected = Fixtures.expected("quant.tflite", "tensor");
    assertEquals(expected.size(), rows.size());
    for (String[] e : expected) {
      Object[] row = rows.get(Integer.parseInt(e[0]));
      assertEquals(e[1], row[2]);
      float scale = (float) Double.parseDouble(e[2]);
      if (scale != 0) {
        String q = (String) row[7];
        // per-tensor scales match the interpreter exactly; per-channel ones show the first scale
        if (!q.startsWith("per-channel")) assertEquals("scale " + scale + ", zero point " + e[3], q);
      }
    }
    assertTrue(rows.stream().anyMatch(r -> ((String) r[7]).startsWith("per-channel x4 (axis 0)")));
  }

  @Test
  public void parameterEstimateMatchesTheOfficialSchemaReader() {
    for (String name : List.of("tiny.tflite", "quant.tflite")) {
      ModelInfo info = Fixtures.parse(name);
      // expected values computed by TensorFlow's generated FlatBuffers reader in tools/make_fixtures.py
      assertEquals(name, Fixtures.expectedValue(name, "params"), info.overview.get("Parameters (estimate)"));
      assertEquals(name, ModelInfo.bytes(Long.parseLong(Fixtures.expectedValue(name, "buffer_bytes"))), info.overview.get("Weight data"));
      assertTrue(info.overview.get("Metadata: min_runtime_version").matches("\\d+\\.\\d+\\.\\d+"));
    }
    assertTrue(Fixtures.parse("tiny.tflite").summary.startsWith("TFLite · schema v3 · 1 subgraph · 4 operators · ~82 parameters"));
  }

  // ---- hand-built FlatBuffers ----

  /**
   * Model{version 3, operator_codes [code], subgraphs [SubGraph{tensors [t0 x tensorCount], inputs [0], outputs [0],
   * operators [op0]}]} with every tensor pointing at the same Tensor table, whose shape is {@code shape}.
   */
  private static byte[] model(int builtin, String custom, int tensorCount, int[] shape) {
    FlatBuilder b = new FlatBuilder("TFL3");
    int model = b.table(3, 0, 0, 0, 0); // version, operator_codes, subgraphs, description, buffers
    b.root(model);
    int codes = b.vector(1);
    b.link(slot(model, 1), codes);
    int code = b.table(0, 0, 1, builtin); // deprecated_builtin_code, custom_code, version, builtin_code
    b.link(element(codes, 0), code);
    if (custom != null) b.link(slot(code, 1), b.string(custom));
    int subgraphs = b.vector(1);
    b.link(slot(model, 2), subgraphs);
    int sg = b.table(0, 0, 0, 0); // tensors, inputs, outputs, operators
    b.link(element(subgraphs, 0), sg);
    int tensors = b.vector(tensorCount);
    b.link(slot(sg, 0), tensors);
    b.link(slot(sg, 1), b.ints(0));
    b.link(slot(sg, 2), b.ints(0));
    int tensor = b.table(0, 9, 0, 0); // shape, type INT8, buffer, name
    for (int k = 0; k < tensorCount; k++) b.link(element(tensors, k), tensor);
    b.link(slot(tensor, 0), b.ints(shape));
    b.link(slot(tensor, 3), b.string("t"));
    int ops = b.vector(1);
    b.link(slot(sg, 3), ops);
    int op = b.table(0, 0, 0); // opcode_index, inputs, outputs
    b.link(element(ops, 0), op);
    b.link(slot(op, 1), b.ints(0, -1));
    b.link(slot(op, 2), b.ints(5));
    return b.toBytes();
  }

  @Test
  public void handBuiltModelReads() {
    ModelInfo info = Fixtures.parse(model(3, null, 1, new int[] {1, 2}), "m.tflite");
    assertNull(info.error);
    Object[] op = info.table("Operators").rows.get(0);
    assertEquals("CONV_2D", op[2]);
    assertEquals("t, -", op[3]); // -1 is an omitted optional input
    assertEquals("invalid tensor 5", op[4]);
    assertEquals("INT8", info.table("Tensors").rows.get(0)[3]);
    assertEquals("[1, 2]", info.table("Tensors").rows.get(0)[4]);
  }

  @Test
  public void unknownAndCustomOperatorsAreNamed() {
    assertEquals("unknown builtin 9999", Fixtures.parse(model(9999, null, 1, new int[0]), "m.tflite").table("Operators").rows.get(0)[2]);
    assertEquals("CUSTOM: MyOp", Fixtures.parse(model(32, "MyOp", 1, new int[0]), "m.tflite").table("Operators").rows.get(0)[2]);
  }

  @Test
  public void sharedDataAmplificationIsStopped() {
    // 50,000 tensors all pointing at one tensor with a 20,000-element shape: 1e9 reads from a 1 MB file
    int[] shape = new int[20_000];
    Arrays.fill(shape, 1);
    ModelInfo info = Fixtures.parse(model(3, null, 50_000, shape), "m.tflite");
    assertTrue(info.error, info.error.contains("refers to the same data far more often"));
  }

  @Test
  public void fanOutFromDiskStopsWithinSeconds() throws IOException {
    // 130,000 subgraph offsets point at one subgraph whose 130,000 tensor offsets point at one empty tensor: 1.7e10
    // tensor visits from a 1 MB file, each read far from the one before (this took minutes before the fix)
    int n = 130_000;
    FlatBuilder b = new FlatBuilder("TFL3");
    int model = b.table(3, 0, 0); // version, operator_codes, subgraphs
    b.root(model);
    int subgraphs = b.vector(n);
    b.link(slot(model, 2), subgraphs);
    int sg = b.table(0); // tensors
    for (int k = 0; k < n; k++) b.link(element(subgraphs, k), sg);
    int tensors = b.vector(n);
    b.link(slot(sg, 0), tensors);
    int tensor = b.table();
    for (int k = 0; k < n; k++) b.link(element(tensors, k), tensor);
    Path file = Files.createTempFile("fanout", ".tflite");
    try {
      Files.write(file, b.toBytes());
      long start = System.nanoTime();
      ModelInfo info;
      try (ByteInput in = ByteInput.open(file)) {
        info = ModelParsers.parse(in, "m.tflite");
      }
      long ms = (System.nanoTime() - start) / 1_000_000;
      assertTrue(info.error, info.error.contains("refers to the same data far more often"));
      assertTrue("took " + ms + " ms", ms < 5_000);
    } finally {
      Files.delete(file);
    }
  }

  @Test
  public void opRowTextIsChargedToTheBudget() {
    // 100 op offsets point at one op whose inputs and outputs list one tensor with a 1,100-byte name 64 times: each
    // row copied 130 KB of names for 130 budget units, so a 160 KB file filled 1.6 GB
    FlatBuilder b = new FlatBuilder("TFL3");
    int model = b.table(3, 0, 0); // version, operator_codes, subgraphs
    b.root(model);
    int subgraphs = b.vector(1);
    b.link(slot(model, 2), subgraphs);
    int sg = b.table(0, 0, 0, 0); // tensors, inputs, outputs, operators
    b.link(element(subgraphs, 0), sg);
    int tensors = b.vector(1);
    b.link(slot(sg, 0), tensors);
    int tensor = b.table(0, 0, 0, 0); // shape, type, buffer, name
    b.link(element(tensors, 0), tensor);
    b.link(slot(tensor, 3), b.string("t".repeat(1100)));
    int ops = b.vector(100);
    b.link(slot(sg, 3), ops);
    int op = b.table(0, 0, 0); // opcode_index, inputs, outputs
    for (int k = 0; k < 100; k++) b.link(element(ops, k), op);
    int names = b.ints(new int[64]);
    b.link(slot(op, 1), names);
    b.link(slot(op, 2), names);
    byte[] bytes = b.toBytes();
    ModelInfo info = Fixtures.parse(bytes, "m.tflite");
    assertNotNull(info.error);
    assertTrue(info.error, info.error.contains("refers to the same data far more often"));
    long text = 0;
    for (Object[] row : info.table("Operators").rows) text += ((String) row[3]).length() + ((String) row[4]).length();
    assertTrue(text + " characters in the op rows", text <= 4L * bytes.length + (1 << 20));
  }

  @Test
  public void textPastTheRowLimitIsNotKept() {
    // every op code entry and every tensor points at one table: a copy of its text per entry could fill the heap
    int n = ModelInfo.MAX_ROWS + 1;
    FlatBuilder b = new FlatBuilder("TFL3");
    int model = b.table(3, 0, 0); // version, operator_codes, subgraphs
    b.root(model);
    int codes = b.vector(n);
    b.link(slot(model, 1), codes);
    int code = b.table(0, 0, 1, 32); // CUSTOM
    for (int k = 0; k < n; k++) b.link(element(codes, k), code);
    b.link(slot(code, 1), b.string("MyOp"));
    int subgraphs = b.vector(1);
    b.link(slot(model, 2), subgraphs);
    int sg = b.table(0, 0, 0, 0); // tensors, inputs, outputs, operators
    b.link(element(subgraphs, 0), sg);
    int tensors = b.vector(n);
    b.link(slot(sg, 0), tensors);
    int tensor = b.table(0, 9, 0, 0); // shape, type INT8, buffer, name
    for (int k = 0; k < n; k++) b.link(element(tensors, k), tensor);
    b.link(slot(tensor, 3), b.string("t"));
    int ops = b.vector(2);
    b.link(slot(sg, 3), ops);
    for (int k = 0; k < 2; k++) {
      int op = b.table(k == 0 ? 0 : n - 1, 0, 0); // opcode_index, inputs, outputs
      b.link(element(ops, k), op);
      b.link(slot(op, 1), b.ints(0, n - 1));
      b.link(slot(op, 2), b.ints(0));
    }
    ModelInfo info = Fixtures.parse(b.toBytes(), "m.tflite");
    assertNull(info.error);
    List<Object[]> rows = info.table("Operators").rows;
    assertEquals("CUSTOM: MyOp", rows.get(0)[2]);
    assertEquals("t, (past the first 200,000 tensors)", rows.get(0)[3]);
    assertEquals("(past the first 200,000 op codes)", rows.get(1)[2]);
    assertEquals(ModelInfo.count(n), info.overview.get("Tensors"));
  }

  @Test
  public void distinctOpTypesArePooledPastTheRowLimit() {
    // no operator codes, so every op's opcode index is invalid and names its own op type
    int n = ModelInfo.MAX_ROWS + 5;
    FlatBuilder b = new FlatBuilder("TFL3");
    int model = b.table(3, 0, 0); // version, operator_codes, subgraphs
    b.root(model);
    int subgraphs = b.vector(1);
    b.link(slot(model, 2), subgraphs);
    int sg = b.table(0, 0, 0, 0); // tensors, inputs, outputs, operators
    b.link(element(subgraphs, 0), sg);
    int ops = b.vector(n);
    b.link(slot(sg, 3), ops);
    for (int k = 0; k < n; k++) b.link(element(ops, k), b.table(k)); // opcode_index
    ModelInfo info = Fixtures.parse(b.toBytes(), "m.tflite");
    assertNull(info.error);
    ModelInfo.Table types = info.table("Op types");
    assertEquals(ModelInfo.MAX_ROWS, types.rows.size());
    assertEquals(0, types.dropped);
    assertEquals(6L, types.find(0, "(other op types)")[1]);
    assertEquals("invalid opcode index 7", types.rows.get(7)[0]);
    assertEquals(ModelInfo.count(n), info.overview.get("Operators"));
  }

  @Test
  public void externalFileNoteIsCapped() {
    FlatBuilder b = new FlatBuilder("TFL3");
    int model = b.table(3, 0, 0, 0, 0, 0, 0, 0, 0, 0); // field 8: external_buffer_groups, 9: external_buffers
    b.root(model);
    int ext = b.vector(1000);
    b.link(slot(model, 9), ext);
    for (int k = 0; k < 1000; k++) b.link(element(ext, k), b.table(k + 1, k)); // id, group (no group names)
    ModelInfo info = Fixtures.parse(b.toBytes(), "m.tflite");
    assertNull(info.error);
    String note = info.notes.get(1);
    assertTrue(note, note.startsWith("Some weights are stored in external files, which are not read: group 0, group 1, "));
    assertTrue(note, note.endsWith(", ... (+984 more)"));
  }

  @Test
  public void hugeVectorLengthIsRejected() {
    byte[] bytes = model(3, null, 1, new int[] {1});
    // the subgraph's tensors vector is the first vector after the subgraph table; find it through the reader
    FlatBuffers fb = new FlatBuffers(ByteInput.of(bytes));
    long sg = fb.element(fb.ref(fb.root(), 2), 0);
    long tensors = fb.ref(sg, 0);
    java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt((int) tensors, 0x7FFFFFFF);
    ModelInfo info = Fixtures.parse(bytes, "m.tflite");
    assertTrue(info.error, info.error.contains("a list claims 2147483647 entries"));
  }

  @Test
  public void badOffsetsAreRejected() {
    byte[] bytes = model(3, null, 1, new int[] {1});
    byte[] badRoot = bytes.clone();
    java.nio.ByteBuffer.wrap(badRoot).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(0, 1 << 30);
    assertTrue(Fixtures.parse(badRoot, "m.tflite").error.contains("offset points past the end"));

    byte[] badVtable = bytes.clone();
    long root = new FlatBuffers(ByteInput.of(bytes)).root();
    java.nio.ByteBuffer.wrap(badVtable).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt((int) root, -(1 << 30));
    assertTrue(Fixtures.parse(badVtable, "m.tflite").error.contains("vtable outside the file"));
  }

  @Test
  public void wrongIdentifierIsRejected() {
    byte[] bytes = Fixtures.bytes("tiny.tflite").clone();
    bytes[7] = '9';
    assertEquals("Stopped at byte 4: file identifier is \"TFL9\", expected \"TFL3\"", Fixtures.parse(bytes, "m.tflite").error);
  }

  @Test
  public void everyTruncationIsHandled() {
    byte[] full = Fixtures.bytes("quant.tflite");
    int errors = 0;
    for (int n = 0; n < full.length; n++) {
      ModelInfo info = Fixtures.parse(Arrays.copyOf(full, n), "quant.tflite");
      if (info.error != null) errors++;
    }
    // a cut that removes only trailing padding loses nothing; every other cut must be reported
    assertTrue("errors: " + errors + " of " + full.length, errors >= full.length - 16);
  }

  @Test
  public void randomCorruptionNeverThrows() {
    Random random = new Random(7);
    byte[] real = Fixtures.bytes("quant.tflite");
    for (int k = 0; k < 3000; k++) {
      byte[] b = real.clone();
      for (int j = 0; j < 1 + k % 8; j++) b[8 + random.nextInt(b.length - 8)] = (byte) random.nextInt();
      assertNotNull(Fixtures.parse(b, "m.tflite").summary);
    }
  }
}
