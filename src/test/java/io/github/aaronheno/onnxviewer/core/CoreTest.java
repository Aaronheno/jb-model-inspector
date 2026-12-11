package io.github.aaronheno.onnxviewer.core;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.Test;

/** ByteInput, Json, dispatch and formatting. */
public class CoreTest {

  @Test
  public void fileInputReadsAcrossWindowBoundaries() throws IOException {
    Path file = Files.createTempFile("byteinput", ".bin");
    try {
      byte[] data = new byte[200_000];
      for (int k = 0; k < data.length; k++) data[k] = (byte) (k * 31);
      Files.write(file, data);
      try (ByteInput in = ByteInput.open(file)) {
        assertEquals(data.length, in.size());
        long boundary = 1 << 16;
        for (long p : new long[] {0, boundary - 2, boundary - 1, 3 * boundary - 3, data.length - 4}) {
          int expected = (data[(int) p] & 0xFF) | (data[(int) p + 1] & 0xFF) << 8 | (data[(int) p + 2] & 0xFF) << 16 | (data[(int) p + 3] & 0xFF) << 24;
          assertEquals("at " + p, expected, in.i32(p));
        }
        byte[] big = in.bytes(1000, 150_000); // larger than the window
        assertArrayEquals(java.util.Arrays.copyOfRange(data, 1000, 151_000), big);
        assertEquals(data[5] & 0xFF, in.u8(5)); // and back to the start
        java.nio.ByteBuffer expected = java.nio.ByteBuffer.wrap(data).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        java.util.Random random = new java.util.Random(3);
        for (int k = 0; k < 5000; k++) { // jumps all over, so cached windows are switched to, replaced and reused
          int p = random.nextInt(data.length - 8);
          assertEquals("at " + p, expected.getLong(p), in.i64(p));
        }
        FormatException e = assertThrows(FormatException.class, () -> in.i32(data.length - 2));
        assertEquals(data.length - 2, e.offset);
      }
    } finally {
      Files.delete(file);
    }
  }

  @Test
  public void realFixtureReadsTheSameFromDisk() throws IOException {
    try (ByteInput in = ByteInput.open(Path.of("src/test/resources/fixtures/tiny.onnx"))) {
      ModelInfo info = ModelParsers.parse(in, "tiny.onnx");
      assertNull(info.error);
      assertEquals("122", info.overview.get("Parameters"));
    }
  }

  @Test
  public void cancelledInputStopsReading() {
    // the editor cancels its input when the tab is closed; the parse must stop at its next check
    for (String name : List.of("quant.tflite", "tiny.onnx", "tiny.keras")) {
      ByteInput in = ByteInput.of(Fixtures.bytes(name));
      in.cancel();
      assertEquals(name, "Stopped: cancelled", ModelParsers.parse(in, name).error);
    }
  }

  @Test
  public void cancelStopsAPackedField() {
    // one packed field can be as long as the file (200 MB took a second); the parse must not run on through it
    byte[] bytes = new byte[4 + 100_000];
    bytes[0] = 0x0A; // field 1, length-delimited
    bytes[1] = (byte) 0xA0; // length 100,000 as a varint
    bytes[2] = (byte) 0x8D;
    bytes[3] = 0x06;
    ByteInput in = ByteInput.of(bytes);
    ProtoReader r = new ProtoReader(in, 0, bytes.length);
    assertTrue(r.next());
    in.cancel();
    long[] read = {0};
    FormatException e = assertThrows(FormatException.class, () -> r.varints(v -> read[0]++));
    assertEquals("cancelled", e.getMessage());
    assertEquals(0, read[0]);
  }

  @Test
  public void cancelStopsJson() {
    // a .keras config.json can be 64 MB of JSON, about a second of parsing
    ByteInput in = ByteInput.of(new byte[0]);
    in.cancel();
    FormatException e = assertThrows(FormatException.class, () -> Json.parse("[1, 2, 3]", "config.json", in));
    assertEquals("cancelled", e.getMessage());
  }

  @Test
  public void jsonValues() {
    Object v = Json.parse(" {\"a\": [1, -2.5e3, true, false, null, NaN, -Infinity], \"b\": \"x\\\"\\u00e9\\n\", \"c\": {}} ", "t");
    Map<?, ?> m = (Map<?, ?>) v;
    List<?> a = (List<?>) m.get("a");
    assertEquals(1L, a.get(0));
    assertEquals(-2500.0, a.get(1));
    assertEquals(Boolean.TRUE, a.get(2));
    assertNull(a.get(4));
    assertTrue(Double.isNaN((Double) a.get(5)));
    assertEquals(Double.NEGATIVE_INFINITY, a.get(6));
    assertEquals("x\"\u00e9\n", m.get("b"));
    assertEquals(Map.of(), m.get("c"));
    assertEquals(12345678901234567890.0, Json.parse("12345678901234567890", "t"));
  }

  @Test
  public void jsonErrors() {
    for (String bad : new String[] {"", "{", "[1,]", "{\"a\" 1}", "\"open", "[1] x", "{1:2}", "tru", "\"\\u12\""}) {
      FormatException e = assertThrows(bad, FormatException.class, () -> Json.parse(bad, "t"));
      assertTrue(e.getMessage(), e.getMessage().startsWith("t: "));
    }
  }

  @Test
  public void gitLfsPointerIsExplained() {
    String pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n";
    for (String name : List.of("m.onnx", "m.tflite", "m.keras")) {
      assertTrue(Fixtures.parse(pointer.getBytes(), name).error.contains("Git LFS pointer"));
    }
  }

  @Test
  public void contentWinsOverExtension() {
    assertEquals("TFLite", Fixtures.parse(Fixtures.bytes("tiny.tflite"), "renamed.onnx").format);
    assertNull(Fixtures.parse(Fixtures.bytes("tiny.tflite"), "renamed.onnx").error);
    assertEquals("Keras", Fixtures.parse(Fixtures.bytes("seq.keras"), "renamed.onnx").format);
    // ONNX has no magic number, so without a zip or TFL3 signature the extension decides
    assertEquals("Keras", Fixtures.parse(Fixtures.bytes("tiny.onnx"), "renamed.keras").format);
  }

  @Test
  public void formatting() {
    assertEquals("1,234,567", ModelInfo.count(1_234_567));
    assertEquals("512 B", ModelInfo.bytes(512));
    assertEquals("1.50 KB", ModelInfo.bytes(1536));
    assertEquals("12.0 MB", ModelInfo.bytes(12L << 20));
    assertEquals("0.5", ModelInfo.num(0.5f));
    assertEquals("3.0", ModelInfo.num(3f));
    assertEquals("1.0E-7", ModelInfo.num(1e-7f));
    assertNull(ModelInfo.elements(new long[] {-1, 3}));
    assertEquals(Long.valueOf(1), ModelInfo.elements(new long[0]));
  }

  @Test
  public void tablesCapRowsButCountThem() {
    ModelInfo.Table t = new ModelInfo.Table("tab", "t", "a");
    for (int k = 0; k < ModelInfo.MAX_ROWS + 5; k++) t.row((long) k);
    assertEquals(ModelInfo.MAX_ROWS, t.rows.size());
    assertEquals(5, t.dropped);
  }
}
