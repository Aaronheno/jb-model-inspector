package io.github.aaronheno.onnxviewer.core;

import static io.github.aaronheno.onnxviewer.core.Fixtures.column;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;
import org.junit.Test;

public class KerasParserTest {

  // ---- real archives written by Keras ----

  @Test
  public void functionalModelMatchesKeras() {
    ModelInfo info = Fixtures.parse("tiny.keras");
    assertNull(info.error);
    assertEquals(Fixtures.expectedValue("tiny.keras", "keras_version"), info.overview.get("Keras version"));
    assertEquals("Functional", info.overview.get("Model class"));
    assertEquals("tiny_functional", info.overview.get("Model name"));
    assertEquals("Adam", info.overview.get("Optimizer"));
    assertEquals("sparse_categorical_crossentropy", info.overview.get("Loss"));
    assertTrue(info.overview.containsKey("Date saved"));

    ModelInfo.Table layers = info.table("Layers");
    List<String[]> expected = Fixtures.expected("tiny.keras", "layer");
    assertEquals(expected.stream().map(e -> e[1]).toList(), column(layers, 1));
    assertEquals(expected.stream().map(e -> e[0]).toList(), column(layers, 2));

    Object[] conv = layers.find(1, "conv");
    assertEquals("filters=8, kernel_size=[3, 3], strides=[1, 1], padding=valid, activation=relu", conv[3]);
    assertEquals("(None, 28, 28, 1)", conv[4]);
    assertEquals("(None, 26, 26, 8)", conv[5]); // recorded on the next layer's inbound tensor
    assertEquals("rate=0.25", layers.find(1, "dropout")[3]);
    assertEquals("units=10, activation=softmax", layers.find(1, "probs")[3]);
    assertEquals("", layers.find(1, "probs")[5]); // the final output shape is not recorded
  }

  @Test
  public void inputsOutputsAndFiles() {
    ModelInfo info = Fixtures.parse("tiny.keras");
    List<Object[]> io = info.table("Inputs and outputs").rows;
    assertArrayEquals(new Object[] {"input", "image", "float32", "(None, 28, 28, 1)"}, io.get(0));
    assertArrayEquals(new Object[] {"output", "probs", "", ""}, io.get(1));
    assertEquals(List.of("metadata.json", "config.json", "model.weights.h5"), column(info.table("Archive entries"), 0));
    assertTrue(info.notes.get(0), info.notes.get(0).startsWith("model.weights.h5 ("));
    assertTrue(info.notes.get(0).endsWith("weights are not inspected."));
    assertTrue(info.summary, info.summary.startsWith("Keras 3.16.0 · Functional \"tiny_functional\" · 6 layers"));
  }

  @Test
  public void sequentialModel() {
    ModelInfo info = Fixtures.parse("seq.keras");
    assertNull(info.error);
    assertEquals("Sequential", info.overview.get("Model class"));
    ModelInfo.Table layers = info.table("Layers");
    assertEquals(List.of("InputLayer", "Dense", "Dense"), column(layers, 2));
    assertEquals("units=16, activation=relu", layers.rows.get(1)[3]);
    assertEquals("(None, 16)", layers.rows.get(2)[4]);
    List<Object[]> io = info.table("Inputs and outputs").rows;
    assertArrayEquals(new Object[] {"input", "input_layer", "float32", "(None, 4)"}, io.get(0));
    assertArrayEquals(new Object[] {"output", "dense_1", "", ""}, io.get(1));
  }

  // ---- hand-made archives ----

  private static byte[] zip(boolean deflate, String... nameThenContent) throws IOException {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ZipOutputStream z = new ZipOutputStream(bytes)) {
      z.setMethod(deflate ? ZipOutputStream.DEFLATED : ZipOutputStream.STORED);
      for (int k = 0; k < nameThenContent.length; k += 2) {
        byte[] data = nameThenContent[k + 1].getBytes(StandardCharsets.UTF_8);
        ZipEntry e = new ZipEntry(nameThenContent[k]);
        if (!deflate) {
          java.util.zip.CRC32 crc = new java.util.zip.CRC32();
          crc.update(data);
          e.setSize(data.length);
          e.setCrc(crc.getValue());
        }
        z.putNextEntry(e);
        z.write(data);
        z.closeEntry();
      }
    }
    return bytes.toByteArray();
  }

  @Test
  public void deflatedEntriesAndNestedModels() throws IOException {
    String inner = "{\"class_name\":\"Sequential\",\"config\":{\"name\":\"base\",\"layers\":["
        + "{\"class_name\":\"Dense\",\"config\":{\"name\":\"d\",\"units\":3,\"activation\":{\"class_name\":\"Custom\"}}}]}}";
    String config = "{\"class_name\":\"Functional\",\"config\":{\"name\":\"outer\",\"layers\":[" + inner
        + "],\"output_layers\":[[\"base\",0,0],[\"base\",0,1]]}}";
    ModelInfo info = Fixtures.parse(zip(true, "config.json", config, "metadata.json", "{\"keras_version\":\"3.0.0\"}"), "m.keras");
    assertNull(info.error);
    assertEquals(List.of("base", "base/d"), column(info.table("Layers"), 1));
    assertEquals("units=3, activation=Custom", info.table("Layers").rows.get(1)[3]);
    assertEquals(2, info.table("Inputs and outputs").rows.size());
    assertEquals("deflated", info.table("Archive entries").rows.get(0)[3]);
  }

  @Test
  public void missingConfigIsReported() throws IOException {
    ModelInfo info = Fixtures.parse(zip(false, "readme.txt", "hi"), "m.keras");
    assertEquals("Stopped: config.json not found: this zip is not a Keras 3 model archive", info.error);
    assertEquals(1, info.table("Archive entries").rows.size());
  }

  @Test
  public void badJsonIsReportedWithPosition() throws IOException {
    ModelInfo info = Fixtures.parse(zip(false, "config.json", "{\"class_name\": tru}"), "m.keras");
    assertTrue(info.error, info.error.startsWith("Stopped: config.json: "));
    assertTrue(info.error, info.error.contains("at character"));
  }

  @Test
  public void deepJsonAndDeepModelsAreRejected() throws IOException {
    String deep = "[".repeat(100_000) + "]".repeat(100_000);
    assertTrue(Fixtures.parse(zip(true, "config.json", deep), "m.keras").error.contains("nested more than 256 levels"));

    String model = "{\"class_name\":\"Dense\",\"config\":{\"name\":\"leaf\"}}";
    for (int k = 0; k < 40; k++) model = "{\"class_name\":\"Sequential\",\"config\":{\"name\":\"m" + k + "\",\"layers\":[" + model + "]}}";
    ModelInfo info = Fixtures.parse(zip(true, "config.json", model), "m.keras");
    assertTrue(info.error, info.error.contains("models nested more than 16 levels"));
    assertTrue(info.table("Layers").rows.size() > 10); // the levels read before the limit are kept
  }

  @Test
  public void declaredSizeBombIsRefused() throws IOException {
    byte[] bytes = zip(true, "config.json", "{\"a\":1}");
    // patch the central directory's uncompressed size to 2 GB
    ZipReader.Entry e = ZipReader.entries(ByteInput.of(bytes)).get(0);
    int dir = indexOf(bytes, new byte[] {'P', 'K', 1, 2});
    java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(dir + 24, Integer.MAX_VALUE);
    ModelInfo info = Fixtures.parse(bytes, "m.keras");
    assertTrue(info.error, info.error.contains("more than the 67108864 this viewer reads"));
    assertEquals(7, e.size());
  }

  @Test
  public void jsonWithMillionsOfValuesIsRefused() throws IOException {
    // 3 bytes per empty object, ~60 bytes of heap each: a 64 MB config.json (60 KB deflated) would need over 1 GB
    String config = "{\"x\":[" + "{},".repeat(1_100_000) + "{}]}";
    ModelInfo info = Fixtures.parse(zip(true, "config.json", config), "m.keras");
    assertNotNull(info.error);
    assertTrue(info.error, info.error.contains("more than 1,000,000 values"));
  }

  @Test
  public void mapTextIsBuiltPieceByPiece() {
    // Map.toString() copies the whole subtree at every nesting level: 250 nested objects around a 60 MB string
    // took over 10 s. The text is built from cut pieces instead, so toString() must never be called on a map.
    Map<String, Object> inner = new LinkedHashMap<>() {
      @Override
      public String toString() {
        throw new AssertionError("copied a whole map");
      }
    };
    inner.put("a", "x".repeat(5000));
    String text = KerasParser.text(Map.of("k", inner));
    assertTrue(text, text.startsWith("{k={a=xxx"));
    assertTrue(text.length() <= 1024 + 3);
  }

  @Test
  public void cutNeverSplitsASurrogatePair() {
    String text = KerasParser.text("a".repeat(1023) + "\uD83D\uDE00");
    assertEquals("a".repeat(1023) + "...", text);
  }

  @Test
  public void longNamesAreCutAndLayerTextIsCapped() throws IOException {
    // each child of a nested model is named after it: 5,000 empty children of a model with a 5,000-character name
    // made 25 MB of row text from a 250-byte file, and a 1 MB name with 200,000 children filled a 2 GB heap
    String config = "{\"class_name\":\"Functional\",\"config\":{\"name\":\"m\",\"layers\":[{\"class_name\":\"Sequential\","
        + "\"config\":{\"name\":\"" + "n".repeat(5_000) + "\",\"layers\":[" + "{},".repeat(4_999) + "{}]}}]}}";
    ModelInfo info = Fixtures.parse(zip(true, "config.json", config), "m.keras");
    assertNotNull(info.error);
    assertTrue(info.error, info.error.contains("far more text than the file"));
    long text = 0;
    for (Object[] row : info.table("Layers").rows) {
      assertTrue(((String) row[1]).length() <= 1024 + 3);
      for (Object cell : row) if (cell instanceof String s) text += s.length();
    }
    assertTrue(text + " characters in the layer rows", text <= 2L * config.length() + (1 << 20));
  }

  @Test
  public void weightEntryNotesAreCapped() throws IOException {
    String[] entries = new String[2 * 1001];
    for (int k = 0; k < 1000; k++) {
      entries[2 * k] = "w" + k + ".h5";
      entries[2 * k + 1] = "";
    }
    entries[2000] = "config.json";
    entries[2001] = "{}";
    ModelInfo info = Fixtures.parse(zip(false, entries), "m.keras");
    assertNull(info.error);
    assertEquals(1000 + 1, info.table("Archive entries").rows.size());
    assertEquals(3, info.notes.size()); // one header label per note, so thousands would stall the UI
  }

  @Test
  public void everyTruncationIsHandled() {
    byte[] full = Fixtures.bytes("seq.keras");
    for (int n = 0; n < full.length; n += 3) {
      ModelInfo info = Fixtures.parse(Arrays.copyOf(full, n), "seq.keras");
      // the zip directory sits at the very end, so any cut is an error
      assertNotNull("cut at " + n, info.error);
    }
  }

  @Test
  public void notAZip() {
    assertTrue(Fixtures.parse("just text".getBytes(), "m.keras").error.contains("no zip end-of-directory record"));
    assertTrue(Fixtures.parse("\u0089HDF\r\n\u001a\nrest".getBytes(StandardCharsets.ISO_8859_1), "m.keras").error.contains("HDF5"));
  }

  private static int indexOf(byte[] hay, byte[] needle) {
    outer:
    for (int i = 0; i <= hay.length - needle.length; i++) {
      for (int j = 0; j < needle.length; j++) if (hay[i + j] != needle[j]) continue outer;
      return i;
    }
    return -1;
  }
}
