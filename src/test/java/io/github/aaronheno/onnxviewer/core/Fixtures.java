package io.github.aaronheno.onnxviewer.core;

import static org.junit.Assert.assertNotNull;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Loads the fixtures written by tools/make_fixtures.py and the expectations the real libraries reported. */
final class Fixtures {
  private Fixtures() {}

  static byte[] bytes(String name) {
    try (InputStream in = Fixtures.class.getResourceAsStream("/fixtures/" + name)) {
      assertNotNull("missing fixture " + name, in);
      return in.readAllBytes();
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  static ModelInfo parse(String name) {
    return ModelParsers.parse(ByteInput.of(bytes(name)), name);
  }

  static ModelInfo parse(byte[] bytes, String name) {
    return ModelParsers.parse(ByteInput.of(bytes), name);
  }

  /** Rows of {@code <name>.expected.tsv} whose first field is {@code kind}, without that field. */
  static List<String[]> expected(String name, String kind) {
    List<String[]> out = new ArrayList<>();
    for (String line : new String(bytes(name + ".expected.tsv"), StandardCharsets.UTF_8).split("\n")) {
      String[] f = line.split("\t", -1);
      if (f[0].equals(kind)) out.add(Arrays.copyOfRange(f, 1, f.length));
    }
    return out;
  }

  static String expectedValue(String name, String kind) {
    return expected(name, kind).get(0)[0];
  }

  /** Column {@code c} of every row of a table, as strings. */
  static List<String> column(ModelInfo.Table t, int c) {
    return t.rows.stream().map(r -> String.valueOf(r[c])).toList();
  }
}
