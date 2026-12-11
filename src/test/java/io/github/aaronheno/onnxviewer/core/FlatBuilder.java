package io.github.aaronheno.onnxviewer.core;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * Lays out FlatBuffers by hand for tests, front to back. Each table gets its own vtable placed just before it,
 * and every field is a 4-byte slot. Offsets (to tables, vectors, strings) must point forward, so a field is
 * written as a placeholder and {@link #link} fills it in once the target exists.
 */
final class FlatBuilder {
  private final ByteBuffer b = ByteBuffer.allocate(1 << 22).order(ByteOrder.LITTLE_ENDIAN);

  FlatBuilder(String identifier) {
    b.putInt(0); // root offset, set by root()
    b.put(identifier.getBytes(java.nio.charset.StandardCharsets.ISO_8859_1));
  }

  /** A table with {@code fields} 4-byte slots holding {@code values}; returns its position. */
  int table(int... values) {
    int vtable = b.position();
    b.putShort((short) (4 + 2 * values.length));
    b.putShort((short) (4 + 4 * values.length));
    for (int k = 0; k < values.length; k++) b.putShort((short) (4 + 4 * k));
    align();
    int table = b.position();
    b.putInt(table - vtable);
    for (int v : values) b.putInt(v);
    return table;
  }

  /** Position of slot {@code k} of a table built by {@link #table}. */
  static int slot(int table, int k) {
    return table + 4 + 4 * k;
  }

  int ints(int... values) {
    align();
    int at = b.position();
    b.putInt(values.length);
    for (int v : values) b.putInt(v);
    return at;
  }

  int string(String s) {
    align();
    int at = b.position();
    byte[] bytes = s.getBytes(java.nio.charset.StandardCharsets.UTF_8);
    b.putInt(bytes.length);
    b.put(bytes);
    b.put((byte) 0);
    return at;
  }

  /** A vector of offsets to the given targets (which must come later); returns its position. */
  int vector(int count) {
    align();
    int at = b.position();
    b.putInt(count);
    for (int k = 0; k < count; k++) b.putInt(0);
    return at;
  }

  static int element(int vector, int k) {
    return vector + 4 + 4 * k;
  }

  void link(int fieldPos, int target) {
    b.putInt(fieldPos, target - fieldPos);
  }

  void put(int pos, int value) {
    b.putInt(pos, value);
  }

  void root(int table) {
    b.putInt(0, table);
  }

  private void align() {
    while (b.position() % 4 != 0) b.put((byte) 0);
  }

  byte[] toBytes() {
    return Arrays.copyOf(b.array(), b.position());
  }
}
