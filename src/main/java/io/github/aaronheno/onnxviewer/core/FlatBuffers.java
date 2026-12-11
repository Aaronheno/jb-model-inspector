package io.github.aaronheno.onnxviewer.core;

import java.nio.charset.StandardCharsets;

/**
 * Minimal FlatBuffers reader (https://flatbuffers.dev/internals/): tables with vtables, offsets, vectors and
 * strings. Every position is bounds-checked by {@link ByteInput}. FlatBuffers can point many offsets at the
 * same data, so every vector element visited and every vector and string materialised is charged against a
 * budget proportional to the file size; a file that tries to make the reader do far more work than its size
 * justifies is stopped.
 */
final class FlatBuffers {
  static final int MAX_VECTOR = 10_000_000;

  final ByteInput in;
  private long budget;

  FlatBuffers(ByteInput in) {
    this.in = in;
    // an honest file visits each entry once, at well under one unit per byte, so 4x leaves wide headroom
    this.budget = 4L * in.size() + (1 << 20);
  }

  long root() {
    return ref(0);
  }

  /** Position of field {@code index} of the table at {@code table}, or -1 when the field is absent. */
  long field(long table, int index) {
    long vtable = table - in.i32(table);
    if (vtable < 0 || vtable > in.size() - 4) throw new FormatException(table, "table points to a vtable outside the file");
    int vtableSize = in.u16(vtable);
    int slot = 4 + 2 * index;
    if (slot + 2 > vtableSize) return -1;
    int offset = in.u16(vtable + slot);
    return offset == 0 ? -1 : table + offset;
  }

  /** Follows the unsigned offset stored at {@code pos}. */
  long ref(long pos) {
    long target = pos + in.u32(pos);
    if (target >= in.size()) throw new FormatException(pos, "offset points past the end of the file");
    return target;
  }

  /** The table, vector or string referenced by a field, or -1 when absent. */
  long ref(long table, int index) {
    long f = field(table, index);
    return f < 0 ? -1 : ref(f);
  }

  long u32(long table, int index, long def) {
    long f = field(table, index);
    return f < 0 ? def : in.u32(f);
  }

  int i32(long table, int index, int def) {
    long f = field(table, index);
    return f < 0 ? def : in.i32(f);
  }

  long i64(long table, int index, long def) {
    long f = field(table, index);
    return f < 0 ? def : in.i64(f);
  }

  int u8(long table, int index, int def) {
    long f = field(table, index);
    return f < 0 ? def : in.u8(f);
  }

  /**
   * Element count of the vector at {@code vector} (-1 means absent: 0), checked to fit in the file. Vectors of
   * wider elements are also capped at {@link #MAX_VECTOR}, since callers allocate arrays of that length.
   */
  int length(long vector, int elementSize) {
    if (vector < 0) return 0;
    long n = in.u32(vector);
    if ((elementSize > 1 && n > MAX_VECTOR) || n * elementSize > in.size() - vector - 4) {
      throw new FormatException(vector, "a list claims " + n + " entries, more than the file can hold");
    }
    return (int) n;
  }

  /** Position of the table that element {@code k} of a vector of tables points to. */
  long element(long vector, int k) {
    charge(vector, 0); // every element may point at the same table, so visits are charged, not distinct data
    return ref(vector + 4 + 4L * k);
  }

  int[] ints(long table, int index) {
    long v = ref(table, index);
    int n = length(v, 4);
    charge(v, n);
    int[] out = new int[n];
    for (int k = 0; k < n; k++) out[k] = in.i32(v + 4 + 4L * k);
    return out;
  }

  String string(long table, int index, int max) {
    long s = ref(table, index);
    return s < 0 ? "" : string(s, max);
  }

  String string(long s, int max) {
    long n = in.u32(s);
    int take = (int) Math.min(n, max);
    charge(s, take);
    String text = new String(in.bytes(s + 4, take), StandardCharsets.UTF_8);
    return n > max ? text + "..." : text;
  }

  void charge(long pos, long amount) {
    in.checkCancelled();
    budget -= amount + 1;
    if (budget < 0) {
      throw new FormatException(pos, "the file refers to the same data far more often than its size allows (corrupt or hostile file)");
    }
  }
}
