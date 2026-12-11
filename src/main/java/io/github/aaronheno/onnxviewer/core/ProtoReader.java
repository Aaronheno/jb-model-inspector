package io.github.aaronheno.onnxviewer.core;

import java.nio.charset.StandardCharsets;
import java.util.function.DoubleConsumer;
import java.util.function.LongConsumer;

/**
 * Minimal protobuf wire-format reader over one message, i.e. the byte range [start, end). Length-delimited
 * fields are checked against the end of their enclosing message, so a hostile or truncated length stops
 * reading with a {@link FormatException} instead of reading past the data. An embedded message that is cut
 * short is still read up to the cut, so a truncated file shows everything before it. Bytes fields that are
 * not needed are skipped by length without being read.
 */
final class ProtoReader {
  private final ByteInput in;
  private final long start;
  private final long end;
  private long pos;
  private long claimed = -1; // length the message claimed, when that ran past its enclosing data
  private long claimedAt;
  int field;
  int wire;

  ProtoReader(ByteInput in, long start, long end) {
    this.in = in;
    this.start = start;
    this.pos = start;
    this.end = end;
  }

  long position() {
    return pos;
  }

  /** Reads the next field tag; false at the end of the message. */
  boolean next() {
    in.checkCancelled();
    if (pos >= end) {
      checkComplete();
      return false;
    }
    long tagPos = pos;
    long tag = varint();
    long number = tag >>> 3;
    wire = (int) (tag & 7);
    if (number == 0 || number > 0x1FFFFFFF) throw new FormatException(tagPos, "invalid field number " + number);
    if (wire != 0 && wire != 1 && wire != 2 && wire != 5) {
      throw new FormatException(tagPos, "unsupported wire type " + wire + " for field " + number);
    }
    field = (int) number;
    return true;
  }

  long varint() {
    long result = 0;
    for (int shift = 0; shift < 64; shift += 7) {
      if (pos >= end) throw new FormatException(pos, "number runs past the end of its message");
      int b = in.u8(pos++);
      result |= (long) (b & 0x7F) << shift;
      if ((b & 0x80) == 0) return result;
    }
    throw new FormatException(pos, "number is longer than 10 bytes");
  }

  long int64() {
    expect(0);
    return varint();
  }

  float float32() {
    expect(5);
    advance(4);
    return in.f32(pos - 4);
  }

  /** Sub-reader over an embedded message; this reader moves past it. A cut-short message reads up to the cut. */
  ProtoReader message() {
    expect(2);
    long at = pos;
    long len = varint();
    if (len < 0) throw new FormatException(at, "a field claims a negative length");
    long available = Math.min(len, end - pos);
    ProtoReader sub = new ProtoReader(in, pos, pos + available);
    if (len > available) {
      sub.claimed = len;
      sub.claimedAt = at;
    }
    pos += available;
    return sub;
  }

  private void checkComplete() {
    if (claimed >= 0) {
      throw new FormatException(end, "the field at byte " + ModelInfo.count(claimedAt) + " claims " + claimed
          + " bytes but only " + ModelInfo.count(end - start) + " remain (truncated or corrupt file?)");
    }
  }

  /** Skips a bytes field without reading it and returns its length. */
  long skipBytes() {
    long len = length();
    pos += len;
    return len;
  }

  /** A string field, cut to {@code max} bytes (the rest is skipped, not read). */
  String string(int max) {
    long len = length();
    String s = new String(in.bytes(pos, (int) Math.min(len, max)), StandardCharsets.UTF_8);
    pos += len;
    return len > max ? s + "..." : s;
  }

  void skip() {
    switch (wire) {
      case 0 -> varint();
      case 1 -> advance(8);
      case 2 -> skipBytes();
      default -> advance(4);
    }
  }

  /** A repeated varint field, packed or not. */
  void varints(LongConsumer out) {
    if (wire == 0) {
      out.accept(varint());
      return;
    }
    ProtoReader packed = message();
    while (packed.pos < packed.end) {
      in.checkCancelled(); // a packed field can be the whole file long
      out.accept(packed.varint());
    }
    packed.checkComplete();
  }

  /** A repeated float field, packed or not. */
  void floats(DoubleConsumer out) {
    if (wire == 5) {
      out.accept(float32());
      return;
    }
    ProtoReader packed = message();
    packed.wire = 5;
    while (packed.pos < packed.end) {
      in.checkCancelled();
      out.accept(packed.float32());
    }
    packed.checkComplete();
  }

  private long length() {
    expect(2);
    long at = pos;
    long len = varint();
    if (len < 0 || len > end - pos) {
      throw new FormatException(at, "a field claims " + len + " bytes but only " + (end - pos)
          + " remain in its message (truncated or corrupt file?)");
    }
    return len;
  }

  private void advance(int n) {
    if (n > end - pos) throw new FormatException(pos, "value runs past the end of its message");
    pos += n;
  }

  private void expect(int expected) {
    if (wire != expected) {
      throw new FormatException(pos, "field " + field + " has wire type " + wire + ", expected " + expected
          + " (not an ONNX file, or a corrupt one)");
    }
  }
}
