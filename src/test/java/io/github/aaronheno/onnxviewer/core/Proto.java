package io.github.aaronheno.onnxviewer.core;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;

/** Hand-writes protobuf wire format for tests (https://protobuf.dev/programming-guides/encoding/). */
final class Proto {
  private final ByteArrayOutputStream out = new ByteArrayOutputStream();

  Proto varint(int field, long v) {
    tag(field, 0);
    raw(v);
    return this;
  }

  Proto f32(int field, float v) {
    tag(field, 5);
    int bits = Float.floatToIntBits(v);
    for (int k = 0; k < 4; k++) out.write(bits >>> (8 * k));
    return this;
  }

  Proto bytes(int field, byte[] b) {
    tag(field, 2);
    raw(b.length);
    out.writeBytes(b);
    return this;
  }

  Proto str(int field, String s) {
    return bytes(field, s.getBytes(StandardCharsets.UTF_8));
  }

  Proto msg(int field, Proto p) {
    return bytes(field, p.toBytes());
  }

  Proto packed(int field, long... values) {
    Proto p = new Proto();
    for (long v : values) p.raw(v);
    return bytes(field, p.toBytes());
  }

  /** Raw bytes, for writing invalid data on purpose. */
  Proto raw(byte... b) {
    out.writeBytes(b);
    return this;
  }

  Proto tag(int field, int wire) {
    raw(((long) field << 3) | wire);
    return this;
  }

  Proto raw(long v) {
    while ((v & ~0x7FL) != 0) {
      out.write((int) ((v & 0x7F) | 0x80));
      v >>>= 7;
    }
    out.write((int) v);
    return this;
  }

  byte[] toBytes() {
    return out.toByteArray();
  }

  /** A ValueInfoProto for a tensor with the given dims; strings become dim_param, numbers dim_value. */
  static Proto tensorValue(String name, int elemType, Object... dims) {
    Proto shape = new Proto();
    for (Object d : dims) {
      Proto dim = new Proto();
      if (d instanceof String s) dim.str(2, s);
      else if (d != null) dim.varint(1, ((Number) d).longValue());
      shape.msg(1, dim);
    }
    Proto tensor = new Proto().varint(1, elemType).msg(2, shape);
    return new Proto().str(1, name).msg(2, new Proto().msg(1, tensor));
  }
}
