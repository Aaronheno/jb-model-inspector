package io.github.aaronheno.onnxviewer.core;

import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Random-access little-endian reads over a file or a byte array. A file is read through a 64 KB window, so
 * skipping over tensor data costs nothing and a large model is never loaded into memory. Every read is
 * bounds-checked and fails with a {@link FormatException} at the offending offset.
 */
public final class ByteInput implements Closeable {
  private static final int WINDOW = 1 << 16;

  private final FileChannel channel; // null when backed by an array; the window then covers the whole array
  private final long size;
  private ByteBuffer window;
  private long windowStart;

  private ByteInput(FileChannel channel, long size, ByteBuffer window) {
    this.channel = channel;
    this.size = size;
    this.window = window.order(ByteOrder.LITTLE_ENDIAN);
  }

  public static ByteInput of(byte[] bytes) {
    return new ByteInput(null, bytes.length, ByteBuffer.wrap(bytes));
  }

  public static ByteInput open(Path path) throws IOException {
    FileChannel channel = FileChannel.open(path, StandardOpenOption.READ);
    return new ByteInput(channel, channel.size(), ByteBuffer.allocate(0));
  }

  public long size() {
    return size;
  }

  // at() may replace the window, so it must run before `window` is read: never write window.get(at(...)).

  public int u8(long pos) {
    int i = at(pos, 1);
    return window.get(i) & 0xFF;
  }

  public int u16(long pos) {
    int i = at(pos, 2);
    return window.getShort(i) & 0xFFFF;
  }

  public int i32(long pos) {
    int i = at(pos, 4);
    return window.getInt(i);
  }

  public long u32(long pos) {
    return i32(pos) & 0xFFFFFFFFL;
  }

  public long i64(long pos) {
    int i = at(pos, 8);
    return window.getLong(i);
  }

  public float f32(long pos) {
    int i = at(pos, 4);
    return window.getFloat(i);
  }

  public byte[] bytes(long pos, int len) {
    check(pos, len);
    byte[] out = new byte[len];
    if (channel == null || len <= WINDOW) {
      int i = at(pos, len);
      window.get(i, out);
    } else {
      read(ByteBuffer.wrap(out), pos);
    }
    return out;
  }

  private void check(long pos, long len) {
    if (pos < 0 || len < 0 || len > size - pos) {
      throw new FormatException(pos, "unexpected end of file: needed " + len + " bytes at byte " + pos
          + ", but the file is " + size + " bytes (truncated or not this format?)");
    }
  }

  /** Index into {@link #window} where {@code len} bytes at {@code pos} start, refilling the window if needed. */
  private int at(long pos, int len) {
    check(pos, len);
    long rel = pos - windowStart;
    if (rel < 0 || rel + len > window.limit()) {
      ByteBuffer next = ByteBuffer.allocate((int) Math.min(WINDOW, size - pos)).order(ByteOrder.LITTLE_ENDIAN);
      read(next, pos);
      window = next.flip();
      windowStart = pos;
      rel = 0;
    }
    return (int) rel;
  }

  private void read(ByteBuffer into, long pos) {
    try {
      while (into.hasRemaining()) {
        if (channel.read(into, pos + into.position()) < 0) {
          throw new FormatException(pos + into.position(), "the file ended early (was it changed on disk?)");
        }
      }
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  @Override
  public void close() throws IOException {
    if (channel != null) channel.close();
  }
}
