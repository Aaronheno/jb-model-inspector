package io.github.aaronheno.onnxviewer.core;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

/**
 * Reads a zip archive's central directory (PKWARE APPNOTE 6.3.10, including ZIP64) and extracts single small
 * entries, so the large weights entry of a .keras file is listed but never read.
 */
final class ZipReader {
  record Entry(String name, int method, long compressedSize, long size, long localHeader) {}

  private static final long U32 = 0xFFFFFFFFL;

  static List<Entry> entries(ByteInput in) {
    long eocd = -1;
    long tailStart = Math.max(0, in.size() - 22 - 65535); // the end record is followed by at most a 64 KB comment
    byte[] tail = in.bytes(tailStart, (int) (in.size() - tailStart));
    for (int k = tail.length - 22; k >= 0; k--) {
      if (tail[k] == 'P' && tail[k + 1] == 'K' && tail[k + 2] == 5 && tail[k + 3] == 6) {
        eocd = tailStart + k;
        break;
      }
    }
    if (eocd < 0) throw new FormatException(Math.max(0, in.size() - 22), "no zip end-of-directory record found (not a zip archive, or truncated)");
    long total = in.u16(eocd + 10);
    long dirSize = in.u32(eocd + 12);
    long dirStart = in.u32(eocd + 16);
    if (total == 0xFFFF || dirSize == U32 || dirStart == U32) {
      long locator = eocd - 20;
      if (locator < 0 || in.i32(locator) != 0x07064b50) throw new FormatException(eocd, "ZIP64 archive without a ZIP64 locator");
      long record = in.i64(locator + 8);
      if (record < 0 || in.i32(record) != 0x06064b50) throw new FormatException(locator, "ZIP64 end record not found");
      total = in.i64(record + 32);
      dirSize = in.i64(record + 40);
      dirStart = in.i64(record + 48);
    }
    if (dirStart < 0 || dirSize < 0 || dirSize > in.size() - dirStart || total < 0 || total > dirSize / 46) {
      throw new FormatException(eocd, "zip directory does not fit in the file (truncated archive?)");
    }
    if (total > ModelInfo.MAX_ROWS) throw new FormatException(eocd, "the archive lists " + ModelInfo.count(total) + " entries, more than the " + ModelInfo.count(ModelInfo.MAX_ROWS) + " this viewer reads");
    List<Entry> entries = new ArrayList<>();
    long p = dirStart;
    for (long k = 0; k < total; k++) {
      in.checkCancelled();
      if (in.i32(p) != 0x02014b50) throw new FormatException(p, "bad zip directory entry");
      int method = in.u16(p + 10);
      long compressed = in.u32(p + 20);
      long size = in.u32(p + 24);
      int nameLen = in.u16(p + 28);
      int extraLen = in.u16(p + 30);
      int commentLen = in.u16(p + 32);
      long local = in.u32(p + 42);
      // shortcut: names are decoded as UTF-8 even without the UTF-8 flag, fine for Keras-written archives
      String name = new String(in.bytes(p + 46, nameLen), StandardCharsets.UTF_8);
      for (long x = p + 46 + nameLen, xEnd = x + extraLen; x + 4 <= xEnd; ) {
        int id = in.u16(x);
        int len = in.u16(x + 2);
        if (id == 0x0001) { // ZIP64 extended information: only the fields that overflowed, in this order
          long f = x + 4;
          if (size == U32) { size = in.i64(f); f += 8; }
          if (compressed == U32) { compressed = in.i64(f); f += 8; }
          if (local == U32) local = in.i64(f);
        }
        x += 4 + len;
      }
      entries.add(new Entry(name, method, compressed, size, local));
      p += 46L + nameLen + extraLen + commentLen;
    }
    return entries;
  }

  /** The uncompressed bytes of a stored or deflated entry, refusing entries larger than {@code max}. */
  static byte[] read(ByteInput in, Entry e, int max) {
    long h = e.localHeader();
    if (h < 0 || in.i32(h) != 0x04034b50) throw new FormatException(h, "bad zip local header for " + e.name());
    if (e.size() < 0 || e.size() > max || e.compressedSize() < 0 || e.compressedSize() > max) {
      throw new FormatException(h, e.name() + " is " + e.size() + " bytes, more than the " + max + " this viewer reads");
    }
    long data = h + 30 + in.u16(h + 26) + in.u16(h + 28);
    byte[] raw = in.bytes(data, (int) e.compressedSize());
    if (e.method() == 0) return raw;
    if (e.method() != 8) throw new FormatException(h, e.name() + " uses unsupported zip compression method " + e.method());
    Inflater inflater = new Inflater(true);
    try {
      inflater.setInput(raw);
      byte[] out = new byte[(int) e.size()];
      int n = 0;
      while (n < out.length && !inflater.finished()) {
        int got = inflater.inflate(out, n, out.length - n);
        if (got == 0 && (inflater.needsInput() || inflater.needsDictionary())) break;
        n += got;
      }
      if (n != out.length) throw new FormatException(data, e.name() + " inflated to " + n + " bytes, expected " + out.length);
      return out;
    } catch (DataFormatException ex) {
      throw new FormatException(data, e.name() + " is not valid deflate data: " + ex.getMessage());
    } finally {
      inflater.end();
    }
  }
}
