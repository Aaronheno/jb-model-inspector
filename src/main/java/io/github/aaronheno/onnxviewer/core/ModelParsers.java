package io.github.aaronheno.onnxviewer.core;

import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/** Picks the parser for a file and turns any failure into {@link ModelInfo#error}, keeping what was read. */
public final class ModelParsers {
  private ModelParsers() {}

  public static ModelInfo parse(ByteInput in, String fileName) {
    byte[] head = in.bytes(0, (int) Math.min(64, in.size()));
    String text = new String(head, StandardCharsets.ISO_8859_1);
    String lower = fileName.toLowerCase(Locale.ROOT);
    // the content wins over the extension, so a misnamed file still opens with the right parser
    String format = text.startsWith("PK\3\4") || text.startsWith("PK\5\6") ? "Keras"
        : text.length() >= 8 && text.startsWith("TFL3", 4) ? "TFLite"
        : lower.endsWith(".tflite") ? "TFLite" : lower.endsWith(".keras") ? "Keras" : "ONNX";
    ModelInfo info = new ModelInfo(format);
    try {
      if (in.size() == 0) throw new FormatException(-1, "the file is empty.");
      if (text.startsWith("version https://git-lfs")) {
        throw new FormatException(-1, "this is a Git LFS pointer file, not the model itself. Run \"git lfs pull\" to download the model.");
      }
      if (text.startsWith("\u0089HDF\r\n\u001a\n")) {
        throw new FormatException(-1, "this is an HDF5 file (the legacy Keras .h5 format), which this viewer does not read.");
      }
      switch (format) {
        case "TFLite" -> TfliteParser.parse(in, info);
        case "Keras" -> KerasParser.parse(in, info);
        default -> OnnxParser.parse(in, info);
      }
    } catch (FormatException e) {
      info.error = (e.offset >= 0 ? "Stopped at byte " + ModelInfo.count(e.offset) + ": " : "Stopped: ") + e.getMessage();
    } catch (UncheckedIOException e) {
      info.error = "Stopped: could not read the file: " + e.getCause().getMessage();
    } catch (RuntimeException | StackOverflowError e) {
      info.error = "Stopped: unexpected " + e;
    }
    return info;
  }
}
