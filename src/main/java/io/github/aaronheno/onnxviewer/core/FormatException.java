package io.github.aaronheno.onnxviewer.core;

/** The file is malformed or truncated. {@link #offset} is the byte where reading stopped, or -1 when unknown. */
public final class FormatException extends RuntimeException {
  public final long offset;

  public FormatException(long offset, String message) {
    super(message);
    this.offset = offset;
  }
}
