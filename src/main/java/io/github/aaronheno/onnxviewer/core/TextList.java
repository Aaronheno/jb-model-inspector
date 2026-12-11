package io.github.aaronheno.onnxviewer.core;

/** Comma-separated text that keeps the first {@code max} items and counts the rest. */
final class TextList {
  private final StringBuilder text = new StringBuilder();
  private final int max;
  private int size;
  private long extra;

  TextList(int max) {
    this.max = max;
  }

  boolean full() {
    return size >= max;
  }

  boolean isEmpty() {
    return size == 0 && extra == 0;
  }

  void add(String item) {
    if (full()) {
      extra++;
      return;
    }
    if (size++ > 0) text.append(", ");
    text.append(item);
  }

  @Override
  public String toString() {
    return extra == 0 ? text.toString() : text + ", ... (+" + ModelInfo.count(extra) + " more)";
  }
}
