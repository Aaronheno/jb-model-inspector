package io.github.aaronheno.onnxviewer.core;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * What a parser read from a model file, already shaped for display: a one-line summary, overview properties,
 * notes, and tables grouped into tabs. Numeric cells are {@link Long} so the viewer can sort them as numbers.
 * When reading stopped early, {@link #error} says where and why, and everything before that point is kept.
 */
public final class ModelInfo {
  // shortcut: tables keep at most this many rows (counts stay exact), raise it if real models get close
  public static final int MAX_ROWS = 200_000;

  public final String format;
  public String summary = "";
  public String error;
  public final Map<String, String> overview = new LinkedHashMap<>();
  public final List<String> notes = new ArrayList<>();
  public final List<Table> tables = new ArrayList<>();

  public ModelInfo(String format) {
    this.format = format;
  }

  public Table table(String tab, String title, String... columns) {
    Table t = new Table(tab, title, columns);
    tables.add(t);
    return t;
  }

  public Table table(String title) {
    return tables.stream().filter(t -> t.title.equals(title)).findFirst().orElse(null);
  }

  public static final class Table {
    public final String tab;
    public final String title;
    public final String[] columns;
    public final List<Object[]> rows = new ArrayList<>();
    public long dropped;

    public Table(String tab, String title, String... columns) {
      this.tab = tab;
      this.title = title;
      this.columns = columns;
    }

    public void row(Object... cells) {
      if (rows.size() < MAX_ROWS) rows.add(cells);
      else dropped++;
    }

    /** First row whose cell in {@code column} equals {@code value}, or null. */
    public Object[] find(int column, Object value) {
      return rows.stream().filter(r -> value.equals(r[column])).findFirst().orElse(null);
    }
  }

  public static String count(long n) {
    return String.format(Locale.ROOT, "%,d", n);
  }

  public static String bytes(long n) {
    if (n < 1024) return n + " B";
    String[] units = {"KB", "MB", "GB", "TB"};
    double v = n;
    int u = -1;
    while (v >= 1024 && u < units.length - 1) {
      v /= 1024;
      u++;
    }
    return String.format(Locale.ROOT, v < 10 ? "%.2f %s" : "%.1f %s", v, units[u]);
  }

  /** Product of the dimensions, or null when a dimension is negative (unknown) or the product overflows. */
  static Long elements(long[] dims) {
    long n = 1;
    for (long d : dims) {
      if (d < 0) return null;
      try {
        n = Math.multiplyExact(n, d);
      } catch (ArithmeticException e) {
        return null;
      }
    }
    return n;
  }

  /** Compact float text: integral values without exponent noise, others as Java prints a float. */
  static String num(float f) {
    return f == Math.rint(f) && Math.abs(f) < 1e15 ? Long.toString((long) f) + ".0" : Float.toString(f);
  }
}
