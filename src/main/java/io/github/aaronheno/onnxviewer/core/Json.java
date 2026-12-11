package io.github.aaronheno.onnxviewer.core;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Minimal JSON reader (RFC 8259) producing Map, List, String, Long, Double, Boolean and null. It also accepts
 * NaN, Infinity and -Infinity, which Python's json module writes. Nesting is capped to keep recursion bounded.
 */
final class Json {
  private static final int MAX_DEPTH = 256;
  private final String s;
  private final String source;
  private int i;

  private Json(String s, String source) {
    this.s = s;
    this.source = source;
  }

  static Object parse(String text, String source) {
    Json j = new Json(text, source);
    Object v = j.value(0);
    j.ws();
    if (j.i < text.length()) throw j.error("unexpected text after the JSON value");
    return v;
  }

  private Object value(int depth) {
    if (depth > MAX_DEPTH) throw error("nested more than " + MAX_DEPTH + " levels deep");
    ws();
    if (i >= s.length()) throw error("unexpected end of JSON");
    char c = s.charAt(i);
    switch (c) {
      case '{' -> {
        i++;
        Map<String, Object> map = new LinkedHashMap<>();
        if (peek('}')) return map;
        do {
          ws();
          if (i >= s.length() || s.charAt(i) != '"') throw error("expected a string key");
          String key = string();
          ws();
          expect(':');
          map.put(key, value(depth + 1));
        } while (peek(','));
        expect('}');
        return map;
      }
      case '[' -> {
        i++;
        List<Object> list = new ArrayList<>();
        if (peek(']')) return list;
        do list.add(value(depth + 1));
        while (peek(','));
        expect(']');
        return list;
      }
      case '"' -> {
        return string();
      }
      default -> {
        for (String word : new String[] {"true", "false", "null", "NaN", "Infinity", "-Infinity"}) {
          if (s.startsWith(word, i)) {
            i += word.length();
            return switch (word) {
              case "true" -> Boolean.TRUE;
              case "false" -> Boolean.FALSE;
              case "null" -> null;
              case "NaN" -> Double.NaN;
              case "Infinity" -> Double.POSITIVE_INFINITY;
              default -> Double.NEGATIVE_INFINITY;
            };
          }
        }
        return number();
      }
    }
  }

  private Object number() {
    int start = i;
    while (i < s.length() && "+-0123456789.eE".indexOf(s.charAt(i)) >= 0) i++;
    String n = s.substring(start, i);
    try {
      if (n.matches("-?\\d{1,18}")) return Long.parseLong(n);
      return Double.parseDouble(n);
    } catch (NumberFormatException e) {
      i = start;
      throw error("unexpected character '" + (start < s.length() ? s.charAt(start) : ' ') + "'");
    }
  }

  private String string() {
    i++; // opening quote
    StringBuilder b = new StringBuilder();
    while (true) {
      if (i >= s.length()) throw error("unterminated string");
      char c = s.charAt(i++);
      if (c == '"') return b.toString();
      if (c != '\\') {
        b.append(c);
        continue;
      }
      if (i >= s.length()) throw error("unterminated string");
      char e = s.charAt(i++);
      switch (e) {
        case 'n' -> b.append('\n');
        case 't' -> b.append('\t');
        case 'r' -> b.append('\r');
        case 'b' -> b.append('\b');
        case 'f' -> b.append('\f');
        case 'u' -> {
          if (i + 4 > s.length()) throw error("bad \\u escape");
          try {
            b.append((char) Integer.parseInt(s.substring(i, i + 4), 16));
          } catch (NumberFormatException ex) {
            throw error("bad \\u escape");
          }
          i += 4;
        }
        default -> b.append(e); // \" \\ \/
      }
    }
  }

  private void ws() {
    while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++;
  }

  private boolean peek(char c) {
    ws();
    if (i < s.length() && s.charAt(i) == c) {
      i++;
      return true;
    }
    return false;
  }

  private void expect(char c) {
    if (!peek(c)) throw error("expected '" + c + "'");
  }

  private FormatException error(String message) {
    return new FormatException(-1, source + ": " + message + " at character " + i);
  }
}
