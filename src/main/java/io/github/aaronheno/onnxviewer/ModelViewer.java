package io.github.aaronheno.onnxviewer;

import com.intellij.openapi.util.text.StringUtil;
import com.intellij.ui.DocumentAdapter;
import com.intellij.ui.OnePixelSplitter;
import com.intellij.ui.ScrollPaneFactory;
import com.intellij.ui.SearchTextField;
import com.intellij.ui.components.JBLabel;
import com.intellij.ui.components.JBTabbedPane;
import com.intellij.ui.table.JBTable;
import com.intellij.util.ui.JBFont;
import com.intellij.util.ui.JBUI;
import com.intellij.util.ui.NamedColorUtil;
import com.intellij.util.ui.UIUtil;
import io.github.aaronheno.onnxviewer.core.ModelInfo;
import java.awt.BorderLayout;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import com.intellij.ui.components.panels.VerticalLayout;
import javax.swing.JComponent;
import javax.swing.JPanel;
import javax.swing.RowFilter;
import javax.swing.event.DocumentEvent;
import javax.swing.table.AbstractTableModel;
import javax.swing.table.DefaultTableCellRenderer;
import javax.swing.table.TableColumn;
import javax.swing.table.TableModel;
import javax.swing.table.TableRowSorter;

/** Summary header, filter field and one tab per group of tables; every table sorts by clicking its header. */
final class ModelViewer extends JPanel {
  final JBTabbedPane tabs = new JBTabbedPane();
  final SearchTextField filter = new SearchTextField(false);
  private final List<TableRowSorter<TableModel>> sorters = new ArrayList<>();

  ModelViewer(ModelInfo info) {
    super(new BorderLayout());
    add(header(info), BorderLayout.NORTH);

    ModelInfo.Table properties = new ModelInfo.Table("Overview", "Properties", "Property", "Value");
    info.overview.forEach(properties::row);
    Map<String, List<ModelInfo.Table>> byTab = new LinkedHashMap<>();
    if (!properties.rows.isEmpty()) byTab.computeIfAbsent(properties.tab, k -> new ArrayList<>()).add(properties);
    for (ModelInfo.Table t : info.tables) byTab.computeIfAbsent(t.tab, k -> new ArrayList<>()).add(t);
    byTab.forEach((tab, tables) -> tabs.addTab(tab, stack(tables)));
    if (tabs.getTabCount() > 0) add(tabs, BorderLayout.CENTER);

    filter.addDocumentListener(new DocumentAdapter() {
      @Override
      protected void textChanged(DocumentEvent e) {
        String text = filter.getText().trim();
        RowFilter<TableModel, Integer> f = text.isEmpty() ? null : RowFilter.regexFilter("(?i)" + Pattern.quote(text));
        sorters.forEach(s -> s.setRowFilter(f));
      }
    });
  }

  private JComponent header(ModelInfo info) {
    JPanel lines = new JPanel(new VerticalLayout(JBUI.scale(4), VerticalLayout.FILL)); // full-width lines
    JBLabel title = new JBLabel(info.summary.isEmpty() ? info.format : info.summary);
    title.setFont(JBFont.label().biggerOn(2).asBold());
    lines.add(title);
    for (String note : info.notes) {
      JBLabel label = new JBLabel();
      label.putClientProperty("html.disable", Boolean.TRUE); // notes quote file content, which must not be read as HTML
      label.setText(note);
      label.setForeground(UIUtil.getContextHelpForeground());
      lines.add(label);
    }
    if (info.error != null) {
      // a copyable JBLabel shows its text in an HTML pane, so the error (which can quote the file) is escaped
      JBLabel error = new JBLabel(StringUtil.escapeXmlEntities(info.error));
      error.setForeground(NamedColorUtil.getErrorForeground());
      error.setCopyable(true);
      error.getAccessibleContext().setAccessibleName(info.error); // screen readers get the text, not its escapes
      lines.add(error);
    }
    JPanel search = new JPanel(new BorderLayout());
    search.add(filter, BorderLayout.NORTH);
    filter.getTextEditor().getEmptyText().setText("Filter rows");
    filter.setPreferredSize(JBUI.size(260, filter.getPreferredSize().height));

    JPanel header = new JPanel(new BorderLayout(JBUI.scale(16), 0));
    header.setBorder(JBUI.Borders.empty(10, 12));
    header.add(lines, BorderLayout.CENTER);
    header.add(search, BorderLayout.EAST);
    return header;
  }

  /** One table fills the tab; more are stacked in splitters, the first (a small summary) getting less room. */
  private JComponent stack(List<ModelInfo.Table> tables) {
    JComponent result = section(tables.get(tables.size() - 1));
    for (int i = tables.size() - 2; i >= 0; i--) {
      OnePixelSplitter split = new OnePixelSplitter(true, 0.3f);
      split.setFirstComponent(section(tables.get(i)));
      split.setSecondComponent(result);
      result = split;
    }
    return result;
  }

  private JComponent section(ModelInfo.Table t) {
    JBTable table = new JBTable(new Model(t));
    // cells hold names from the file: a value starting with <html> would be rendered, and its <img src> fetched
    DefaultTableCellRenderer plain = new DefaultTableCellRenderer();
    plain.putClientProperty("html.disable", Boolean.TRUE);
    table.setDefaultRenderer(Object.class, plain);
    TableRowSorter<TableModel> sorter = new TableRowSorter<>(table.getModel());
    table.setRowSorter(sorter);
    sorters.add(sorter);
    fitColumns(table);

    String caption = t.title + " (" + ModelInfo.count(t.rows.size()) + ")";
    if (t.dropped > 0) caption = t.title + " (showing the first " + ModelInfo.count(t.rows.size()) + " of " + ModelInfo.count(t.rows.size() + t.dropped) + ")";
    JBLabel label = new JBLabel(caption);
    label.setFont(JBFont.label().asBold());
    label.setBorder(JBUI.Borders.empty(6, 8));
    JPanel panel = new JPanel(new BorderLayout());
    panel.add(label, BorderLayout.NORTH);
    panel.add(ScrollPaneFactory.createScrollPane(table), BorderLayout.CENTER);
    return panel;
  }

  /** Sizes columns to their header and the first rows, so short columns stay narrow and text columns get the room. */
  private static void fitColumns(JBTable table) {
    int rows = Math.min(table.getRowCount(), 200);
    for (int c = 0; c < table.getColumnCount(); c++) {
      TableColumn column = table.getColumnModel().getColumn(c);
      int width = table.getTableHeader().getDefaultRenderer()
          .getTableCellRendererComponent(table, column.getHeaderValue(), false, false, -1, c).getPreferredSize().width;
      for (int r = 0; r < rows; r++) {
        width = Math.max(width, table.prepareRenderer(table.getCellRenderer(r, c), r, c).getPreferredSize().width);
      }
      column.setPreferredWidth(Math.min(width + JBUI.scale(12), JBUI.scale(520)));
    }
  }

  /** Columns holding only numbers report Long, so the row sorter compares them numerically. */
  private static final class Model extends AbstractTableModel {
    private final ModelInfo.Table table;
    private final boolean[] numeric;

    Model(ModelInfo.Table table) {
      this.table = table;
      numeric = new boolean[table.columns.length];
      for (int c = 0; c < numeric.length; c++) {
        boolean any = false;
        boolean all = true;
        for (Object[] row : table.rows) {
          Object v = c < row.length ? row[c] : null;
          if (v == null) continue;
          any = true;
          all &= v instanceof Number;
        }
        numeric[c] = any && all;
      }
    }

    @Override
    public int getRowCount() {
      return table.rows.size();
    }

    @Override
    public int getColumnCount() {
      return table.columns.length;
    }

    @Override
    public String getColumnName(int column) {
      return table.columns[column];
    }

    @Override
    public Class<?> getColumnClass(int column) {
      return numeric[column] ? Long.class : String.class;
    }

    @Override
    public Object getValueAt(int row, int column) {
      Object[] cells = table.rows.get(row);
      Object v = column < cells.length ? cells[column] : null;
      if (numeric[column]) return v == null ? null : ((Number) v).longValue();
      return v == null ? "" : v.toString();
    }
  }
}
