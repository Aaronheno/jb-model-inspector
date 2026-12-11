package io.github.aaronheno.onnxviewer;

import com.intellij.testFramework.fixtures.BasePlatformTestCase;
import com.intellij.ui.ComponentUtil;
import com.intellij.util.ui.UIUtil;
import javax.swing.JComponent;
import javax.swing.JEditorPane;
import javax.swing.JLabel;
import javax.swing.JScrollPane;
import javax.swing.JTable;
import javax.swing.plaf.basic.BasicHTML;
import io.github.aaronheno.onnxviewer.core.ByteInput;
import io.github.aaronheno.onnxviewer.core.ModelInfo;
import io.github.aaronheno.onnxviewer.core.ModelParsers;
import java.awt.Component;
import java.awt.Container;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Set;
import javax.imageio.ImageIO;

/**
 * Lays the viewer out at 1100x700 in the headless test IDE and paints it to store/renders/*.png, so the layout
 * can be checked by eye. The assertions only prove something was painted; the PNGs are for people.
 */
public class ViewerRenderTest extends BasePlatformTestCase {
  public void testRenderViewerToPng() throws IOException {
    render("tiny.onnx", 0, "Overview", "onnx-overview.png");
    render("tiny.onnx", 0, "Operators", "onnx-operators.png");
    render("quant.tflite", 0, "Tensors", "tflite-tensors.png");
    render("tiny.keras", 0, "Layers", "keras-layers.png");
    render("tiny.onnx", 700, "Operators", "onnx-truncated.png");
  }

  /** Text from the file must never reach Swing's HTML renderer: an {@code <img src>} there makes the IDE fetch the URL. */
  public void testFileTextIsNeverRenderedAsHtml() {
    ModelInfo info = new ModelInfo("ONNX");
    info.notes.add("<html><b>note</b>");
    info.overview.put("<html><b>key</b>", "<html><b>producer</b>");
    info.table("Operators", "Nodes", "#", "Name").row(0L, "<html><b>node</b>");
    ModelViewer viewer = new ModelViewer(info);
    int cells = 0;
    for (JTable table : UIUtil.uiTraverser(viewer).filter(JTable.class)) {
      for (int r = 0; r < table.getRowCount(); r++) {
        for (int c = 0; c < table.getColumnCount(); c++) {
          JComponent cell = (JComponent) table.prepareRenderer(table.getCellRenderer(r, c), r, c);
          assertNull(table.getValueAt(r, c) + " is rendered as HTML", cell.getClientProperty(BasicHTML.propertyKey));
          cells++;
        }
      }
    }
    assertEquals(4, cells);
    for (JLabel label : UIUtil.uiTraverser(viewer).filter(JLabel.class)) {
      assertNull(label.getText() + " is rendered as HTML", label.getClientProperty(BasicHTML.propertyKey));
    }
  }

  /** The error label is copyable, and a copyable JBLabel shows its text in an HTML pane: the error can quote the file. */
  public void testErrorTextIsNotRenderedAsHtml() throws Exception {
    byte[] bytes = {0, 0, 0, 0, '<', 'h', '1', '>'}; // a TFLite file identifier is quoted in the error
    ModelInfo info = ModelParsers.parse(ByteInput.of(bytes), "m.tflite");
    assertTrue(info.error, info.error.contains("\"<h1>\""));
    JEditorPane pane = UIUtil.uiTraverser(new ModelViewer(info)).filter(JEditorPane.class).first();
    assertNotNull(pane);
    String shown = pane.getDocument().getText(0, pane.getDocument().getLength());
    assertTrue(shown, shown.contains("\"<h1>\""));
  }

  /** Renders {@code fixture}, cut to {@code cut} bytes when cut > 0, with {@code tab} selected. */
  private static void render(String fixture, int cut, String tab, String png) throws IOException {
    byte[] bytes = Files.readAllBytes(Path.of("src/test/resources/fixtures", fixture));
    if (cut > 0) bytes = java.util.Arrays.copyOf(bytes, cut);
    ModelInfo info = ModelParsers.parse(ByteInput.of(bytes), fixture);
    assertEquals(cut > 0, info.error != null);
    ModelViewer viewer = new ModelViewer(info);
    int index = viewer.tabs.indexOfTab(tab);
    assertTrue(tab, index >= 0);
    viewer.tabs.setSelectedIndex(index);

    // A shown table puts its header into its scroll pane in addNotify(), which needs a window here; do that step directly.
    for (JTable table : UIUtil.uiTraverser(viewer).filter(JTable.class)) {
      JScrollPane scroll = ComponentUtil.getParentOfType(JScrollPane.class, table);
      if (scroll != null) scroll.setColumnHeaderView(table.getTableHeader());
    }
    viewer.setSize(1100, 700);
    layout(viewer);
    BufferedImage image = new BufferedImage(1100, 700, BufferedImage.TYPE_INT_RGB);
    Graphics2D g = image.createGraphics();
    g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
    g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
    viewer.paint(g);
    g.dispose();

    Set<Integer> colors = new HashSet<>();
    for (int y = 0; y < image.getHeight(); y += 3) for (int x = 0; x < image.getWidth(); x += 3) colors.add(image.getRGB(x, y));
    assertTrue("the render looks blank: " + colors.size() + " colours", colors.size() > 20);

    Path out = Path.of("store", "renders", png);
    Files.createDirectories(out.getParent());
    ImageIO.write(image, "png", out.toFile());
  }

  private static void layout(Component c) {
    c.doLayout();
    if (c instanceof Container container) {
      for (Component child : container.getComponents()) layout(child);
    }
  }
}
