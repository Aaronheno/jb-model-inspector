package io.github.aaronheno.onnxviewer;

import com.intellij.testFramework.fixtures.BasePlatformTestCase;
import com.intellij.ui.ComponentUtil;
import com.intellij.util.ui.UIUtil;
import javax.swing.JScrollPane;
import javax.swing.JTable;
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
