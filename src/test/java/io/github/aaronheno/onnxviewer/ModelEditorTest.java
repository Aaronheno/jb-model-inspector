package io.github.aaronheno.onnxviewer;

import com.intellij.openapi.fileEditor.FileEditor;
import com.intellij.openapi.fileEditor.FileEditorProvider;
import com.intellij.openapi.fileEditor.ex.FileEditorProviderManager;
import com.intellij.openapi.fileTypes.FileTypeManager;
import com.intellij.openapi.util.Disposer;
import com.intellij.openapi.vfs.VirtualFile;
import com.intellij.testFramework.PlatformTestUtil;
import com.intellij.testFramework.fixtures.BasePlatformTestCase;
import com.intellij.util.ui.UIUtil;
import io.github.aaronheno.onnxviewer.core.ModelInfo;
import java.io.File;
import java.util.List;

/** Opens each fixture through the registered file type and editor provider, as the IDE does. */
public class ModelEditorTest extends BasePlatformTestCase {
  @Override
  protected String getTestDataPath() {
    return "src/test/resources/fixtures";
  }

  public void testOnnxOpensInViewer() throws Exception {
    open("tiny.onnx", ModelFileType.ONNX, "Initializers");
  }

  public void testTfliteOpensInViewer() throws Exception {
    open("quant.tflite", ModelFileType.TFLITE, "Tensors");
  }

  public void testKerasOpensInViewer() throws Exception {
    open("tiny.keras", ModelFileType.KERAS, "Archive entries");
  }

  public void testTruncatedFileShowsErrorInsteadOfFailing() throws Exception {
    VirtualFile file = myFixture.addFileToProject("broken.onnx", "").getVirtualFile();
    byte[] full = java.nio.file.Files.readAllBytes(new File(getTestDataPath(), "tiny.onnx").toPath());
    com.intellij.openapi.application.WriteAction.run(() -> file.setBinaryContent(java.util.Arrays.copyOf(full, 700)));
    ModelInfo info = load(file);
    assertNotNull(info.error);
    assertTrue(info.error, info.error.startsWith("Stopped at byte"));
  }

  public void testOpensFileFromLocalDisk() throws Exception {
    // light tests keep project files in memory; this one goes through the real file system path users hit
    VirtualFile file = com.intellij.openapi.vfs.LocalFileSystem.getInstance()
        .refreshAndFindFileByNioFile(new File(getTestDataPath(), "external.onnx").toPath().toAbsolutePath());
    assertNotNull(file);
    assertSame(ModelFileType.ONNX, file.getFileType());
    ModelInfo info = load(file);
    assertNull(info.error);
    assertEquals("external.onnx.data", info.notes.get(0).substring(info.notes.get(0).lastIndexOf(' ') + 1));
  }

  public void testClosedEditorCancelsItsParse() throws Exception {
    VirtualFile file = myFixture.copyFileToProject("quant.tflite");
    ModelFileEditor editor = (ModelFileEditor) new ModelEditorProvider().createEditor(getProject(), file);
    Disposer.dispose(editor);
    // the parse begun on opening is cancelled the same way: dispose() cancels the input it is reading
    ModelInfo info = editor.parse(io.github.aaronheno.onnxviewer.core.ByteInput.of(file.contentsToByteArray()));
    assertEquals("Stopped: cancelled", info.error);
  }

  private void open(String name, ModelFileType type, String table) throws Exception {
    VirtualFile file = myFixture.copyFileToProject(name);
    assertEquals(new File(getTestDataPath(), name).length(), file.getLength());
    assertSame(type, file.getFileType());
    assertSame(type, FileTypeManager.getInstance().getFileTypeByExtension(type.getDefaultExtension()));
    assertTrue(type.isBinary());
    assertEquals(16, type.getIcon().getIconWidth());

    ModelInfo info = load(file);
    assertNull(info.error);
    assertFalse(info.summary.isEmpty());
    assertFalse(info.table(table).rows.isEmpty());
  }

  /** Finds our provider among those the IDE offers for the file, opens the editor and waits for the viewer. */
  private ModelInfo load(VirtualFile file) throws Exception {
    List<FileEditorProvider> providers = FileEditorProviderManager.getInstance().getProviderList(getProject(), file);
    FileEditorProvider provider = providers.stream().filter(p -> p instanceof ModelEditorProvider).findFirst().orElse(null);
    assertNotNull("providers offered: " + providers, provider);
    assertTrue(provider.accept(getProject(), file));
    assertEquals(com.intellij.openapi.fileEditor.FileEditorPolicy.HIDE_DEFAULT_EDITOR, provider.getPolicy());

    FileEditor editor = provider.createEditor(getProject(), file);
    try {
      ModelFileEditor modelEditor = (ModelFileEditor) editor;
      PlatformTestUtil.waitWithEventsDispatching("the viewer did not appear", modelEditor.shown::isDone, 30);
      ModelInfo info = modelEditor.shown.get();
      ModelViewer viewer = UIUtil.findComponentOfType(editor.getComponent(), ModelViewer.class);
      assertNotNull(viewer);
      assertTrue("no tabs; error: " + info.error, viewer.tabs.getTabCount() >= 1);
      assertFalse(editor.isModified());
      return info;
    } finally {
      Disposer.dispose(editor);
    }
  }
}
