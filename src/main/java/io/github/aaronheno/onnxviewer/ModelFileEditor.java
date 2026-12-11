package io.github.aaronheno.onnxviewer;

import com.intellij.openapi.application.ApplicationManager;
import com.intellij.openapi.application.ModalityState;
import com.intellij.openapi.fileEditor.FileEditor;
import com.intellij.openapi.fileEditor.FileEditorState;
import com.intellij.openapi.util.UserDataHolderBase;
import com.intellij.openapi.vfs.VirtualFile;
import com.intellij.ui.components.JBLoadingPanel;
import com.intellij.util.concurrency.AppExecutorUtil;
import io.github.aaronheno.onnxviewer.core.ByteInput;
import io.github.aaronheno.onnxviewer.core.ModelInfo;
import io.github.aaronheno.onnxviewer.core.ModelParsers;
import java.awt.BorderLayout;
import java.beans.PropertyChangeListener;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;
import javax.swing.JComponent;
import org.jetbrains.annotations.NotNull;

/** Read-only editor: parses the model on a pooled thread behind a loading indicator, then shows {@link ModelViewer}. */
final class ModelFileEditor extends UserDataHolderBase implements FileEditor {
  // shortcut: files outside the local file system (e.g. inside archives) are read into memory up to this size,
  // stream them through a seekable VFS API if someone needs bigger ones
  private static final long MAX_IN_MEMORY = 256L << 20;

  private final VirtualFile file;
  private final JBLoadingPanel panel;
  private volatile boolean disposed;
  /** Completes once the viewer is on screen; tests wait on it. */
  final CompletableFuture<ModelInfo> shown = new CompletableFuture<>();

  ModelFileEditor(VirtualFile file) {
    this.file = file;
    panel = new JBLoadingPanel(new BorderLayout(), this);
    panel.startLoading();
    // shortcut: the view does not refresh when the file changes on disk, add a VFS listener if users ask
    // shortcut: closing the tab does not cancel a parse in progress, add a cancellation check if huge files make it noticeable
    CompletableFuture.supplyAsync(() -> load(file), AppExecutorUtil.getAppExecutorService())
        .exceptionally(ModelFileEditor::failed)
        .thenAccept(info -> ApplicationManager.getApplication().invokeLater(() -> {
          panel.add(new ModelViewer(info), BorderLayout.CENTER);
          panel.stopLoading();
          panel.revalidate();
          shown.complete(info);
        }, ModalityState.any(), o -> disposed));
  }

  private static ModelInfo load(VirtualFile file) {
    try {
      Path path = file.getFileSystem().getNioPath(file);
      if (path != null && Files.isRegularFile(path)) {
        try (ByteInput in = ByteInput.open(path)) {
          return ModelParsers.parse(in, file.getName());
        }
      }
      if (file.getLength() > MAX_IN_MEMORY) {
        throw new IllegalStateException("this file is not on the local disk and is larger than " + ModelInfo.bytes(MAX_IN_MEMORY));
      }
      return ModelParsers.parse(ByteInput.of(file.contentsToByteArray()), file.getName());
    } catch (Exception e) {
      return failed(e);
    }
  }

  private static ModelInfo failed(Throwable e) {
    ModelInfo info = new ModelInfo("Model");
    info.error = "Could not open the file: " + (e.getMessage() == null ? e.toString() : e.getMessage());
    return info;
  }

  @Override
  public @NotNull JComponent getComponent() {
    return panel;
  }

  @Override
  public JComponent getPreferredFocusedComponent() {
    return panel;
  }

  @Override
  public @NotNull String getName() {
    return "Model";
  }

  @Override
  public VirtualFile getFile() {
    return file;
  }

  @Override
  public void setState(@NotNull FileEditorState state) {}

  @Override
  public boolean isModified() {
    return false;
  }

  @Override
  public boolean isValid() {
    return file.isValid();
  }

  @Override
  public void addPropertyChangeListener(@NotNull PropertyChangeListener listener) {}

  @Override
  public void removePropertyChangeListener(@NotNull PropertyChangeListener listener) {}

  @Override
  public void dispose() {
    disposed = true;
  }
}
