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
  private volatile ByteInput input; // while a parse runs, so dispose() can cancel it
  /** Completes once the viewer is on screen; tests wait on it. */
  final CompletableFuture<ModelInfo> shown = new CompletableFuture<>();

  ModelFileEditor(VirtualFile file) {
    this.file = file;
    panel = new JBLoadingPanel(new BorderLayout(), this);
    panel.startLoading();
    // shortcut: the view does not refresh when the file changes on disk, add a VFS listener if users ask
    CompletableFuture.supplyAsync(this::load, AppExecutorUtil.getAppExecutorService())
        .exceptionally(ModelFileEditor::failed)
        .thenAccept(info -> ApplicationManager.getApplication().invokeLater(() -> {
          panel.add(new ModelViewer(info), BorderLayout.CENTER);
          panel.stopLoading();
          panel.revalidate();
          shown.complete(info);
        }, ModalityState.any(), o -> disposed));
  }

  private ModelInfo load() {
    try {
      Path path = file.getFileSystem().getNioPath(file);
      if (path != null && Files.isRegularFile(path)) {
        try (ByteInput in = ByteInput.open(path)) {
          return parse(in);
        }
      }
      if (file.getLength() > MAX_IN_MEMORY) {
        throw new IllegalStateException("this file is not on the local disk and is larger than " + ModelInfo.bytes(MAX_IN_MEMORY));
      }
      return parse(ByteInput.of(file.contentsToByteArray()));
    } catch (Exception e) {
      return failed(e);
    }
  }

  /** Parses {@code in}, cancelled once the editor is disposed; tests call it directly. */
  ModelInfo parse(ByteInput in) {
    input = in;
    try {
      if (disposed) in.cancel(); // dispose() ran before it could see this input
      return ModelParsers.parse(in, file.getName());
    } finally {
      input = null; // an in-memory input holds the whole file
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
    ByteInput in = input;
    if (in != null) in.cancel(); // the parse stops at its next check instead of running on in the pool
  }
}
