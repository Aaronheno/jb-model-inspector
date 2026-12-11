package io.github.aaronheno.onnxviewer;

import com.intellij.openapi.fileTypes.FileType;
import com.intellij.openapi.util.IconLoader;
import javax.swing.Icon;
import org.jetbrains.annotations.NotNull;

/** Binary file types for the three model formats; registered in plugin.xml by field name. */
public final class ModelFileType implements FileType {
  public static final ModelFileType ONNX = new ModelFileType("ONNX Model", "ONNX machine-learning model", "onnx");
  public static final ModelFileType TFLITE = new ModelFileType("TensorFlow Lite Model", "TensorFlow Lite (LiteRT) model", "tflite");
  public static final ModelFileType KERAS = new ModelFileType("Keras Model", "Keras 3 model archive", "keras");

  private static final Icon ICON = IconLoader.getIcon("/icons/modelFile.svg", ModelFileType.class);

  private final String name;
  private final String description;
  private final String extension;

  private ModelFileType(String name, String description, String extension) {
    this.name = name;
    this.description = description;
    this.extension = extension;
  }

  @Override
  public @NotNull String getName() {
    return name;
  }

  @Override
  public @NotNull String getDescription() {
    return description;
  }

  @Override
  public @NotNull String getDefaultExtension() {
    return extension;
  }

  @Override
  public Icon getIcon() {
    return ICON;
  }

  @Override
  public boolean isBinary() {
    return true;
  }

  @Override
  public boolean isReadOnly() {
    return true;
  }
}
