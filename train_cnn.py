# train_cnn.py
import argparse, json, os, math
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_model(num_classes: int, img_size: int = 224):
    data_augment = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="data_augment")

    # Transfer learning với EfficientNetB0
    base = keras.applications.EfficientNetB0(
        include_top=False,
        input_shape=(img_size, img_size, 3),
        weights="imagenet",
    )
    base.trainable = False  # giai đoạn 1: đóng băng

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = data_augment(inputs)
    x = keras.applications.efficientnet.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base

def save_labels(class_names, labels_json_path):
    with open(labels_json_path, "w", encoding="utf-8") as f:
        # Lưu dạng list: index -> label
        json.dump(class_names, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="flowers")
    parser.add_argument("--output_model", type=str, default="model.h5")
    parser.add_argument("--labels_json", type=str, default="labels.json")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    data_dir = args.data_dir
    assert Path(data_dir).exists(), f"Không thấy thư mục dữ liệu: {data_dir}"

    AUTOTUNE = tf.data.AUTOTUNE

    # Tạo train/val từ thư mục
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=args.val_split,
        subset="training",
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=args.val_split,
        subset="validation",
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
    )

    class_names = train_ds.class_names  # Thứ tự lớp (map index -> label)
    print("Class order:", class_names)
    save_labels(class_names, args.labels_json)
    print(f"Đã lưu nhãn vào {args.labels_json}")

    # Tối ưu pipeline
    train_ds = train_ds.shuffle(1000).cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    model, base = build_model(num_classes=len(class_names), img_size=args.img_size)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=args.output_model, monitor="val_accuracy",
            save_best_only=True, save_weights_only=False
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    print("====== Stage 1: Train head (freeze backbone) ======")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(1, args.epochs // 2),
        callbacks=callbacks,
        verbose=1,
    )

    # Fine-tune một phần EfficientNet (mở khóa các layer cuối)
    print("====== Stage 2: Fine-tune last blocks ======")
    base.trainable = True
    # Giữ lại ~50 layer đầu cố định (số lượng có thể chỉnh)
    fine_tune_at = max(0, len(base.layers) - 50)
    for l in base.layers[:fine_tune_at]:
        l.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        initial_epoch=len(history1.history["loss"]),
        callbacks=callbacks,
        verbose=1,
    )

    # Đảm bảo có file model.h5 cuối cùng
    model.save(args.output_model)
    print(f"Đã lưu model vào {args.output_model}")

    # In thử độ chính xác cuối
    eval_loss, eval_acc = model.evaluate(val_ds, verbose=0)
    print(f"Val accuracy: {eval_acc:.4f}")

if __name__ == "__main__":
    # Giảm log TF cho gọn
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
