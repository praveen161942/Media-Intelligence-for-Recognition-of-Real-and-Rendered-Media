import tensorflow as tf

model = tf.keras.models.load_model("ai_detector_model.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

open("ai_detector.tflite", "wb").write(tflite_model)

print("TFLite model created")