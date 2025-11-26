import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model('templates/modelo_cnn.h5')
class_names = np.load('templates/class_names.npy')

def predecir_imagen(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=(128, 128))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = np.argmax(model.predict(img_array), axis=1)[0]
    return class_names[pred]
