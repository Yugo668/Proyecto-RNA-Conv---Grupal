import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

train_ds= tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/train', image_size=(128,128), color_mode='rgb', batch_size=32
)
test_ds= tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/test', image_size=(128,128), color_mode='rgb', batch_size=32
)
val_ds= tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/validation', image_size=(128,128), color_mode='rgb', batch_size=32
)

class_names= train_ds.class_names
print('Etiquetas obtenidas',class_names)
print('Cantidad de etiquetas', len(class_names))

train_ds= train_ds.map(lambda x,y: (x/255.0, y))
test_ds= test_ds.map(lambda x,y: (x/255.0, y))
val_ds= val_ds.map(lambda x,y: (x/255.0, y))

model= tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(128,128,3)),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(class_names), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history= model.fit(train_ds, epochs=15, validation_data= val_ds)

for images, labels in test_ds.take(1):
    img=images[0]
    true_label= labels[0].numpy()
    img_array= np.expand_dims(img, 0)
    pred=np.argmax(model.predict(img_array), 1)[0]
    plt.imshow(img)
    plt.title(class_names[pred])
    plt.show()