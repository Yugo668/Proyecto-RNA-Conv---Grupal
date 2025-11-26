from flask import Flask, render_template, Response
import cv2
from modelo import predecir_imagen

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/prediccion')
def prediccion():
    img_path = 'imagenes/renzo3.jpeg'
    etiqueta = predecir_imagen(img_path)
    img = cv2.imread(img_path)
    img = cv2.putText(img, f'Predicción: {etiqueta}', (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    _, buffer = cv2.imencode('.jpg', img)
    return Response(buffer.tobytes(), mimetype='image/jpeg')

if __name__ == '__main__':
    app.run(debug=True)
