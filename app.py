import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("soil_classifier_model.h5")

classes = [
"Alluvial_Soil",
"Arid_Soil",
"Black_Soil",
"Laterite_Soil",
"Mountain_Soil",
"Red_Soil",
"Yellow_Soil"
]

def predict(image):

    image = image.resize((224,224))
    image = np.array(image)/255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)
    result = classes[np.argmax(prediction)]

    return result

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Soil Classification AI"
)

demo.launch()